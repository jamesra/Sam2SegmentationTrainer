"""Publish SAM2 training progress onto the Nornir build dashboard.

Uses ``nornir_shared`` MQTT helpers when that package is installed. Every method
no-ops (console fallback for transcript lines) when the import or a publish fails,
so a missing broker never aborts training.
"""

from __future__ import annotations

import os
import statistics
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from sam2_segmentation_trainer.data.meta import SampleMeta, format_sample_label

PIPELINE = "sam2-em-train"
# Same template the annotation gallery uses (GALLERY_VIKING_URL); {volume} and {id} are filled in.
DEFAULT_VIKING_URL = "https://connectomes.utah.edu/connectome/{volume}#locationID={id}"
_VIKING_URL_ENVS = ("SAM2_VIKING_URL", "GALLERY_VIKING_URL")
_RUN_ID_ENV = "NORNIR_RUN_ID"
_LOAD_PUBLISHERS = object()
ANOMALY_MIN_HISTORY = 10
"""Steps of history before the anomaly monitor warns. PROVISIONAL: the step count at which the median of a finished run's step times is stable would settle it."""


def _sample_label(item: Mapping[str, Any] | SampleMeta) -> str:
    if isinstance(item, SampleMeta):
        return item.label
    return format_sample_label(
        item.get("volume", "?"),
        item.get("image_key", "?"),
        item.get("location_id", "?"),
    )


def viking_url(item: Mapping[str, Any] | SampleMeta, template: str | None = None) -> str:
    """Viking link to a sample's location. ``template`` defaults to the environment, then the web viewer."""
    if template is None:
        template = next((os.environ[k].strip() for k in _VIKING_URL_ENVS if os.environ.get(k, "").strip()), "")
    template = template or DEFAULT_VIKING_URL
    if isinstance(item, SampleMeta):
        volume, location_id = item.volume, item.location_id
    else:
        volume, location_id = item.get("volume", "?"), item.get("location_id", "?")
    return template.replace("{volume}", str(volume)).replace("{id}", str(location_id))


def format_batch_samples(
    meta: Sequence[Mapping[str, Any]],
    *,
    max_samples: int = 8,
) -> str:
    """Compact ``volume/image_key#location_id`` list for warning transcripts."""
    parts = [_sample_label(item) for item in meta[:max_samples]]
    text = ", ".join(parts) if parts else "(no meta)"
    extra = len(meta) - max_samples
    if extra > 0:
        text = f"{text} (+{extra} more)"
    return text


def format_ranked_samples(
    meta: Sequence[Mapping[str, Any]],
    sample_losses: Sequence[float],
    *,
    max_samples: int = 8,
) -> str:
    """Samples worst→best, with matching ``loss=(...)`` scores listed separately."""
    n = min(len(meta), len(sample_losses))
    ranked = sorted(
        ((_sample_label(meta[i]), float(sample_losses[i])) for i in range(n)),
        key=lambda pair: pair[1],
        reverse=True,
    )
    shown = ranked[:max_samples]
    if not shown:
        return "(no meta)"
    names = ", ".join(label for label, _score in shown)
    scores = ", ".join(f"{score:.4f}" for _label, score in shown)
    text = f"{names} loss=({scores})"
    extra = len(ranked) - max_samples
    if extra > 0:
        text = f"{text} (+{extra} more)"
    return text


def format_high_loss_samples(
    meta: Sequence[Mapping[str, Any]],
    sample_losses: Sequence[float],
    threshold: float,
    *,
    max_samples: int = 8,
    template: str | None = None,
) -> str:
    """The samples whose own loss reaches ``threshold``, worst first, each with its Viking link.

    A location appears once with the losses of its prompt variants that reach the threshold. When no single
    sample reaches it (the batch was high on average) the worst one is listed so the message still names a place.
    """
    n = min(len(meta), len(sample_losses))
    scored = sorted(range(n), key=lambda i: float(sample_losses[i]), reverse=True)
    picked = [i for i in scored if float(sample_losses[i]) >= float(threshold)] or scored[:1]
    if not picked:
        return "(no meta)"
    by_label: dict[str, tuple[int, list[float]]] = {}
    for i in picked:
        first, losses = by_label.setdefault(_sample_label(meta[i]), (i, []))
        losses.append(float(sample_losses[i]))
    entries = [
        f"{label} loss={', '.join(f'{x:.4f}' for x in losses)} {viking_url(meta[first], template)}"
        for label, (first, losses) in by_label.items()
    ]
    text = " | ".join(entries[:max_samples])
    extra = len(entries) - max_samples
    return f"{text} (+{extra} more)" if extra > 0 else text


@dataclass
class StepAnomalyMonitor:
    """Warn on training steps that are much slower or higher-loss than recent medians.

    History is updated after the check so the current outlier does not inflate the
    median used for that step. Warmup steps only fill history.
    """

    # Must equal em_finetune.yaml training.warn_anomaly_warmup, warn_anomaly_window, warn_slow_factor,
    # warn_slow_seconds, warn_high_loss_factor, warn_high_loss_absolute.
    # PROVISIONAL: step-time and loss distributions (median and MAD) from a finished run would settle all six.
    warmup: int = 30
    window: int = 100
    slow_factor: float = 2.5
    slow_seconds: float = 3.0
    high_loss_factor: float = 5.0
    high_loss_absolute: float = 3.0
    _times: deque[float] = field(default_factory=deque, init=False, repr=False)
    _losses: deque[float] = field(default_factory=deque, init=False, repr=False)
    _seen: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        self._times = deque(maxlen=max(1, int(self.window)))
        self._losses = deque(maxlen=max(1, int(self.window)))

    def observe(
        self,
        *,
        progress: TrainingProgress,
        epoch: int,
        step: int,
        duration_s: float,
        loss: float,
        meta: Sequence[Mapping[str, Any]],
        sample_losses: Sequence[float] | None = None,
    ) -> list[str]:
        """Compare against history, emit MQTT messages, then record this step.

        Slow batches are warnings (batch membership only). High-loss batches are
        errors and list only the samples whose own loss reaches the threshold, worst
        first, each with its score and Viking link, when ``sample_losses`` is provided.

        Returns the messages that were published (empty when none).
        """
        self._seen += 1
        messages: list[str] = []
        ready = self._seen > int(self.warmup) and len(self._times) >= ANOMALY_MIN_HISTORY

        if ready:
            med_t = float(statistics.median(self._times))
            threshold_t = max(float(self.slow_seconds), med_t * float(self.slow_factor))
            if float(duration_s) >= threshold_t:
                msg = (
                    f"slow batch epoch={epoch} step={step} "
                    f"took={float(duration_s):.2f}s (median={med_t:.2f}s) "
                    f"loss={float(loss):.4f} samples={format_batch_samples(meta)}"
                )
                progress.warn(msg)
                messages.append(msg)

            med_l = float(statistics.median(self._losses))
            threshold_l = max(
                float(self.high_loss_absolute),
                med_l * float(self.high_loss_factor),
            )
            if float(loss) >= threshold_l:
                if sample_losses:
                    ranked = format_high_loss_samples(meta, sample_losses, threshold_l)
                else:
                    ranked = format_batch_samples(meta)
                msg = (
                    f"ERROR high loss epoch={epoch} step={step} "
                    f"loss={float(loss):.4f} (median={med_l:.4f}) "
                    f"took={float(duration_s):.2f}s samples={ranked}"
                )
                progress.log_error(msg)
                messages.append(msg)

        self._times.append(float(duration_s))
        self._losses.append(float(loss))
        return messages


@dataclass
class _Publishers:
    early: Callable[..., None]
    meta: Callable[..., None]
    event: Callable[..., None]
    log: Callable[..., None]
    log_err: Callable[..., None]


def _load_publishers() -> _Publishers | None:
    """Import Nornir MQTT helpers, or return None when the package is absent."""
    try:
        from nornir_shared.mqtt_telemetry import (
            publish_early_run_meta,
            publish_run_event,
            publish_run_meta,
        )
        from nornir_shared.prettyoutput import Log, LogErr
    except ImportError:
        return None
    return _Publishers(
        early=publish_early_run_meta,
        meta=publish_run_meta,
        event=publish_run_event,
        log=Log,
        log_err=LogErr,
    )


class TrainingProgress:
    """One training run's dashboard publications.

    ``status`` stays ``completed`` until the training loop marks a stop or an
    exception is recorded. ``close`` publishes that terminal status once.
    """

    status: str
    error: str | None
    started: bool
    _publishers: _Publishers | None
    _closed: bool

    def __init__(self, publishers: _Publishers | None | object = _LOAD_PUBLISHERS) -> None:
        """Bind publishers. The default loads ``nornir_shared``; pass None to disable.

        Tests pass an explicit ``_Publishers`` instance.
        """
        self.status = "completed"
        self.error = None
        self.started = False
        self._closed = False
        if publishers is _LOAD_PUBLISHERS:
            self._publishers = _load_publishers()
        elif isinstance(publishers, _Publishers):
            self._publishers = publishers
        else:
            self._publishers = None

    def start(self, *, run_name: str, volumepath: str, compute: str = "cuda") -> None:
        """Publish retained run meta and open the train stage.

        Sets ``NORNIR_RUN_ID`` to ``run_name`` so a resume updates the same
        dashboard row.
        """
        os.environ[_RUN_ID_ENV] = run_name
        self.started = True
        self._call(
            None if self._publishers is None else self._publishers.early,
            pipeline=PIPELINE,
            volumepath=volumepath,
            status="running",
            compute=compute,
        )
        self.stage("train", "start")

    def stage(self, function: str, phase: str) -> None:
        """Publish ``stage_start`` or ``stage_end`` so the dashboard current stage updates."""
        event = "stage_start" if phase == "start" else "stage_end"
        self._event(
            event,
            module="sam2_segmentation_trainer",
            function=function,
        )

    def report_epoch(self, epoch: int, num_epochs: int) -> None:
        """Publish the epochs bar. ``epoch`` is 0-based; the bar shows ``epoch + 1``."""
        self._event(
            "iterate_progress",
            track_id="epochs",
            label="epochs",
            current=int(epoch) + 1,
            total=int(num_epochs),
            depth=0,
        )

    def report_step(
        self,
        *,
        step: int,
        batches_per_epoch: int,
        global_step: int,
        log_every: int,
        loss: float,
        lr: float,
        samples_per_s: float | None = None,
    ) -> None:
        """Publish the steps bar and an info line on the TensorBoard log cadence.

        ``step`` is the 0-based index within the epoch. No publish when
        ``log_every`` is less than 1 or ``global_step`` is off the interval.
        ``samples_per_s`` is the training speed since the previous report (None for the first of an epoch).
        """
        every = int(log_every)
        if every <= 0 or int(global_step) % every != 0:
            return
        speed = "" if samples_per_s is None else f"  {samples_per_s:.2f} samples/s"
        label = f"steps  loss {loss:.4f}  lr {lr:.1e}{speed}"
        self._event(
            "iterate_progress",
            track_id="steps",
            label=label,
            current=int(step) + 1,
            total=int(batches_per_epoch),
            depth=1,
        )
        self.transcript(
            f"step {int(step) + 1}/{int(batches_per_epoch)} loss={loss:.4f} lr={lr:.6g}"
            + ("" if samples_per_s is None else f" samples/s={samples_per_s:.2f}")
        )

    def transcript(self, message: str) -> None:
        """Info log on the dashboard transcript. Prints when MQTT logging is unavailable."""
        self._info(message)

    def warn(self, message: str) -> None:
        """Warning on the dashboard transcript (LogErr when MQTT is available)."""
        text = message if message.startswith("WARN") else f"WARN {message}"
        self._error(text)

    def log_error(self, message: str) -> None:
        """Error on the dashboard transcript. Does not fail the run."""
        self._error(message)

    def mark_stopped(self) -> None:
        """Record a user interrupt. Does not override a failure already recorded."""
        if self.status == "completed":
            self.status = "stopped"

    def mark_failed(self, error: str) -> None:
        """Record a failure. Does not override an interrupt already recorded."""
        if self.status != "completed":
            return
        self.status = "failed"
        self.error = error

    def close(self) -> None:
        """Publish the terminal status once, after the training loop returns or raises."""
        if self._closed:
            return
        self._closed = True
        if not self.started:
            return
        self.finish(self.status, error=self.error)

    def finish(self, status: str, *, error: str | None = None) -> None:
        """Publish terminal run meta. ``completed`` also closes the train stage."""
        if status == "completed":
            self.stage("train", "end")
        if error:
            self._error(error)
        self._call(
            None if self._publishers is None else self._publishers.meta,
            status=status,
            end_ts=time.time(),
        )

    def _event(self, event: str, **fields: Any) -> None:
        publisher = None if self._publishers is None else self._publishers.event
        self._call(publisher, event, **fields)

    def _info(self, message: str) -> None:
        if self._publishers is None:
            print(message)
            return
        try:
            self._publishers.log(message)
        except Exception:
            print(message)

    def _error(self, message: str) -> None:
        if self._publishers is None:
            print(message)
            return
        try:
            self._publishers.log_err(message)
        except Exception:
            print(message)

    @staticmethod
    def _call(fn: Callable[..., None] | None, *args: Any, **kwargs: Any) -> None:
        if fn is None:
            return
        try:
            fn(*args, **kwargs)
        except Exception:
            return
