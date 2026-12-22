"""PrefetchCell: warm the caches for the locations of one structure while the user works on it.

One queue per client (``client_id``). Its cells are the tiles under each location of the structure, ordered by the
distance of their section from the section the user is on, closest first, both directions. A later call with another
start section re-sorts what is still queued; another structure replaces the queue; structure 0 cancels it. The work
runs in the background, one tile at a time, and only while :attr:`PrefetchManager.may_warm` allows it, so it never
competes with a request being served. It ends when no call arrives for ``idle_seconds``.

The manager knows nothing of gRPC, the GPU or the tile source: the server gives it what to resolve and how to warm one
tile. That keeps the ordering, bounds and supersession testable on their own.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from segmentation_server.cell_grid import TILE_SIZE
from segmentation_server.tile_ref import TileRef

logger = logging.getLogger(__name__)

# How long a queue lives without a call, and the most tiles one call queues (nearest sections first).
DEFAULT_IDLE_SECONDS = 15 * 60.0
# The same cap as server.MAX_HELD_TILES_CELLS by design (one prefetch batch); each is its own setting. Operator setting.
DEFAULT_MAX_TILES = 256
# How long the worker waits before it asks again whether it may warm.
_GATE_POLL_SECONDS = 1.0

HELD = "held"
DONE = "done"
SKIPPED = "skipped"

Resolve = Callable[[int, int], Awaitable[Tuple[str, List[Tuple[int, float, float, float, float]]]]]
Classify = Callable[[int, TileRef], Awaitable[str]]
Warm = Callable[[int, TileRef], Awaitable[str]]
MayWarm = Callable[[], Awaitable[bool]]


def max_tiles_from_env() -> int:
    raw = os.environ.get("SEGMENTATION_PREFETCH_MAX_TILES", "").strip()
    if not raw:
        return DEFAULT_MAX_TILES
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning("Invalid SEGMENTATION_PREFETCH_MAX_TILES=%r; using %s", raw, DEFAULT_MAX_TILES)
        return DEFAULT_MAX_TILES


def idle_seconds_from_env() -> float:
    raw = os.environ.get("SEGMENTATION_PREFETCH_IDLE_SECONDS", "").strip()
    if not raw:
        return DEFAULT_IDLE_SECONDS
    try:
        return max(1.0, float(raw))
    except ValueError:
        logger.warning("Invalid SEGMENTATION_PREFETCH_IDLE_SECONDS=%r; using %s", raw, DEFAULT_IDLE_SECONDS)
        return DEFAULT_IDLE_SECONDS


def cells_of(bounds: Sequence[Tuple[int, float, float, float, float]]) -> List[Tuple[int, int, int]]:
    """``(section, row, col)`` of every aligned tile the bounding boxes reach, once each.

    ``bounds`` is ``(section, min_x, min_y, max_x, max_y)`` in mosaic pixels at downsample 1; the rows and columns are
    the ones the prompt provider names as a prompt's start tiles (the cells a box reaches, row along Y, column along X).
    """
    found: Dict[Tuple[int, int, int], None] = {}
    for section, min_x, min_y, max_x, max_y in bounds:
        if not all(math.isfinite(v) for v in (min_x, min_y, max_x, max_y)):
            continue
        for row in range(math.floor(min_y / TILE_SIZE), math.floor(max_y / TILE_SIZE) + 1):
            for col in range(math.floor(min_x / TILE_SIZE), math.floor(max_x / TILE_SIZE) + 1):
                if row >= 0 and col >= 0:
                    found[(int(section), row, col)] = None
    return list(found)


@dataclass
class PrefetchResult:
    superseded: bool = False
    locations: int = 0
    sections: int = 0
    tiles_queued: int = 0
    tiles_held: int = 0
    tiles_skipped: int = 0


@dataclass
class _Queue:
    context_id: int
    structure_id: int
    grid_key: Tuple[str, str, str, int, int]
    generation: int
    start_section: Optional[int]
    pending: List[TileRef]
    last_call: float
    result: PrefetchResult
    task: Optional["asyncio.Task[None]"] = None
    done: int = 0


@dataclass
class PrefetchCounters:
    queued: int = 0
    done: int = 0
    skipped: int = 0
    dropped: int = 0


class PrefetchManager:
    """The queues of all clients and the workers that empty them."""

    counters: PrefetchCounters
    _queues: Dict[str, _Queue]

    def __init__(
        self,
        *,
        resolve: Resolve,
        classify: Classify,
        warm: Warm,
        may_warm: MayWarm,
        idle_seconds: float = DEFAULT_IDLE_SECONDS,
        max_tiles: int = DEFAULT_MAX_TILES,
        clock: Callable[[], float] = time.monotonic,
        poll_seconds: float = _GATE_POLL_SECONDS,
    ) -> None:
        """
        Args:
            resolve: ``(context_id, structure_id)`` to ``(volume name, [(section, min_x, min_y, max_x, max_y)])``, one
                bounding box per location of the structure. May raise to refuse the call.
            classify: Whether a tile is already ``HELD`` (in the image cache), worth queueing (``DONE`` here means
                "warm it"), or ``SKIPPED`` (this server cannot read it itself).
            warm: Warm one tile; returns ``DONE``, ``HELD`` or ``SKIPPED``.
            may_warm: True when nothing is being served and the caches have room.
        """
        self._resolve, self._classify, self._warm, self._may_warm = resolve, classify, warm, may_warm
        self._idle_seconds = float(idle_seconds)
        self._max_tiles = max(0, int(max_tiles))
        self._clock = clock
        self._poll = float(poll_seconds)
        self._queues = {}
        self.counters = PrefetchCounters()

    @property
    def pending(self) -> int:
        return sum(len(queue.pending) for queue in self._queues.values())

    @staticmethod
    def _order(start: Optional[int]) -> Callable[[TileRef], Tuple[int, int, int, int]]:
        """Closest section first, both directions; the lower section first on a tie; then row and column."""
        anchor = start

        def key(ref: TileRef) -> Tuple[int, int, int, int]:
            distance = 0 if anchor is None else abs(ref.section - anchor)
            return distance, ref.section, ref.row, ref.col

        return key

    async def call(
        self,
        client_id: str,
        context_id: int,
        structure_id: int,
        grid: object,
        start_section: Optional[int],
        generation: int,
    ) -> PrefetchResult:
        """Apply one PrefetchCell call and return at once.

        Raises whatever ``resolve`` raises (the server turns it into a status).
        """
        held = self._queues.get(client_id)
        if held is not None and generation < held.generation:
            return PrefetchResult(
                superseded=True,
                locations=held.result.locations,
                sections=held.result.sections,
                tiles_queued=len(held.pending),
                tiles_held=held.result.tiles_held,
                tiles_skipped=held.result.tiles_skipped,
            )
        if structure_id == 0:
            self._cancel(client_id)
            return PrefetchResult()

        grid_key = (
            grid.volume, grid.channel, grid.transform, int(grid.space), int(grid.downsample)  # type: ignore[attr-defined]
        )
        now = self._clock()
        if held is not None and (held.context_id, held.structure_id, held.grid_key) == (context_id, structure_id, grid_key):
            # The same cell: the user moved to another section. Re-sort what is left, closest to the new section first.
            held.generation = generation
            held.start_section = start_section
            held.last_call = now
            held.pending.sort(key=self._order(start_section))
            self._ensure_worker(client_id, held)
            return PrefetchResult(
                locations=held.result.locations,
                sections=held.result.sections,
                tiles_queued=len(held.pending),
                tiles_held=held.result.tiles_held,
                tiles_skipped=held.result.tiles_skipped,
            )

        volume, boxes = await self._resolve(context_id, structure_id)
        # A call that arrived while resolving may have replaced this client's queue.
        newest = self._queues.get(client_id)
        if newest is not None and generation < newest.generation:
            return PrefetchResult(superseded=True)
        if volume != grid.volume:  # type: ignore[attr-defined]
            raise ValueError(f"The context's volume is {volume!r}, the grid's is {grid.volume!r}.")  # type: ignore[attr-defined]
        cells = cells_of(boxes)
        anchor = start_section if start_section is not None else (min((z for z, *_ in boxes), default=None))
        refs = [
            TileRef(
                volume=grid.volume, section=z, channel=grid.channel, transform=grid.transform,  # type: ignore[attr-defined]
                space=int(grid.space), downsample=int(grid.downsample), row=row, col=col,  # type: ignore[attr-defined]
            )
            for z, row, col in cells
        ]
        refs.sort(key=self._order(anchor))
        result = PrefetchResult(locations=len(boxes), sections=len({z for z, *_ in boxes}))
        queued: List[TileRef] = []
        for ref in refs:
            state = await self._classify(context_id, ref)
            if state == HELD:
                result.tiles_held += 1
            elif state == SKIPPED or len(queued) >= self._max_tiles:
                result.tiles_skipped += 1
            else:
                queued.append(ref)
        result.tiles_queued = len(queued)
        self._cancel(client_id)
        queue = _Queue(
            context_id=context_id, structure_id=structure_id, grid_key=grid_key, generation=generation,
            start_section=anchor, pending=queued, last_call=self._clock(), result=result,
        )
        self._queues[client_id] = queue
        self.counters.queued += len(queued)
        self.counters.skipped += result.tiles_skipped
        self._ensure_worker(client_id, queue)
        return PrefetchResult(**result.__dict__)

    def _cancel(self, client_id: str) -> None:
        queue = self._queues.pop(client_id, None)
        if queue is None:
            return
        self.counters.dropped += len(queue.pending)
        queue.pending = []
        if queue.task is not None:
            queue.task.cancel()

    def _ensure_worker(self, client_id: str, queue: _Queue) -> None:
        if queue.task is None or queue.task.done():
            queue.task = asyncio.get_running_loop().create_task(self._work(client_id, queue))

    async def _work(self, client_id: str, queue: _Queue) -> None:
        """Warm the queue's tiles one at a time until it is empty or idle."""
        try:
            while queue.pending and self._queues.get(client_id) is queue:
                if self._clock() - queue.last_call > self._idle_seconds:
                    self.counters.dropped += len(queue.pending)
                    queue.pending = []
                    break
                if not await self._may_warm():
                    await asyncio.sleep(self._poll)
                    continue
                ref = queue.pending.pop(0)
                try:
                    outcome = await self._warm(queue.context_id, ref)
                except Exception:
                    logger.exception("PrefetchCell warm failed for %s", ref)
                    outcome = SKIPPED
                if outcome == SKIPPED:
                    self.counters.skipped += 1
                elif outcome == DONE:
                    self.counters.done += 1
                    queue.done += 1
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            raise
        finally:
            if self._queues.get(client_id) is queue and not queue.pending:
                del self._queues[client_id]

    def shutdown(self) -> None:
        for client_id in list(self._queues):
            self._cancel(client_id)
