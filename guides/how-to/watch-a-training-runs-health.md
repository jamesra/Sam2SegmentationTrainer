# Watch a training run's health

Check that a SAM2 training run is moving, read each epoch's result, and know which signs mean you should tell the
run's owner.

A run's scores decide whether the next model's outlines follow cell membranes in Viking; a run that stalls or
crashes unnoticed costs days of GPU time. This page is for the operator who looks in on a run. Starting and pausing
runs: [Train a segmentation model](https://connectomes.pitt.edu/how-to/train-a-segmentation-model.html).

> [!NOTE]
> The commands are read-only. They follow the trainer's code and the Sam2Trainer skills. The log searches in step 2
> were tried on the finished run `sam2_em_v5` (2026-12-06); no run was active then, so steps 1, 3 and 4 were not run
> against a live run. Put the run name (for example `sam2_em_v7`) in place of
> `<run>`. Epochs are counted from 0: epoch 3 of run 7 becomes model `v7.3`.

## 1. Is it running

On the [dev box](https://connectomes.pitt.edu/reference/host-layout.html#dev-box):

```powershell
docker ps -a --filter name=sam2-trainer-cursor-dev --format '{{.Names}}\t{{.Status}}'
docker exec sam2-trainer-cursor-dev-1 pgrep -af '[b]in/sam2-em-train'
```

- The container is `Up` and `pgrep` prints the trainer's command line: it runs.
- `pgrep` prints nothing: the run has ended. Step 2 tells you how.
- The container is `Exited`: Docker or the host restarted. The run stopped without a final save; tell its owner.

## 2. Read the log

The run's output is in `train.log` in its output folder: `D:\Docker\mounted-configs\sam2-trainer\<run>\train.log`
on the dev box (`...\sam2-trainer-sem\...` for SEM), `/outputs/<run>/train.log` in the container.

```powershell
$log = "D:\Docker\mounted-configs\sam2-trainer\<run>\train.log"
Get-Content $log -Tail 5
Select-String -Path $log -Pattern 'selection:|saved best_model|early stopping at|Training complete|stop requested|Traceback' | Select-Object -Last 10
```

| Line | Means |
|---|---|
| `step <n>/<total> loss=<x> lr=<y> samples/s=<z>` | Progress, every 50 batches. |
| `resumed .../last.pt at epoch <e> step <s> (opt_step <n>)` | The run was resumed and carries on from that point. |
| `  selection: against the best epoch, better beyond the noise floor: ...; worse: ...` | The epoch's validation against the best epoch so far. |
| `  saved best_model.pt (core recall ..., IoU ..., merge rate ..., spill ..., frag ...)` | This epoch is the new best. |
| `stop requested; saved last.pt at epoch <e> step <s>` | Paused on purpose; it can be resumed. |
| `early stopping at epoch <e>` or `Training complete. ...` | Finished normally. |
| `Traceback (most recent call last):` | Crashed. The last lines name the error. |

The log also holds a progress bar, so a line can be long; the `-Tail` lines show its latest state
(`epoch <e>`, percent done, elapsed and remaining time for the epoch).

## 3. Look at the dashboard

When the dev box's build dashboard is running, every run is one row named after the run, with the pipeline
`sam2-em-train`: an epochs bar, a steps bar with loss and learning rate, and the log lines above. Open the
dashboard's page on the dev box (`docker ps` shows its port). Reading a row and the stale marker:
[Watch builds on the dashboard](https://connectomes.pitt.edu/how-to/watch-builds-on-the-dashboard.html), step 3.

The row's status is `running`, `stopped` (paused), `failed` (crashed; the error is the last log line) or
`completed`. A container that was killed sends no final status, so its row only goes stale.

## 4. Read the scores in TensorBoard

TensorBoard runs inside the training container and reads every run under `$SAM2_CHECKPOINT_ROOT/runs`. Open
`http://127.0.0.1:8060` on the dev box and pick `<run>/tb`. It reloads every 30 seconds.

| Tags | When | Read |
|---|---|---|
| `train/loss` | Every 50 batches | Should fall, then flatten. Noisy; look at the trend. |
| `val_subset/<metric>/circle_annotator` | Every epoch, on 10% of the validation split | What the trainer selects on. |
| `val_full/<metric>/<prompt>` | Every 3rd epoch and at the end (about 2 hours) | The numbers to compare models with. |
| `val_pass_seconds/subset`, `val_pass_seconds/full` | Each validation | How long validation took. |

The metrics are core recall, IoU, spill, merge rate and fragmentation (lower is better for the last three); their
meaning is in [what accuracy to expect](https://connectomes.pitt.edu/explanation/automatic-segmentation.html#what-accuracy-to-expect). A change smaller than the noise floor is noise: core recall 0.004,
IoU 0.006, spill 0.006, merge rate 0.002, fragmentation 0.012 (`training.early_stopping_floors`; the run prints
its own in the `early stopping: patience ...; noise floors ...` line).

To read numbers without the page, TensorBoard has a REST interface on the same address:

```powershell
curl.exe -s http://127.0.0.1:8060/data/runs
curl.exe -s "http://127.0.0.1:8060/data/plugin/scalars/scalars?run=<run>%2Ftb&tag=val_subset%2Fcore_recall%2Fcircle_annotator"
```

Each point is `[wall time, step, value]`; the step is the epoch for the `val*` tags and the samples seen for the
`train/*` tags. The wall time is UTC (Unix seconds).

## 5. After each epoch

- `best_model.json` in the run folder names the epoch `best_model.pt` holds.
- The trainer exports every epoch for the server in the background: `<run>/serve/serve_epoch<N>.pt`, with its log
  in `<run>/serve/export.log`. Serving it: [Train a segmentation model](https://connectomes.pitt.edu/how-to/train-a-segmentation-model.html), step 7.
- `ERROR high loss epoch=... samples=<volume>/...#<location id> loss=... <Viking link>` lines name training samples
  the model got badly wrong. One location flagged in epoch after epoch is most often a wrong or doubtful trace:
  open it from the link and check it, or reject it in
  [the gallery](https://connectomes.pitt.edu/how-to/review-masks-in-the-segmentation-gallery.html). It is about the data, not the run's health.

```powershell
Select-String -Path $log -Pattern 'ERROR high loss' | Select-Object -Last 20
```

## When to tell the run's owner

Tell the person who started the run (it is theirs to pause or restart), with the log lines you saw.

| Sign | Likely cause | First check |
|---|---|---|
| `pgrep` prints nothing, and the log ends without `stop requested`, `early stopping` or `Training complete` | The run crashed. | The lines after `Traceback`. |
| No new `step` line for more than 15 minutes, and no validation running | Stalled: the NAS mount, a hung data loader or the GPU. | `nvidia-smi`; the log tail. A full validation pass legitimately writes no `step` lines for about 2 hours. |
| `samples/s` far below its usual value, many `WARN slow batch ...` lines | Another workload holds the GPU. | `nvidia-smi`. |
| `loss=nan` in the step lines | The training diverged. | Nothing to do on the host; the owner decides. |
| A metric worse beyond its noise floor two epochs running | The model is getting worse at something. | The `selection:` lines. |

Two epochs without a new best are not a fault: with patience 2 the run then stops itself (`early stopping at
epoch <e>`) and keeps the best epoch.
