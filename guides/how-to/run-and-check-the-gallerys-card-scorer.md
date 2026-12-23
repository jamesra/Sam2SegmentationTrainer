(run-and-check-the-gallerys-card-scorer)=

# Run and check the gallery's card scorer

Start, check and stop `sam2-em-score-cards --serve`, the service that re-scores a location's cards when a reviewer
asks the [segmentation gallery](https://connectomes.pitt.edu/how-to/review-masks-in-the-segmentation-gallery.html) for it.

A card score says how well the current SAM2 model outlines one traced cell from a circle prompt: IoU, core recall
(how much of the cell's inside it found) and spill (how far it ran into neighbours). Reviewers sort by the worst
scores to find masks that are wrong or cells the model gets wrong. A spill onto a neighbour is the error that merges
two cells, and with them their synapses, so a score that is out of date sends reviewers to the wrong cards.

## How the pieces talk

The gallery has no GPU and scores nothing itself. Everything goes through the volume's catalog,
`annotation_crops.sqlite`, which the gallery and the training container both see under `/data-local/current/<volume>/`:

```mermaid
flowchart TB
    accTitle: How a re-score request travels
    accDescr: A reviewer clicks a card's score badge, or refreshes a location. The gallery checks the scorer's heartbeat in the volume's catalog. If it is fresh, the gallery adds a request to the catalog's queue. The scorer in the training container takes the request, scores every card of the location, writes the scores, and marks the request done or failed. The gallery shows the new scores.
    click["Reviewer clicks a badge<br/>or refreshes"] --> check{"Heartbeat<br/>under 2 min old?"}
    check -->|"no"| refuse["no card scorer is<br/>running for this volume"]
    check -->|"yes"| queue["Request queued<br/>in the catalog"]
    queue --> scorer["Scorer claims it,<br/>scores every card"]
    scorer --> done["Scores written,<br/>request done or failed"]
    done --> show["Gallery shows<br/>the new scores"]
```

- **Heartbeat.** While it runs, the scorer writes the time, its `--checkpoint` value and the model name into
  `card_scorer_heartbeat` of each volume it serves, every 10 seconds. The gallery treats a heartbeat older than
  120 seconds as "no scorer".
- **Which volumes.** Only those given with `--volumes`, or the run's `data.volumes` when you leave it out, and only
  under the scorer's data root (`/data-local/current`). The training container runs one modality at a time, so while
  it runs a TEM run, the SEM gallery shows the "no card scorer" message.
- **Which model.** With `--checkpoint best:<run>` the scorer looks up the run's best epoch again before each request,
  so it follows the trainer. It scores with the exported `serve/serve_epoch<N>.pt` of that epoch.
- **Where it computes.** On the CPU, at low priority, unless you pass `--device cuda`: it never takes GPU memory from
  a training run. The scores match the GPU's to rounding.

## Before you start

- The training container `sam2-trainer-cursor-dev-1` runs on the dev box. It holds
  the checkpoints (`/storage4/Sam2Trainer/runs/<run>/serve/`) and shares `/data-local` with the galleries.
- The run you score with has exported its best epoch (`serve_epoch<N>.pt` with its `.model.json`;
  [Train a segmentation model](https://connectomes.pitt.edu/how-to/train-a-segmentation-model.html)).
- A training run belongs to whoever started it. The scorer on the CPU does not slow its GPU work much, but tell the
  owner before you start or stop anything in that container.

## 1. Check whether a scorer runs

Read each volume's heartbeat from the TEM gallery, read-only:

```powershell
docker exec sam2-trainer-annotation-gallery-tem-1 python -c 'import sqlite3,glob; [print(p, sqlite3.connect(f"file:{p}?mode=ro", uri=True).execute("SELECT seen_at, spec, model FROM card_scorer_heartbeat").fetchall()) for p in sorted(glob.glob("/data-local/current/*/annotation_crops.sqlite"))]'
```

For the SEM gallery, use `sam2-trainer-annotation-gallery-sem-1`. Each line ends with the last heartbeat:

```text
/data-local/current/RC1/annotation_crops.sqlite [('2026-11-02T08:24:31Z', 'best:sam2_em_v5', 'v5.7')]
```

The time is UTC. Within the last 2 minutes: a scorer runs, with that checkpoint and model; go to step 5 to test
it. Older, or `[]`: none runs. `no such table: card_scorer_heartbeat`: no scorer has ever served that volume.

Then look for the process itself. It may be running but unable to write (see Troubleshooting):

```powershell
docker exec sam2-trainer-cursor-dev-1 pgrep -af card_scores
```

No output: no scorer runs.

When the modality's env file sets `SAM2_CARD_SCORER_CHECKPOINT` (for example `best:sam2_em_v5`), the container starts a CPU scorer
with that checkpoint each time it starts, and its log is `/outputs/_card_scorer/score.log` (appended). So after a reboot or a container
restart a scorer is normally already running: check before you start another. Leave the variable empty to start none.

## 2. Start the scorer

Only when step 1 found none (or you want a different checkpoint or volume list, after stopping the running one in step 6). Start it in the background, with its output in a log file you can read later:

```powershell
docker exec -d sam2-trainer-cursor-dev-1 bash -c "exec python -m sam2_segmentation_trainer.card_scores --checkpoint best:sam2_em_v5 --volumes RC1 --serve >> /outputs/card-scorer.log 2>&1"
```

- Put your run's name after `best:`. `latest:<run>` takes the newest exported epoch instead; a file path takes one
  fixed model.
- Leave out `--volumes` to serve every volume of the run's training set.
- `sam2-em-score-cards` is the same command once the package is installed again; the `python -m` form works either
  way ([Compare two segmentation models on the same cells](compare-two-segmentation-models-on-the-same-cells.md)).
- `exec` makes the scorer the only process of this command, so step 6 finds one process to stop.
- `/outputs` is the container's small writable folder (`SAM2_OUTPUT_HOST` on the dev box), so the log outlives the
  container.

Run only one scorer per modality. Two would not score a card twice (each request is claimed once), but they
overwrite each other's heartbeat, and the gallery shows whichever model wrote last.

## 3. Watch it start

```powershell
docker exec sam2-trainer-cursor-dev-1 tail -n 20 /outputs/card-scorer.log
```

In order, it prints:

1. `RC1: requeued <n> interrupted request(s)`, only if an earlier scorer stopped in the middle of one.
2. `RC1: <n> cards indexed in <s> s`, once per volume.
3. `loading /storage4/Sam2Trainer/runs/sam2_em_v5/serve/serve_epoch<N>.pt (v5.<N>) on cpu`.
4. `serving re-score requests for RC1 with best:sam2_em_v5 (v5.<N>)`. From here it beats every 10 seconds.

A `Traceback` that ends in `FileNotFoundError` means the checkpoint was not found and the scorer stopped; see
Troubleshooting.

## 4. Check the heartbeat

Run the command in step 1 again. The time is now within the last 10 seconds, and the model is the one the log named.

## 5. Test one re-score

1. Open the gallery, signed in with review rights, and choose a volume the scorer serves.
2. Click a card's score badge. The status line says `Queued #<id> for re-scoring.` and the badge says it is
   waiting for the scorer, then that it is re-scoring.
3. The log prints `RC1 location <id>: <n> card(s) with v5.<N> in <s> s`. On the CPU a location takes about a minute
   or two.
4. The status line says `Re-scored #<id> (<n> cards).` and the badge shows the old and new score, `0.82→0.91`.

To read the queue instead, read-only:

```powershell
docker exec sam2-trainer-annotation-gallery-tem-1 python -c 'import sqlite3; c=sqlite3.connect("file:/data-local/current/RC1/annotation_crops.sqlite?mode=ro", uri=True); [print(r) for r in c.execute("SELECT id, location_id, state, requested_at, finished_at, model, cards, error FROM card_score_requests ORDER BY id DESC LIMIT 5")]'
```

`state` is `pending`, `running`, `done` or `failed`; a failed request keeps the error in the last column.

## 6. Stop it

Find its process number, then stop it:

```powershell
docker exec sam2-trainer-cursor-dev-1 pgrep -f card_scores
docker exec sam2-trainer-cursor-dev-1 kill <pid>
```

No scores are lost: each location's scores are written before its request is marked done. A request it was working
on stays `running` until the next scorer starts, which puts it back in the queue. Two minutes after the last
heartbeat, the gallery refuses new re-scores. Stopping the training container stops the scorer too.

## Troubleshooting

| What you see | Cause | Fix |
|---|---|---|
| Gallery status line: `Could not queue a re-score: no card scorer is running for this volume` | No heartbeat in the last 2 minutes for this volume: no scorer runs, it serves other volumes or the other modality, or it stopped. | Steps 1 and 2. Check `--volumes` and which modality the training container runs. |
| A refreshed location keeps its old card score and no "re-scoring" mark appears | The same cause: a refresh queues a re-score only when a scorer is alive, and says nothing otherwise. `GALLERY_RESCORE_ON_REFRESH=0` on the gallery also turns this off. | Start the scorer, then click the badge. |
| Log: `FileNotFoundError: best:<run>: /storage4/Sam2Trainer/runs/<run>/serve/serve_epoch<N>.pt is missing (not exported yet?)` | The run's best epoch is not exported yet. At start the scorer stops; while it runs, each request fails with this text (the gallery shows `Re-score of #<id> failed: ...`) until the export is there. | Wait for the export, or start the scorer with `latest:<run>` or a file path. Then click the badge again. |
| Log: `FileNotFoundError: no serve_epoch*.pt in /storage4/Sam2Trainer/runs/<run>/serve` | `latest:<run>` and nothing exported yet. | As above. |
| Log: `no checkpoint <path>` | The file path given to `--checkpoint` does not exist in the container. | Use the path as the container sees it. |
| `card_scores.py: error: argument --all: not allowed with argument --serve` | `--serve` takes no list of cards: it scores what the gallery queues. | Leave out `--all` and `--locations`. |
| Log: `heartbeat not written: database is locked` (or another sqlite error), repeated | The scorer runs but cannot write to the catalog, so the gallery thinks it is gone. | Look for a long write on the same catalog (a sync, a big refresh); if it persists, stop and start the scorer. |
| Gallery: `Re-score of #<id> has not finished after 5 minutes; reload later to see it.` | The page stopped watching; the request may still be queued or running. | Read the queue (step 5). `pending` for long: the scorer is busy or gone (step 1). |
| Gallery: `location <id> has no cards in this volume` | The location has no cards in this training set. | Nothing to score. |

## Related

- [Review masks in the segmentation gallery](https://connectomes.pitt.edu/how-to/review-masks-in-the-segmentation-gallery.html): what reviewers do with the
  scores.
- [Compare two segmentation models on the same cells](compare-two-segmentation-models-on-the-same-cells.md): score
  chosen cards once with two models, without the service.
- [Watch a training run's health](watch-a-training-runs-health.md): when the best epoch moves.
