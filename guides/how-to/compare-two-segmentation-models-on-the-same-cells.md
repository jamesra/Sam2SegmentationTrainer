(compare-models)=

# Compare two segmentation models on the same cells

Look at the outlines and scores of two SAM2 models on one list of cells before you switch annotators to the new one.

The evaluation numbers pool thousands of samples
([Evaluate a model and decide whether to serve it](evaluate-a-model-and-decide-whether-to-serve-it.md)). Annotators
meet the model one cell at a time, so check the cells they care about too: the thin processes of the class they trace,
a volume the training set had few samples of, cells where the current model merges two neighbours. A merged outline
that an annotator accepts joins two cells, and the synapses of both are then counted for one.

There are three views, and each answers a different question:

| View | Answers | Runs on |
|---|---|---|
| [Gallery card scores](#compare-models-gallery) | IoU, core recall and spill of each model on each card, measured as validation does | The dev box's training container (GPU), read in the gallery |
| [Two rows in Viking](#compare-models-viking) | What annotators would see: each model's proposal over the same cell | The compute host, one row per model |
| [The result store](#compare-models-store) | Which model has drawn an outline for which cell | The compute host, read-only |

The steps below use model `v7.3` (served now) and `v8.2` (the candidate), on RC1.

(compare-models-before)=

## Before you start

1. **Both models have manifests with different versions.** Every view tells the models apart by `model_version`,
   which comes from the `<stem>.model.json` beside the weights. Without a manifest it is the file's stem, and two
   files both called `best_model.pt` look like one model. Check each served row's version as in
   [Check which model answered an outline](https://connectomes.pitt.edu/how-to/check-which-model-answered-an-outline.html#which-model-now).
2. **The list of cells.** Location ids in one volume, for example `6735,6736,6737`. Choose cells neither model
   trained on: from the validation split both runs share, or traced after both training sets were exported. A model
   scores higher on cells it trained on, so a training cell flatters it.
3. **For the card scores:** the cells have cards in the current training set (the gallery shows them), and both
   models' exported files with their manifests are in each run's `serve/` folder (under `$SAM2_CHECKPOINT_ROOT/runs/`), so
   `best:<run>` finds them.

(compare-models-gallery)=

## Score the same cards with both models

`sam2_segmentation_trainer.card_scores` scores cards exactly as a training run's validation does
(`circle_annotator`: a circle drawn the way annotators draw one). It writes each score into the volume's gallery
catalog and keeps every earlier score, so the two models' scores sit side by side. It changes no mask, no review list
and no annotation.

1. Start the training container if it is stopped (ask the person who runs your server). Scoring
   uses the GPU; at the default `--batch-size 1` it fits beside a training run but slows it, so tell the run's owner.
   `--device cpu` leaves the
   GPU alone and is much slower.

2. Score the cards with the served model, then with the candidate:

   ```powershell
   docker exec sam2-trainer-cursor-dev-1 python -m sam2_segmentation_trainer.card_scores --checkpoint best:sam2_em_v7 --volumes RC1 --locations 6735,6736,6737
   docker exec sam2-trainer-cursor-dev-1 python -m sam2_segmentation_trainer.card_scores --checkpoint best:sam2_em_v8 --volumes RC1 --locations 6735,6736,6737
   ```

   The package also installs the console script `sam2-em-score-cards`, which takes
   the same options (`docker exec sam2-trainer-cursor-dev-1 sam2-em-score-cards --checkpoint ...`). It exists only
   after the package is installed again, which the container's entry script does at each start. The `python -m`
   form above works either way.

   Each run prints `RC1: scoring <n> cards with v7.3 (circle_annotator)` and ends with `wrote <n> card score(s)`.
   The model's name comes from the manifest beside the file and must match the version the server reports. `0` cards
   means the ids have no cards in this training set.

3. Look at the cards in the gallery (filter by the location ids). Each card's badge shows the score before and the
   newest, for example `0.82→0.91`; hold the pointer over it for the two models' names
   (`before: model v7.3`). The trend button draws every score the card has had.

4. For a table of every card, run this in the gallery container (`annotation-gallery-sem` for SEM). It only reads the
   catalog:

   % check: skip reads the gallery catalog on the dev box
   ```powershell
   @'
   import sqlite3, sys
   volume, a, b, ids = sys.argv[1], sys.argv[2], sys.argv[3], [int(i) for i in sys.argv[4].split(",")]
   family = sys.argv[5] if len(sys.argv) > 5 else "circle_annotator"
   c = sqlite3.connect(f"file:/data-local/current/{volume}/annotation_crops.sqlite?mode=ro", uri=True)
   newest = {}
   for loc, key, model, iou, core, spill in c.execute(
           "SELECT location_id, image_key, model, iou, core_recall, spill FROM card_scores "
           f"WHERE family = ? AND model IN (?, ?) AND location_id IN ({','.join('?' * len(ids))}) ORDER BY scored_at",
           [family, a, b, *ids]):
       newest[(loc, key, model)] = (iou, core, spill)
   cards = sorted({(loc, key) for loc, key, _ in newest})
   both = [k for k in cards if (*k, a) in newest and (*k, b) in newest]
   f = lambda v: "   -  " if v is None else f"{v:6.3f}"
   print(f"{'location':>9} {'iou ' + a:>12} {'iou ' + b:>12} {'core ' + a:>12} {'core ' + b:>12} {'spill ' + a:>12} {'spill ' + b:>12}  card")
   for loc, key in cards:
       sa, sb = newest.get((loc, key, a), (None,) * 3), newest.get((loc, key, b), (None,) * 3)
       print(f"{loc:>9} {f(sa[0]):>12} {f(sb[0]):>12} {f(sa[1]):>12} {f(sb[1]):>12} {f(sa[2]):>12} {f(sb[2]):>12}  {key}")
   for i, name in enumerate(("iou", "core recall", "spill")):
       pairs = [(newest[(*k, a)][i], newest[(*k, b)][i]) for k in both]
       pairs = [p for p in pairs if None not in p]
       if pairs:
           print(f"{name}: {a} {sum(p[0] for p in pairs) / len(pairs):.4f}, {b} {sum(p[1] for p in pairs) / len(pairs):.4f} over {len(pairs)} cards scored by both")
   print(f"{len(cards)} cards, {len(both)} scored by both, {len(cards) - len(both)} by one only")
   '@ | docker exec -i sam2-trainer-annotation-gallery-tem-1 python3 - RC1 v7.3 v8.2 6735,6736,6737
   ```

   On the dev box it printed, for two earlier models of run 5:

   % check: skip sample output from the dev box
   ```text
    location     iou v5.9    iou v5.10    core v5.9   core v5.10   spill v5.9  spill v5.10  card
        5783        0.992        0.991        1.000        1.000        0.002        0.003  RC1_184_D1_X62464-63488_Y52736-53760
        9604          -          0.936          -          1.000          -          0.034  RC1_257_D1_X41472-42496_Y70656-71680
   iou: v5.9 0.9922, v5.10 0.9910 over 1 cards scored by both
   core recall: v5.9 1.0000, v5.10 1.0000 over 1 cards scored by both
   spill: v5.9 0.0020, v5.10 0.0032 over 1 cards scored by both
   2 cards, 1 scored by both, 1 by one only
   ```

   `-` is a card one model has not scored. Core recall is empty for a cell too thin to have a core. Lower core recall
   means the outline misses part of the cell; higher spill means it runs past the traced edge, into a neighbour or
   the background. Open the cards where the two differ most and look at the outlines before you trust the means.

Don't decide on the **SAM2** badge a **Refresh mask** writes: it keeps one score per location, from whichever model
the gallery's `GALLERY_SEGMENTATION_TARGET` reaches, and the next refresh overwrites it.

(compare-models-viking)=

## See both proposals in Viking

1. Serve the candidate as a second row beside the current one, as in
   [Operate the segmentation server](operate-the-segmentation-server.md), Add a model, steps 1 to 4:
   `stack.ps1 viking-segmentation model v8 v8/v8.2.pt -Target compute`. The current row keeps serving; the second
   container needs about 1 GiB of GPU memory more. The new name needs its DNS record.
2. Create its Segmentation Service in Identity and grant **User** only to the group doing the comparison
   ([Manage users and permissions](https://connectomes.pitt.edu/how-to/manage-users-and-permissions.html)), so other annotators don't pick a model under
   test.
3. In Viking, go to a section where the listed cells are still circles, with **AutoPoly** on
   ([Get and accept a segmentation proposal](https://connectomes.pitt.edu/how-to/get-and-accept-a-segmentation-proposal.html)). Select the current model under
   **Annotation > Select Segmentation Service…**, look at each proposal, and reject it with the red **X**. Select the
   candidate and press **Shift+F8**: it drops this section's proposals and rejections and sends every circle in view
   again. Look at the same cells.
4. Accept neither while you compare: an accepted outline changes the annotation, and the next request for that cell
   is a new question for both models.

Both rows read the same result store, but each row's outlines are kept under its own model version, so neither
answers with the other's outline.

(compare-models-store)=

## Check which model has drawn each cell

The result store keeps every finished outline per volume, keyed by location and model version
([Check which model answered an outline](https://connectomes.pitt.edu/how-to/check-which-model-answered-an-outline.html#which-model-one-outline)). To see
that both models have answered for every cell on the list, in any model container on the compute host:

```bash
stack.ps1 viking-segmentation exec -Service segmentation-v8 -- python3 -c 'import sqlite3,sys; c=sqlite3.connect("file:/var/cache/segmentation-results/"+sys.argv[1]+".sqlite?mode=ro", uri=True); [print(i, *c.execute("SELECT group_concat(m) FROM (SELECT DISTINCT model_version m FROM segmentation WHERE manual_trace=0 AND (location_key=? OR location_key IN (SELECT location_key FROM segmentation_member WHERE location_id=?)) ORDER BY m)", (i, int(i))).fetchone()) for i in sys.argv[2].split(",")]' RC1 6735,6736,6737
```

Each line is a location and the model versions with an outline for it, for example `6735 v7.3,v8.2`. `None` means no
model has one: the cell was not segmented with either service, or its rows were evicted under the store's size cap.
A cell edited since then is asked anew, so the old rows no longer answer for it. The store says which model drew an
outline, not how good it is; read quality from the card scores and by eye.

(compare-models-finish)=

## Finish

- **Keep the current model:** retire the candidate's row
  ([Retire or rename a segmentation model row safely](retire-or-rename-a-segmentation-model-row-safely.md)).
- **Switch to the candidate:** decide by the rule in
  [Evaluate a model and decide whether to serve it](evaluate-a-model-and-decide-whether-to-serve-it.md), step 5, and
  record what these cells showed with it. Then swap the weights on the row annotators already use
  ([Operate the segmentation server](operate-the-segmentation-server.md), Swap or retire a model), and retire the
  trial row. Annotators keep their saved service and need to do nothing.

The card scores stay in the catalog; they are part of each card's history and are not deleted.

(compare-models-troubleshooting)=

## Troubleshooting

| What you see | Cause | Fix |
|---|---|---|
| `FileNotFoundError: best:<run>: ... is missing (not exported yet?)` or `no serve_epoch*.pt in ...` | The run has no exported file, or it is on the compute host only. | Check the run's `serve/` folder under `$SAM2_CHECKPOINT_ROOT/runs/<run>`. |
| `RC1: scoring 0 cards with ...` | The ids have no cards in the current training set (new cells, or another volume). | Pick cells the gallery shows, or compare them in Viking only. |
| The scorer names the model `serve_epoch2.pt` instead of `v8.2` | No `serve_epoch2.model.json` beside the file. | Export the manifest with the weights ([Train a segmentation model](https://connectomes.pitt.edu/how-to/train-a-segmentation-model.html), step 7). |
| The table prints `0 cards, 0 scored by both` | A model name that differs from the scorer's line (`v8.2`, not `v8`), the wrong volume, or ids without scores. | Use the names from step 2's `scoring ... with <model>` lines. |
| `sqlite3.OperationalError: unable to open database file` | The volume is not in this gallery's training set, or the TEM/SEM gallery is the wrong one. | `docker exec sam2-trainer-annotation-gallery-tem-1 ls /data-local/current`. |
| Both services in Viking show the same outline for a cell | Both rows serve the same weights (the same `model_version`), or the name reaches the same row. | [Check which model answered an outline](https://connectomes.pitt.edu/how-to/check-which-model-answered-an-outline.html#which-model-now) for both names. |
| The store query prints only one version for a cell you segmented with both | The cell was edited between the two requests, or a manual trace answered instead of a model. | Ask again with the other service; a gallery trace answers until the cell is edited. |
