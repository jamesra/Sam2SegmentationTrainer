# Evaluate a model and decide whether to serve it

Read a SAM2 model's evaluation result, check that it can be compared with the model Viking serves now, and decide
whether the new model goes to the segmentation server.

A served model draws the first outline of every cell an annotator seeds with a circle. A model that merges two
neighbouring cells joins their outlines, and an annotator who misses it links the wrong synapses to a cell. So merges
weigh more than edge accuracy here. This page is the operator's side: reading results and handing the model over.
Running an evaluation needs the GPU and pauses training; that is the run owner's step
([Train a segmentation model](https://connectomes.pitt.edu/how-to/train-a-segmentation-model.html), step 6). What the metrics measure:
[what accuracy to expect](https://connectomes.pitt.edu/explanation/automatic-segmentation.html#what-accuracy-to-expect).

> [!NOTE]
> Everything here only reads files. The commands were tried on existing results on the dev box
> (2026-12-06); no evaluation was started for this page. **Hand the model over** follows the linked pages and was not
> run. Put the run name (for example `sam2_em_v7`) in place of `<run>`; model `v7.3` is run 7 after epoch 3
> (epochs count from 0).

## 1. Find the result

`sam2-em-eval` writes into the folder given with `--out`. Without `--out` it writes `/outputs/eval` (or
`/outputs/eval_zero_shot` for the untrained baseline). `/outputs` in the training container is
`D:\Docker\mounted-configs\sam2-trainer` on the [dev box](https://connectomes.pitt.edu/reference/host-layout.html#dev-box) (`...\sam2-trainer-sem` for SEM).

| File | Written by | Holds |
|---|---|---|
| `goal_metrics.json` | `--goal` | The goal metrics of every prompt family on the whole validation split. **This is the file to decide on.** |
| `metrics.json` and `grids\` | without `--goal` | Older per-prompt IoU scores and example pictures. Not comparable with the goal metrics; don't decide on them. |
| `records.jsonl.gz` | `--goal --records` | One line per sample, for studies. Not needed here. |
| `<out>.log` | only when the owner saved the output | The same numbers as one line per family. |

```powershell
Get-ChildItem D:\Docker\mounted-configs\sam2-trainer -Recurse -Filter goal_metrics.json | Select-Object LastWriteTime, FullName
```

## 2. Check that two results compare

Numbers compare only when both models were scored on the same samples. Open both files and check the top fields:

```powershell
$f = "D:\Docker\mounted-configs\sam2-trainer\<out>\goal_metrics.json"
$r = Get-Content $f -Raw | ConvertFrom-Json -AsHashtable
"{0}`n split {1}, {2} samples, gold set {3}" -f $r.model, $r.split, $r.samples, $r.gold_set
```

`-AsHashtable` is needed: the per-category table holds labels that differ only in case, which plain
`ConvertFrom-Json` refuses.

| Field | Must be | Why |
|---|---|---|
| `model` | The file you mean: `<run>/serve/serve_epoch<N>.pt` is model `v<run number>.<N>`; `best_model.pt` is the epoch named in `<run>/best_model.json`. | The printed line always says `epoch 0`; it is not the model's epoch. |
| `split` | The same in both files, normally the frozen split `.../valsets/splits/v5.json`. | A run's own `split.json` holds different samples. |
| `samples` | The same in both files. | A different count means a different split or different training data. |
| `gold_set` | The same in both (often `null`). | The gold row exists only when one was named. |

If they differ, the numbers don't compare. Ask the run owner for an evaluation of both models on the same split.
For example, the zero-shot baseline in `goal_zero_shot` was scored on run 4's split (19,176 samples) and doesn't
compare with model v5 results on frozen split v5 (27,959 samples).

## 3. Read the numbers that decide

Print the headline of each file:

```powershell
foreach ($family in 'circle_annotator', 'circle_mask') {
  $g = $r.families.$family.goal
  if ($g) { "{0,-17} core recall {1:N4} (p10 {2:N3}, {3:P0} at target)  merge {4:N4}  spill {5:N3}  frag {6:N3}  IoU {7:N4}" -f $family, $g.core_recall, $g.core_recall_p10, $g.core_recall_ok, $g.merge_rate, $g.spill, $g.frag, $r.families.$family.iou }
}
```

Read `circle_annotator` first. It seeds each cell with a circle drawn the way annotators draw them (random centre
and radius); the trainer picks its best epoch on this family (`eval.primary_val_prompt`). `circle_mask` (the
largest circle inside the cell) is the easier case and usually scores higher.

| Number | Better | What it means for tracing |
|---|---|---|
| `merge_rate` | lower | Share of outlines that run into a neighbouring cell. **Any rise beyond its floor rules the model out.** |
| `core_recall` | higher | Share of each cell's interior (more than 10 px inside the traced edge) the outline covers. |
| `core_recall_p10`, `core_recall_ok` | higher | The worst tenth of cells, and the share of cells at the 0.975 target. |
| `spill` | lower | Outline beyond the traced edge into the background. |
| `frag` | lower | Outlines broken into pieces. |
| `iou` | higher | Overlap with the traced outline; a diagnostic. |

**Noise floors.** A difference smaller than these is noise: core recall 0.004, IoU 0.006, spill 0.006, merge rate
0.002, fragmentation 0.012 (`training.early_stopping_floors`). They were measured on a 10% subset of validation
set v5, so on the whole split they are on the safe side.

To see two files side by side, family by family, with `+` where the second is better:

```powershell
python -I D:\src\git\Sam2Trainer\scripts\compare_circle_seed_trust.py <current model>\goal_metrics.json <new model>\goal_metrics.json --families circle_annotator,circle_mask
```

The script was written for one comparison (its headings say `off` and `on`), but it compares any two
`goal_metrics.json` files. It marks differences of 0.0001 and more, not only those beyond the floors.

## 4. Look where the averages hide

The headline pools every volume. Annotators work in one volume at a time, so check each:

```powershell
$r.families.circle_annotator.goal_by_volume.GetEnumerator() | Sort-Object Name | ForEach-Object { "  {0,-5} core recall {1:N4}  merge {2:N4}  spill {3:N3}" -f $_.Name, $_.Value.core_recall, $_.Value.merge_rate, $_.Value.spill }
```

Also in each family:

- `recall_by_depth`: core recall for thin processes (`lt20`, under about 20 px across), medium (`20_60`) and large
  cells (`ge60`). Thin processes are where outlines fail first.
- `goal_by_category`: by the structure's label (for example `AC`, `MC`), where the training data has one.
- `approved` (`approved_n` samples): only masks a reviewer approved in the gallery. Small, but checked by a person.
- `with_neg` and `no_neg`: with and without neighbouring outlines as negative prompts.
- `correction` family, `gain`: how much the model improves a rough mask an annotator gives it. `near_correct`,
  `no_harm`: the share of nearly right masks it leaves no worse. These matter for editing outlines, not seeding.

The trainer doesn't check these splits. A volume, size range or category that got worse beyond its floor is a
finding to give the run owner, even when the headline improved.

## 5. Decide

The rule the trainer uses for its own epochs (`goal_metrics.improves`), applied to the new model against the served
one on `circle_annotator`:

1. **Serve it** when at least one metric is better by its floor and none is worse by its floor, and no volume's
   merge rate rose beyond 0.002.
2. **Don't serve it** when the merge rate is worse beyond its floor, in total or in any volume.
3. **Ask the run owner** for a trade: one metric better and another worse, both beyond their floors. The trainer
   counts a trade as no improvement. Whether, say, less spill is worth lower recall on thin processes is a
   scientific call, not an operator's.

The 0.975 core-recall target is reported in every result but is not a gate: the validation outlines are traced
annotations, not a checked set.

Record the decision and the numbers, with the date, in Sam2Trainer
[`docs/status.md`](https://github.com/jamesra/Sam2SegmentationTrainer/blob/master/docs/status.md), or send them to
the run owner to record.

## 6. Hand the model over

Training exports every epoch for the server: `<run>/serve/serve_epoch<N>.pt` with `serve_epoch<N>.model.json`
beside it, under `/storage4/Sam2Trainer/runs/` in the container.

1. Check that the manifest's `description` says what changed and what the model is for; clients show it. The run
   owner writes it in `<run>/model.json` ([Train a segmentation model](https://connectomes.pitt.edu/how-to/train-a-segmentation-model.html), step 7).
2. Check the manifest (in the training container; it only reads the file):

   ```bash
   python -m sam2_segmentation_trainer.model_manifest check /storage4/Sam2Trainer/runs/<run>/serve/serve_epoch<N>.model.json
   ```

3. Copy the `.pt` and its `.model.json` together, named for the model (`v7.3.pt`, `v7.3.model.json`), to the
   compute host's models folder.
4. Serve it **as its own model row, beside the current one**:
   [Operate the segmentation server](operate-the-segmentation-server.md), **Add a model**. The `Serving ...` log
   line must name the model and the prompt encoding you expect.
5. Give annotators access and tell them which model to try. They choose it in Viking's **Annotation > Select
   Segmentation Service…**.
6. Make it the default, or retire the old row, only after annotators have used it on real sections
   ([Operate the segmentation server](operate-the-segmentation-server.md), **Swap or retire a model**). Until then
   the old model stays one menu choice away.

Results are cached per model version, so the new model never returns the old model's outlines.

## Troubleshooting

| What you see | Cause | What to do |
|---|---|---|
| `Cannot convert the JSON string because it contains keys with different casing` | `ConvertFrom-Json` without `-AsHashtable`. | Add `-AsHashtable`. |
| No `goal_metrics.json`, only `metrics.json` | The evaluation ran without `--goal`. | Ask the owner for a `--goal` evaluation; `metrics.json` doesn't compare. |
| `circle_annotator` missing from `families` | The evaluation scored a chosen list (`--set eval.val_prompts=[...]`), or it is older than the family. | Decide on a pair of files that both have it, or ask for a new evaluation. |
| `split` or `samples` differ between the two files | Different validation sets. | Step 2: ask for both on the same split. |
| `give exactly one of --checkpoint and --zero-shot` in the owner's log | The evaluation was started without a model. | Nothing for you; the owner re-runs it. |
| The manifest check rejects the file | A missing field, a bad value, or a file name whose version differs from `model_version`. | The run owner fixes `<run>/model.json` and re-exports. Field list: [model manifest](https://github.com/jamesra/Sam2SegmentationTrainer/blob/master/docs/model_manifest.md). |
| The server refuses to start, naming an encoding | The model needs a prompt encoding the server image doesn't implement. | [Operate the segmentation server](operate-the-segmentation-server.md), **Troubleshooting**. |
