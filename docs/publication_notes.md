# Publication notes: Sam2Trainer

Fine-tuning SAM2 for cell segmentation in serial-section electron microscopy (TEM and SEM), with prompt families that
simulate how annotators prompt in Viking, and the prompt encoding shared with the segmentation server. Material for
future papers: citations, formulas, algorithmic decisions and the reasoning behind them. Index of all projects:
`~/.cursor/publication-notes.md`. Format and rules: the `publication-notes` skill.

## Methods and contributions

- **Depth-relative trust for seed prompts** (`docs/depth_relative_trust.md`). A seed's prompt value is scaled by a
  cosine profile of normalised depth, $\rho = 1 - d / D$, fully trusted in the inner half of the depth and zero in the
  outer 5%. The radius-relative circle trust is its special case ($\rho = \lVert p - c \rVert / R$), so one rule covers
  drawn circles, carried circles and carried polygons, and the circle diameter scale (0.95) is the profile's zero point.
- **Local-thickness normalisation for branching shapes** (same document, section 4). Normalising depth by the local
  radius $D_\ell(p)$, the radius of the largest inscribed disc containing $p$, instead of the shape's global maximum
  depth keeps a thin branch's own core instead of letting a large body's depth erase it. Its cores split a carried
  shape into islands; training prompts a target with the islands on it, production returns one mask per island, so a
  process that branches between sections is recovered branch by branch. Builds on Hildebrand and Rüegsegger (1997).
- **Carried prompts from adjacent sections** (`docs/adjacent_circle_seed_plan.md`). Circles and polygons linked to a
  target on a section 1-2 away are carried through the section registration and the published residual correction,
  the circle radius by a five-point mean scale, and used as prompts where they land when at least 60% of the carried
  shape lies on the target.
- **Prompt-size against object-size map** (`docs/depth_relative_trust.md`, section 9). The ratio of a prompt's depth to
  the selected object's depth, with a wrong-object rate, measures whether the model matches an object to the prompt's
  size and exposes annotators' oversized circles.
- **Edge-confidence prompt encoding (v6, served)** (`prompt_encoders/v6.py`,
  `docs/mask_refinement_plan.md` section 2): traced masks trusted in the interior and loosely at the edge; circle
  annotations as negatives by radius-relative trust; the max-or-unknown overlap rule.

## Formulas

All defined in `docs/depth_relative_trust.md`:

- Trust profile: $w(\rho) = 1$ for $\rho \le a$, $\tfrac12(1 + \cos(\pi (\rho - a)/(b - a)))$ for $a < \rho < b$, 0 for
  $\rho \ge b$; $a = 0.5$, $b = $ `circle_diameter_scale` $= 0.95$ (section 2).
- Global and local depth coordinates $\rho_g = 1 - d/D$, $\rho_\ell = 1 - d/D_\ell$,
  $D_\ell(p) = \max\{ r : \exists c,\ p \in B(c, r) \subseteq S \}$ (sections 3-4).
- Island overlap $o_i(P) = \sum_{I_i \cap P} w / \sum_{I_i} w$; carried-shape overlap $o = |X \cap T| / |X|$ (sections
  6, 8).
- Carry $\Phi = T_t^{-1} \circ C \circ T_s$, $C(v) = v + \alpha f_s(v) + \beta f_t(v)$; five-point radius (section 7).
- Size ratio $s = D_{\text{prompt}} / D_T$ (section 9).
- v6 edge confidence $c(d) = 1 - e^{-d/\tau_{\text{eff}}}$, $\tau_{\text{eff}} = \max(\tau_{\min}, \min(\tau, \kappa D))$
  (section 10).

## Algorithmic decisions

- **2026-11-20 The next model is v7; there is no model v6, and it trains on set v4.**
  - Why the number: models v4 and v5 were both trained with prompt encoding `edge-confidence-v6`, and the next
    model brings `edge-confidence-v7`. James moved the model number up to match, so the two read alike from here on.
  - Why the set: set v4 is a copy-on-write copy of set v3, re-exported. Set v3 stays exactly as model v5 trained on
    it, and each model's record names the set it trained on.
  - Set v4 fixes v3's truncated RC1 and RPC1 `shapes.jsonl`. RC1 is exported from RC1_Crush's crushed tiles, through
    Viking's display window and gamma.

- **2026-11-05 The converter names locations; the segmentation server builds their prompts.** Supersedes the
  2026-11-04 entry below. Why: the shared library only gave identical bytes if every client gathered identical input
  (location, candidate neighbours, structures, LastModified, model, tileset), which the server can read itself; the
  library moved into the server as its first prompt provider (Viking dev `8dc014d5`, `6dff0b83`). The converter now
  sends `SegmentLocation` with the location id, the threshold, the build's job and `provides_images=false`
  (gRPC_Protos `c357326`); the server reads the images itself, so a volume it cannot read is greyed out as
  "(Missing local images)" and refused. The score's polygon seed circle goes as a `shape_override` with
  `CACHE_MODE_BYPASS`, never cached as the location's result. Stopping a build cancels the call in flight (plain gRPC
  cancellation). Rejected: keeping the ctypes library in the gallery (two places to build and pin it, and the gallery
  would still upload tiles the server can read). Where: `annotation-gallery/converter/seg_client.py`
  (`segment_location`), `engines/tiled.py`, `jobs.py`, `score.py`, `static/converter.js`.
- **2026-11-04 The converter's tiled requests come from Viking's shared prompt library.** Why: the segmentation server
  caches results by request, so a gallery proposal and a Viking proposal for the same location share a row only when
  both send identical bytes, and both must prompt v5 as it was trained. The library (Viking dev `a05539e6`, native for
  Linux, called through ctypes) builds the request: mosaic DS 1, the true circle disc plus a centre click (training's
  circle family), a polygon as a +3 correction outline with the server clicking its deepest pixel (training's polygon
  family, server Viking `eff9927d`), and Viking's neighbour rule limited to cells (what v5 saw as negatives). Before
  this the gallery sent a circle with no click, a polygon as a seed with a click the server doubled, and no neighbours.
  Rejected: re-implementing the rules in Python (two copies drift, and the cache keys then differ); a polygon as a seed
  (v5 never saw an existing outline at seed strength). The score's polygon seed circle is not the location's own prompt
  and is sent without the location, so it is never cached as the location's result. Checked: the image's library and
  the gallery's binding reproduce the .NET tests' golden request digest. Where: `annotation-gallery/converter/prompts.py`,
  `prompts_native.py`, `engines/tiled.py`, `score.py`, `Dockerfile`; protos gRPC_Protos `2e4824c`.
- **2026-11-05 Retraced outlines are manual traces, not reviewed outlines (supersedes the 2026-11-04 entry's second
  half).** A person's traced outline belongs in the annotation database; approved model output does not need storing
  twice. Nothing can write there from the gallery yet (WCF refuses its token, the gRPC annotation service checks no
  per-volume rights, and both need the client to compute the volume shape from the stos transforms), so a retraced
  card's outline is stored on the segmentation server as the location's cached answer, a row that holds the polygon
  and no logits, never evicted. Viking proposes it as the person's trace and clears it with ForgetLocations when it
  saves the location. Only retraced cards send anything; an unedited card's model result is already kept by the
  build's job. Rejected: sending the outline alongside the model's logits (it mixed human and model output in one
  answer); rasterising the trace into logits (it would no longer be the traced polygon). Delivery is recorded on the
  card (`trace_pending`) so a server outage loses nothing. Later: a direct writer to the annotation database, after
  which the gallery writes and calls ForgetLocations instead. Where: `annotation-gallery/converter/serverreview.py`;
  protos gRPC_Protos `14dd53e`.
- **2026-11-04 Builds keep their results in the server cache; reviewed outlines go to the server.** A job per build
  (made on the first run, deleted with the build) keeps its proposals from eviction, so Viking opening a card later is a
  cache hit. An approved or retraced card's outline is stored as the location's reviewed outline against the
  LastModified the card was built from, so it lapses when the location is edited. Best effort: the review and the build
  never wait on the server. Where: `annotation-gallery/converter/serverreview.py`.

- **2026-11-02 Refreshing a Gold card discards edits and withdraws approval.** Why: a Gold card is reviewed, its mask
  edited into shape, then approved; only approved cards belong to the validation set. Refresh redraws the mask from the
  annotation database (OData) into `masks/` and `source_masks/`, so an edited mask must not survive it silently:
  the card is unapproved, its edit flags reset and stale thumbnails dropped, and the user re-reviews. Rejected:
  keeping the edits across a refresh (the redrawn source mask would disagree with the edited one, and approval would
  then vouch for a mask nobody reviewed). Where: `annotation-gallery/gold/web.py` (`refresh_card`), commit `2bb8f80`.
- **2026-11-02 OData reads retry on transient connection failures only.** Why: intermittent gallery refresh errors came
  from Docker Desktop's resolver failing the first lookup after idle (127.0.0.11 -> Pi-hole), a second try always
  worked. Three attempts, 1 s apart, on `URLError`; `HTTPError` is not retried, so a real server answer (404, 500) is
  never masked. Rejected for now: pinning `dns:` on the compose services (fixes the cause, not yet done). Where:
  `annotation-gallery/server.py` (`_read_odata_json`), commit `7f51214`.
- **2026-10-25 Thin branches by local thickness, not by unioning with the target.** Rejected: rebuilding a missing
  branch prompt from the union of the carried shape and the target mask, because it puts the answer in the prompt
  (teaches copying) and production has no target mask.
- **2026-10-25 Islands: training uses the islands on the target; production keeps all.** A large lobed polygon can
  branch, and the target may be the smaller branch; production returns one mask per island.
- **2026-10-25 The excluded outer band is 5% of depth, not of area.** Depth makes the polygon rule reduce to the circle
  rule; 5% of area would not (the outer 0.05 R of a disc is 9.75% of its area).
- **2026-10-25 Retire `circle_pull_through`.** The synthetic circle across the target's edge stood in for a carried
  circle; real carried circles and polygons replace it (with the next run; removing a family changes the prompt
  layout). Its v5 record (training only; it has no validation family): drawn for 8.3% of variants (configured 5%),
  70,302 in epoch 5 with 237 (0.3%) falling back to `circle_seed`; the hardest family by training loss, median 0.50,
  0.30, 0.29, 0.26, 0.24, 0.23 over epochs 0-5 (TensorBoard `train/loss_by_prompt`, sampled points), 1.3-1.5x
  `circle_seed` throughout, about 1.1x `circle_annotator` after epoch 0. It was still improving, and it is v5's only
  training on circles that cross the cell's edge, so retiring it depends on the export giving carried circles to
  enough targets (v5 link coverage was low: 619 of 40,998 RPC1 and 581 of 13,024 RPC2 locations had a linked outline).
- **2026-10-25 A real carried circle always replaces the simulated circle seeds** for a target that has one passing the
  overlap rule; validation keeps the simulated families everywhere for comparability.
- **2026-10-25 Carried shapes need at least 60% of their area on the target**, the rule `adjacent_poly_seed` used; the
  export records every overlap and the trainer filters.
- **2026-10-25 Tapered foreground circle seeds (v7, pending the eval).** In training, seed circles were inscribed in the
  traced polygon (accurate radius) and annotator circles, whose radii are unreliable, were only negatives, so only the
  negatives were tapered (v6, Oct 15). In production the seed is the annotator's circle, often oversized; the eval-only
  comparison on v5.4 is `docs/circle_seed_trust_eval.md`.
- **2026-10-25 Taper measured on v5.4 (inference only): helps oversized circles, costs recall on accurate ones; do not
  serve it on v5.4, train v7 with it.** Full v5 validation split, 26,494 samples per family, plain disc (edge
  confidence) vs tapered seed (`full_frac` 0.5, `zero_frac` 0.95), same model (`serve_epoch4.pt`):
  - `circle_oversize` (inscribed x 1.2-2): IoU 0.763 to 0.797, spill 0.166 to 0.131 (-21%), fragmentation 0.173 to
    0.116 (-33%), merge rate 0.56% to 0.48%, core recall 0.977 to 0.979.
  - `circle_mask` (inscribed x 0.95): IoU 0.895 to 0.895, spill 0.032 to 0.025, core recall 0.979 to 0.972, share of
    samples at the core-recall target 70.7% to 64.8%.
  - `circle_annotator` (annotator-like, smaller than inscribed): IoU 0.877 to 0.871, core recall 0.966 to 0.947, at the
    target 61.1% to 55.5%, spill 0.030 to 0.023.
  The baseline itself shows the problem: an oversized circle drops v5.4 from IoU 0.895 to 0.763, with 5x the spill and
  28x the merge rate of an accurate circle. A model trained on full discs reads the taper's weaker rim as "smaller
  object", so it shrinks every mask: good for oversized circles, a loss of recall for accurate and small ones. Training
  with the taper (v7) and the oversize augmentation should keep the spill reduction without the recall loss; that is the
  next measurement. Results: `/outputs/eval_v5.4_circle_seed_{edge,taper}`, `eval_v5.4_circle_seed_compare.txt`.
- **2026-10-25 Oversize augmentation and `circle_oversize` validation.** The annotator-like jitter only draws circles
  smaller than the inscribed one (`scale_range` 0.45-1.0 of depth), so training never showed an oversized circle; about
  10% of circle seeds scaled 1.2-2x, kept modest so the size cue survives.
- **2026-11-18 Converter card layouts (gallery, not the model).** The converter's "Process / branch" view places one
  structure's cards on a grid by how their locations are linked. Two layouts:
  - *Process / branch* (`static/process_layout.js`): processes are columns hung from their branch in Z order. A
    process's free end, once nothing is beside it, snakes in layers as tall as the screen's card rows, two columns
    apart, one turn card in the empty column; the layers per band are chosen to match the screen's shape. Before that,
    islands (card groups touching nothing) move into empty space in busy rows, and long straight runs between two
    branches through rows holding nothing else fold sideways in horizontal layers up to a screen wide, the freed rows
    removed. On RC1 structure 8888 this took the layout from 145 to 97 rows, on 5600 from 207 to 191 (2026-11-18).
  - *Process / branch (HV)* (`static/hv_layout.js`): an HV-style orthogonal tree drawing with Z vertical. Subtrees are
    boxes; the largest process on each free side of a branch hangs straight off it, the rest from a bus of connector
    cells on the branch's row; long processes wind (Chan et al. 2002); the wind height is the one of {4, 6, 8, 12, 16,
    24, none} whose drawing best matches the screen's shape.
  *Same-section merges* (`converter/merge.py`, 2026-11-18): proposals of one structure on one section that overlap in
  area (edge contact excluded, chains included) fold into one card, Viking's `SameStructureMerge` rule: the union goes
  to the survivor (most links, then lowest id), the others leave the page and their links move to the survivor; the
  batch lists them under `merge_location_ids` for deletion. RC1 5600 had 94 such groups, 8888 had 46: two parallel
  traces of the same neurites.
  Why connectors: requiring every pair of linked cards to touch is a unit-length grid embedding, NP-complete for trees
  of degree 4 (Bhatt & Cosmadakis 1987) and for binary trees (Gregori 1989), and impossible at a branch with more than
  four links. James chose connector cells over repeated "ghost" branch cards (2026-11-18).

## Discussion points

- **The Oct 13 circle-size measurement understated circle size.** It compared each circle's radius with the equal-area
  radius of its linked polygon, which exceeds the inscribed radius for elongated cells; annotators often oversize
  circles, which the median ratio of 0.45 hid (`docs/training_plan_assessment.md`, 1.3).
- **Size matching is learned only as far as training shows it.** The fully trusted core says "at least this much is
  object", which favours a soma over a thin process under the same circle, but oversize augmentation and carried-circle
  noise weaken the size cue; measured by the size map and the wrong-object rate.
- **Adjacent-section prompts were starved by link coverage**, not by design: 0.7% realised of a 15% share in v5.
- **An inference-only test of a new encoding** on a model trained with the old one shows the model's tolerance, not
  what training with the new encoding gives.

- **Fully masked tiles rotate by epoch** (James, q002593, 2026-12-31). Keeping one fixed quarter left 12,148 of v5's 15,957 full tiles never trained on. Epoch `e` now keeps the tiles whose fixed draw falls in the window of width `full_tile_keep_fraction` starting at `e` times that fraction (wrapping at 1): same cost per epoch, repeatable on resume, all tiles seen over four epochs. Applies from the next model; no measurement of its effect yet.

## References

- Bhatt, S. N., & Cosmadakis, S. S. (1987). The complexity of minimizing wire lengths in VLSI layouts. *Information
  Processing Letters*, 25(4), 263-267 (verify). Used for: unit-length grid embedding of trees is NP-complete, so the
  converter's HV layout draws connectors.
- Chan, T. M., Goodrich, M. T., Kosaraju, S. R., & Tamassia, R. (2002). Optimizing area and aspect ratio in
  straight-line orthogonal tree drawings. *Computational Geometry*, 23(2), 153-162 (GD 1996, LNCS 1190, 63-75).
  Used for: winding long chains into zig-zags to control a tree drawing's aspect ratio (converter HV layout).
- Gregori, A. (1989). Unit-length embedding of binary trees on a square grid. *Information Processing Letters*, 31(4),
  167-173 (verify). Used for: the same NP-completeness for binary trees.

- Hildebrand, T., & Rüegsegger, P. (1997). A new method for the model-independent assessment of thickness in
  three-dimensional images. *Journal of Microscopy*, 185(1), 67-75. doi:10.1046/j.1365-2818.1997.1340694.x (verify).
  Defines local thickness: the diameter of the largest sphere (disc, in 2-D) that fits inside the structure and contains
  the point. Used for: the local radius $D_\ell(p)$ (half its local thickness) in the depth-relative trust of branching
  shapes. The same operator is ImageJ/Fiji's "Local Thickness" plugin.
- Ravi, N., et al. (2024). SAM 2: Segment Anything in Images and Videos. arXiv:2408.00714. Used for: the model being
  fine-tuned.

## Open questions for a paper

- The plain-versus-tapered seed comparison on v5.4, then on a model trained with v7.
- Carried-circle and carried-polygon results by carried-centre depth and size ratio, once the export has them.
