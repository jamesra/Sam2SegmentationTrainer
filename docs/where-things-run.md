# Where things run and who depends on them

*Role-level page. The values (containers, ports, hosts, paths, shares, schedules) are in the workstation environment
map, `connectomes-environments/workstation.md` (private repo), section "Sam2Trainer: where things run".*

## Purpose

Sam2Trainer trains models for use by the segmentation server. Good segmentation is faster for people tracing cells in Viking: the **segmentation server** answers Viking's
"segment this" requests, the **trainer** produces the models it serves, and the **annotation gallery** is where people
review the training masks. Nothing here may change what the tissue looks like to a scientist: a mask or a tile that is
wrong is worse than a slow one (accuracy first, see the scientific-goal rule).

Good models are trained using the same prompts or similar mechanisms of prompt generation that Viking and other clients will produce when operated by the users.

## Roles

- The trainer needs the NAS (runs, TensorBoard events), the GPU and the WSL data disk (mirrored training sets).
- The galleries need Identity for sign-in, the annotation OData service and a segmentation server.
- The segmentation server needs Identity and the model weights; it shares the GPU with training.
- On the dev box the training set and the review approvals are authoritative (James, 2026-12-17); the NAS copy is
  mirrored one way to the dev box, and a one-way mirror keeps the review state safe. Details and schedules: the map.
- Before restarting, recreating or moving a container, read the map's section and check `docker ps`.
