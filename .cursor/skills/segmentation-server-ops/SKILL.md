---
name: segmentation-server-ops
description: Deploy, verify and test the Viking segmentation server on James's workstation (legacy local deploy from D:\Docker\Builds\SegmentationServer) - rebuild one model's container, wait for health, prove a real segment through the demo API, run the server's pytest suite in Docker, and know where each cache lives. Use when asked to deploy or redeploy a segmentation model locally, check that a server answers, change a model's cache settings, or run the server tests.
---

# Segmentation server: local deploy, verify, test

The server code is `SegmentationServer/` in this repo. Hosts other than the workstation (Build2) deploy through
connectomes-deploy (`deploy/stacks.psd1`, stack `viking-segmentation`); this skill covers the workstation only.

## Models and ports (workstation)
- Config: `D:\Docker\Builds\SegmentationServer\models.json` (not in a repo; no commit). One row per model: `prefix`,
  `model` (under `D:\Docker\Run\segmentation-server`), `port`, optional `embeddingCacheDir`/`embeddingCacheMaxBytes`.
- Compose project `viking`; containers `viking-segmentation-<prefix>-1`.
- TLS port / demo HTTP port: v3 40445/40545, sem-v1 40447/40547, latest 40449/40549. The demo port is published on
  127.0.0.1 only (James, q001326), so the demo API is reachable from the workstation itself.

## Redeploy one model
Two scripts share the name: `D:\Docker\Builds\SegmentationServer\rebuild-and-start.ps1` (workstation, below) and
`SegmentationServer\rebuild-and-start.ps1` in this repo (connectomes-deploy hosts, run by `stack.ps1 ... model`).
Rehearse the repo one in a scratchpad layout: set `STACK_RUN_DIR`, `STACK_DATA_DIR`, `VIKING_DOMAIN` (plus
`SEGMENTATION_UPSTREAM_HOST`, `TLS_MODE`, `SEGMENTATION_CERT_NAMES_DIR` as the case needs) and put the weights files
under `<STACK_DATA_DIR>/models`.

```powershell
& D:\Docker\Builds\SegmentationServer\rebuild-and-start.ps1 <prefix> -ServerRoot D:\src\git\Sam2Trainer -SkipProxy *> <scratchpad>\deploy_<prefix>.log
```
- About 20-50 s of downtime for that model only; the others keep running. If `compose up` fails with "port is already
  in use" (Docker Desktop is slow to release the old binding), the container is left `Created`: run
  `docker start viking-segmentation-<prefix>-1`, retrying every 5 s for a minute.
- Wait for health with a poll loop (a bare `Start-Sleep` is blocked):
  `while ((docker ps --filter name=viking-segmentation-<prefix> --format '{{.Status}}') -notmatch 'healthy\)') { [Threading.Thread]::Sleep(5000) }`
- Then check the log: `docker logs viking-segmentation-<prefix>-1 2>&1 | Select-String 'Embedding disk cache|Result cache|Tile store|Permission'`.

## Prove a real segment (demo API, plain HTTP on the demo port)
```powershell
$h=@{'X-Demo-Client'='1'}   # without it: 403
$r=Invoke-WebRequest -Method Post -Uri http://127.0.0.1:<demo>/api/images -Headers $h -ContentType image/png -InFile <png>
Invoke-WebRequest -Method Post -Uri "http://127.0.0.1:<demo>/api/images/$($r.Headers['X-Image-Id'])/segment" -Headers $h `
  -ContentType application/json -Body '{"points":[{"x":603,"y":564,"label":1}]}'
```
Use `SegmentationServer\Example\images\RC1_111_D1_X72192-73216_Y63488-64512.png` with point (603, 564); expect 200
and a segment score around 0.9.

## Coordinate space and server-read tiles
(James accepted this text on the review site, q002174, 2026-12-18. The field's comment is in
`gRPC_Protos/Common/geometry.proto`.)

- `TileGrid.space` is MOSAIC or VOLUME. UNSPECIFIED is refused with INVALID_ARGUMENT. The server copies the field into
  the cache key and never converts one space into the other.
- Viking sends single-section requests in MOSAIC (from client 1.2.168). CMP sections are mosaic-space tiles
  transformed on the fly, like TEM, so the same rule applies. A section at the root of the registration tree has no
  slice-to-volume transform, so MOSAIC and VOLUME are the same pixels there; the request must still say MOSAIC for
  the server to read it.
- It still sends VOLUME for: painted bitmaps (a paint command's foreground seed, a painted background): not yet done,
  not a data reason; they are painted on the viewer's grid and would have to be resampled through the section's
  inverse transform, which can be done and is not scheduled. Bracketed channels (blend, colour, colorize, meshes):
  the client composes them at draw time, and a blend may draw other sections. A channel drawn from another section:
  the request crosses sections, which share only volume space. Prompts or windows the section transform does not map
  whole: points outside its coverage have no mosaic position, so they are sent as drawn.
- The server reads a cell itself only for MOSAIC cells that meet the conditions in the proto comment
  (`tile_source.is_plain_mosaic_cell`, then `_locate`). To check one request: the `SegmentTiles req=...` start line
  shows `peer`, `agent`, `space`, `context`, `ch` and `ds`; a `GetHeldTiles` line shows `readable=` and `missing=`.
  `readable=0` with `space=volume` means the client chose VOLUME; with `space=mosaic`, check the context is local to
  this server, the volume and channel names match the VikingXML, and the VikingXML was read ("VikingXML ... could not
  be read" in the log). The client logs `space=` on each SegmentAsync line in `viking-seg-diag.log`.
- Known parity risks of server-read tiles: it ignores `transform`, and quantized tiles use the section's automatic
  window and gamma, not a user's contrast (see the parity rule).

## Caches
- Embedding disk store: off unless `SEGMENTATION_EMBEDDING_CACHE_MAX_BYTES` > 0; when off, old stamp folders are purged
  at startup. Uploaded tiles still go to `<SEGMENTATION_EMBEDDING_CACHE>/tiles` (8 GiB cap) - expected, not a leak.
- Result store: `D:\Docker\cache\segmentation-results`, zlib-compressed, 16 GiB cap per volume.
- Host folders default to `D:\Docker\cache\segmentation-<prefix>-*`. Keep caches on D:: the WSL disk
  (`\\wsl.localhost\Ubuntu\...`) is all of F:, so a cache there competes with the training data for the same space.
- The container runs as uid 1001; a cache folder you create by hand must be writable by it.
- Recreating a container keeps its caches: compile (`segmentation-<prefix>-inductor`, inductor/triton/autotune)
  and tiles/embeddings (`segmentation-<prefix>-embeddings`) are per-model bind mounts under the cache root
  (`SEGMENTATION_CACHE_DIR`, default `<STACK_DATA_DIR>/cache`). On a stack.ps1 host, recreate one model with
  `stack viking-segmentation restart -Service <svc>` (keeps its models.json row, port and cert names; never
  `-Remove` and re-add). To clear one model's cache: `down -Service <svc>`, then
  `docker run --rm -v <cacheRoot>/segmentation-<prefix>-inductor:/w <server image> sh -c 'rm -rf /w/*'` (files are
  uid 1001), then `up -Service <svc>`; the first requests recompile. Never clear the shared `segmentation-results`
  for one model.

## Server tests
```
docker run --rm --gpus all -v D:/src/git/Sam2Trainer:/repo -w /repo/SegmentationServer/segmentation_server --entrypoint bash viking-segmentation-server:latest -c "pip install -q --break-system-packages pytest pytest-asyncio hypothesis cryptography; python3 -m pytest -q -p no:cacheprovider tests"
```
Run it from PowerShell, or from Git Bash with `MSYS_NO_PATHCONV=1`; anything with nested quotes goes in a scratchpad
`.sh` mounted at `/s`. Without pytest-asyncio the async tests fail; without `--gpus all` more tests skip.
Baseline: all pass (781, 1 skip with `--gpus all`, 2026-12-14).
- To show a new test catches the bug, run it against the old code: copy `segmentation_server` and `tests` to
  `/tmp/old`, overwrite the file with `git show HEAD:<path>`, and run with `PYTHONPATH=/tmp/old:/repo`
  (`prompt_encoders` is at the repo root).
