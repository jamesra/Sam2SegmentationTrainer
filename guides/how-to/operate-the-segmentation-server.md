# Operate the segmentation server

Add, swap or retire a SAM2 model on the GPU compute host, check that the GPU is in use, and keep the
caches in bounds, with `stack.ps1 viking-segmentation`.

The segmentation server proposes outlines for Viking's Pen Mode and the gallery
([Automatic segmentation](https://connectomes.pitt.edu/explanation/automatic-segmentation.html)). A model that was trained on a different
prompt encoding, or that runs on the CPU, does not fail loudly: it gives worse or slower outlines. The checks below
catch both. How the stack is put together (ports, proxy routes, macvlan, TLS, prebuilt images):
[Segmentation deployment](https://connectomes.pitt.edu/reference/viking/server/deployment/segmentation.html). Every command runs on the dev
box in PowerShell 7.

## What runs

- `segmentation-server`: the default model, served as `segmentation.<domain>`. Its weights file is `SAM2_CHECKPOINT`
  in `Run/viking-segmentation/viking-segmentation.run.env`.
- `segmentation-<prefix>`: one container per row of `Run/viking-segmentation/models.json`, served as
  `<prefix>.segmentation.<domain>`.

All of them run the same image and share the GPU. Weights and their `<stem>.model.json` manifests sit in
`<root>/Data/viking-segmentation/models` (mounted read-only at `/models`).

## Check the servers

1. Container state. Normal is `Up ... (healthy)` for every server; a fresh start shows `(health: starting)` for up
   to 10 minutes while it waits for the certificate and loads the model:

   ```powershell
   stack.ps1 viking-segmentation status -Target compute
   ```

2. The server's own start-up lines:

   ```powershell
   stack.ps1 viking-segmentation logs -Target compute -Tail 2000
   ```

   Add `-Service segmentation-<prefix>` for a model row. Normal, in order: `Using device: cuda`,
   `Serving <model>` (the name, version and prompt encoding from the manifest), `Server started, TLS gRPC on ...`,
   and a few minutes later `Switched to compiled image encoder`.

3. Ask the server directly. Prints nothing and exits 0 when it answers; otherwise
   `segmentation server is not healthy: <reason>`:

   % check: skip runs inside the segmentation container on the GPU host
   ```powershell
   stack.ps1 viking-segmentation exec -Service segmentation-server -Target compute -- python3 -m segmentation_server.healthcheck
   ```

To see which model a host name reaches through the proxy, and which model proposed a given outline:
[Check which model answered an outline](https://connectomes.pitt.edu/how-to/check-which-model-answered-an-outline.html).

## Check the GPU

1. On the host, `stack.ps1 doctor -Target compute` prints `[OK  ] GPU: <name>, <driver>` and
   `docker GPU runtime available`.
2. Inside a server:

   % check: skip runs inside the segmentation container on the GPU host
   ```powershell
   stack.ps1 viking-segmentation exec -Service segmentation-server -Target compute -- nvidia-smi
   ```

   Every server process holds about 1 GiB of GPU memory for its model, plus up to 512 MiB of cached embeddings
   (`--gpu-cache-max-bytes`); older embeddings move to host memory, capped at 8 GiB (`--cache-max-memory-bytes`,
   `cacheMaxMemoryBytes` in its `models.json` row). See [Capacity of the services](https://connectomes.pitt.edu/reference/capacity-of-the-services.html).
3. The image needs an Ada (sm_89) or newer GPU and host driver 595 or newer. On an older GPU or driver the container
   does not start.

## Add a model

You need the exported weights `<name>.pt` and their `<name>.model.json`
([Train a segmentation model](https://connectomes.pitt.edu/how-to/train-a-segmentation-model.html), step 7).

1. Copy both files into the models folder on the compute host, for example into a subfolder
   `<root>/Data/viking-segmentation/models/v7/`.
2. Add the row and start its server. The prefix becomes the host name `v7.segmentation.<domain>`:

   ```powershell
   stack.ps1 viking-segmentation model v7 v7/v7.3.pt -Target compute
   ```

   The script checks the weights file, writes `models.json` and `compose.generated.yaml`, starts the container,
   and lists every server with `*` beside the ones it started. It warns, without stopping, when the certificate
   does not cover the new name.

   With `SEGMENTATION_CERT_NAMES_DIR` set, `TLS_MODE` `letsencrypt` or `acme-eab`, and no `*.segmentation.<domain>`
   in `TLS_HOSTNAMES`, it instead **stops before writing anything**:
   `Changing the certificate names (v7.segmentation.<domain>) restarts viking-certs, which re-issues the certificate with a new key now: ... Run again with -Force to go ahead, or list *.segmentation.<domain> in TLS_HOSTNAMES so model names need no new certificate.`
   The re-issue may sign users out. List the wildcard, or go ahead with `-Force` in a
   maintenance window
   ([When the certificate names change](../explanation/how-models-json-becomes-compose-generated-yaml-and-the-segmentation-servers.md#models-json-certificate)).
3. A new name needs a DNS record of its own (there is no wildcard record) and a certificate that covers it
   (`*.segmentation.<domain>` in `TLS_HOSTNAMES` covers every prefix).
   When the proxy runs on another host, copy the proxy map it reports there as described in
   [Segmentation deployment](https://connectomes.pitt.edu/reference/viking/server/deployment/segmentation.html), then load it without stopping
   the other names (a reload, not a restart):

   ```powershell
   stack.ps1 viking-proxy exec -Target web -- nginx -t
   stack.ps1 viking-proxy exec -Target web -- nginx -s reload
   ```

4. Check it as in [Check the servers](#check-the-servers), with `-Service segmentation-v7`. The `Serving ...` line
   must name the model and encoding you expect.
5. Make it selectable in Viking: in the Identity management site, **Services > Segmentation Services > Create**,
   Endpoint `https://v7.segmentation.<domain>/`. Then on the service **Edit**, add the annotated volumes under
   **Assigned annotated volumes**, and in **Permissions** grant **User** to the groups who should see it
   ([Manage users and permissions](https://connectomes.pitt.edu/how-to/manage-users-and-permissions.html)).
6. Open a volume in Viking, pick the new service in **Annotation > Select Segmentation Service…**, and segment a
   few cells you know.

## Swap or retire a model

| Task | Command or step |
|---|---|
| Serve different weights under the same prefix | Copy the files, then `stack.ps1 viking-segmentation model v7 v7/v7.4.pt -Target compute` |
| Reload a row after replacing its file in place | `stack.ps1 viking-segmentation model v7 -Target compute` (weights load only at start; `model` recreates the selected rows) |
| Recreate every row | `stack.ps1 viking-segmentation model -Target compute` |
| Change the default model | Set `SAM2_CHECKPOINT=/models/<file>.pt` in the run env, then `stack.ps1 viking-segmentation restart -Target compute` |
| Retire a model | [Retire or rename a segmentation model row safely](retire-or-rename-a-segmentation-model-row-safely.md): `model -Remove`, then Identity, DNS, certificate names and caches, in that order |
| See what a change would write, without writing it | `stack.ps1 viking-segmentation model v7 v7/v7.4.pt -DryRun -Target compute` |

Results are cached per model version, so new weights never reuse the old model's outlines.

## Caches

Every path is under `<root>/Data/viking-segmentation/cache/` (`SEGMENTATION_CACHE_DIR`). `<name>` is `default` or the
row's prefix.

| Folder | Holds | Safe to delete? |
|---|---|---|
| `segmentation-<name>-inductor` | The compiled image encoder (torch inductor). | Yes, with that server stopped. The next start compiles again, which takes minutes; outlines are served meanwhile. |
| `segmentation-<name>-embeddings` | `tiles/`: uploaded tile images, capped by `SEGMENTATION_TILE_CACHE_MAX_BYTES` (8 GiB). Encoded-tile files only when `SEGMENTATION_EMBEDDING_CACHE_MAX_BYTES` is set; otherwise the server removes old ones at start. | Yes, with that server stopped. Clients upload the tiles again. |
| `segmentation-results` | One SQLite file per volume, shared by every server: finished outlines, **manual traces from the gallery** and jobs. Capped per volume by `SEGMENTATION_RESULTS_MAX_BYTES` (16 GiB) and optionally by `SEGMENTATION_RESULTS_MAX_AGE_DAYS`. Rows linked to a job (kept cells) do not count toward that cap; they have their own per-volume cap, `SEGMENTATION_RESULTS_KEPT_MAX_BYTES` (8 GiB, `0` for none). Past it a request fails with `RESOURCE_EXHAUSTED` (`Kept-cell storage for <volume> is full ...`) until a job is deleted. | **No.** Manual traces exist nowhere else. Lower the caps in the run env and restart instead; the server evicts the least recently used outlines, never traces or rows linked to a job. |

To clear one server's inductor or tile cache, on the compute host. `<svc>` is `segmentation-server` for the default
model, else `segmentation-<prefix>`; `<name>` in the folder is `default` or `<prefix>`. `down -Service` stops and
removes only that container: the row, its port and the certificate names stay, and the other servers keep running.

1. Note the server image the container runs:

   % check: skip runs on the GPU compute host
   ```bash
   docker ps --format '{{.Names}} {{.Image}}'
   ```

2. Stop that one server:

   % check: skip runs on the GPU compute host
   ```powershell
   stack.ps1 viking-segmentation down -Service <svc> -Target compute
   ```

3. Empty only that folder with a throwaway container (the files belong to uid 1001, so `sudo` is not needed).
   Use `-embeddings` instead of `-inductor` for the tile cache:

   % check: skip runs on the GPU compute host
   ```bash
   docker run --rm -v <root>/Data/viking-segmentation/cache/segmentation-<name>-inductor:/w <server image> sh -c 'rm -rf /w/*'
   ```

4. Start it again. The first requests are slow while it compiles again:

   % check: skip runs on the GPU compute host
   ```powershell
   stack.ps1 viking-segmentation up -Service <svc> -Target compute
   ```

Never empty `segmentation-results` for one model: it is shared and holds manual traces. A plain
`stack.ps1 viking-segmentation restart -Service <svc> -Target compute` recreates the container and keeps both caches;
use it to pick up a changed bind-mounted file or run env setting. Never point a cache at a network share: the results
store is SQLite.

## Settings in the run env

Set these in `Run/viking-segmentation/viking-segmentation.run.env` and apply them with
`stack.ps1 viking-segmentation restart -Target compute`. An empty key keeps the server's default. They apply to every
server of the stack. The error messages name the key to raise
([Segmentation server error messages](https://connectomes.pitt.edu/reference/segmentation-server-error-messages.html)).

| Key | Default | Limits |
|---|---|---|
| `SEGMENTATION_MAX_TILES` | 64 | Tiles in one request |
| `SEGMENTATION_MAX_MASK_TILES` | 256 | Tiles under the foreground prompt, and mask tiles |
| `SEGMENTATION_MAX_POINTS` | 512 | Foreground or background points in one request |
| `SEGMENTATION_MAX_SHAPES` | 512 | Foreground or background shapes in one request |
| `SEGMENTATION_MAX_ANSWER_TILES` | 4096 | Tiles one `MaskTiles` message lists |
| `SEGMENTATION_MAX_ISLANDS` | 16 | Separate pieces of one prompt |
| `SEGMENTATION_MAX_CONCURRENT_STREAMS` | 32 | Tile streams open at once on one server |
| `SEGMENTATION_MAX_CONCURRENT_RPCS` | 256 | Calls one server works on at once |
| `SEGMENTATION_TILE_ANSWER_TIMEOUT_SECONDS` | 60 | How long the server waits for the client's tiles before it gives up |
| `SEGMENTATION_TILE_SHARE_TIMEOUT_SECONDS` | 5 | How long a stream waits for another stream's upload of the same tile (0 turns sharing off) |
| `SEGMENTATION_EMBEDDING_RAM_ENTRIES` | 4 | Tile embeddings kept in host memory (0 turns it off) |
| `SEGMENTATION_ODATA_TEMPLATE` | derived from the volume's VikingXML | OData root per volume; `{volume}` is replaced |

The disk caps (`SEGMENTATION_TILE_CACHE_MAX_BYTES`, `SEGMENTATION_EMBEDDING_CACHE_MAX_BYTES`,
`SEGMENTATION_RESULTS_MAX_BYTES`, `SEGMENTATION_RESULTS_KEPT_MAX_BYTES`, `SEGMENTATION_RESULTS_MAX_AGE_DAYS`) are under **Caches** above.

## Troubleshooting

| Message (server log unless noted) | Cause | Fix |
|---|---|---|
| `Using device: cpu` | The container sees no GPU. | `stack.ps1 doctor -Target compute`: driver and `nvidia-container-toolkit`. Then `restart`. |
| `Waiting up to 120s for TLS certificate files (cert=/tls/fullchain.pem, key=/tls/privkey.pem)`, then `Cannot start: TLS certificate files not found after 120s ...` | No certificate on the compute host. | `stack.ps1 certs push -From web`. The container retries by itself. |
| `PermissionError: [Errno 13] Permission denied: '/tls/privkey.pem'` | The key is group-restricted and the server (uid 1001) is not in that group. | Set `TLS_KEY_GID` in `host.env` to the key's group, then `restart`. |
| `Background image-encoder compile failed; staying on eager` | Compile failed or did not match the eager encoder. Outlines are still correct, only slower. | Clear that server's inductor cache (**Caches** above). Report it if it repeats. |
| `<file>.pt has no <stem>.model.json or ...; treating it as a tiled model with the legacy flat mask prompt` | The manifest is missing. A model trained on another encoding gives worse outlines without an error. | Copy the `.model.json` next to the weights and reload the row. |
| The server refuses to start, naming an encoding | The manifest names a prompt encoding this image does not implement. | Update the image ([Deploy and update stacks](https://github.com/jamesra/connectomes-deploy/blob/main/guides/how-to/deploy-and-update-stacks.md)), or serve another model. |
| `Model file not found: <path>` (from `model`) | Wrong path, or the file is not in the models folder. | Paths are relative to the models folder: `v7/v7.3.pt`. |
| `'<prefix>' is not in .../models.json. Give a weights file: model <prefix> <file.pt>` (from `model`) | A new prefix without weights. | Add the file name. |
| `Rows '<a>' and '<b>' both use port <n>.` (from `model`) | Two rows share a port. | Edit `models.json`: give one row a port above `lastPort`. |
| `Row '<prefix>' is published but has no port. ...` (from `model`) | A `published` row written by hand without `port`. | Give it a port above `lastPort` in `models.json`. |
| `Changing the certificate names (<name>) restarts viking-certs, ... Run again with -Force to go ahead, ...` (from `model`) | The new or removed name is not under a wildcard and the certificate would be issued again. Nothing was written. | Step 2 of [Add a model](#add-a-model). |
| `<prefix>.segmentation.<domain>` fails, the default model works | Proxy map or certificate. | [Troubleshoot the server hosts](https://github.com/jamesra/connectomes-deploy/blob/main/guides/how-to/troubleshoot-server-hosts.md), **Proxied names**. |
| Viking does not list the new model | No Segmentation Service in Identity, no assigned context, or no **User** grant. | Step 5 of [Add a model](#add-a-model). |
