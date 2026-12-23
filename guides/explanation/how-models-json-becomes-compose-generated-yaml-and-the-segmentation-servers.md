# How models.json becomes compose.generated.yaml and the segmentation servers

What `stack.ps1 viking-segmentation model` reads, what it writes, and how one row of `models.json` turns into a
running model server that the proxy can reach.

Each model server proposes outlines for Viking's Pen Mode and the galleries with its own weights
([Automatic segmentation](https://connectomes.pitt.edu/explanation/automatic-segmentation.html)). Which server answers a request depends only on its host name,
so the chain below decides which weights draw an annotator's outline. The commands are in
[Operate the segmentation server](../how-to/operate-the-segmentation-server.md); how the generated file fits into every
compose command is in
[How stack.ps1 builds a stack's compose command](https://github.com/jamesra/connectomes-deploy/blob/main/guides/explanation/how-stack-ps1-builds-a-stacks-compose-command.md#compose-cmd-files).

(models-json-overview)=

## From one table to containers and routes

```mermaid
flowchart TB
    accTitle: From models.json to running model servers
    accDescr: The model command runs the model script, rebuild-and-start.ps1, which reads models.json and writes three files. stack.ps1 merges the generated compose file, compose.generated.yaml, and starts the model server containers. The proxy map goes to viking-proxy and the names file to viking-certs.
    table["models.json"] --> script["model<br/>script"]
    script --> gen["generated<br/>compose"]
    script --> map["proxy<br/>map"]
    script --> names["cert<br/>names"]
    gen --> up["stack.ps1<br/>up"]
    up --> ctr["model<br/>servers"]
    map --> proxy["viking-<br/>proxy"]
    names --> certs["viking-<br/>certs"]
```

1. `stack.ps1 viking-segmentation model <prefix> <file>` checks that the stack is configured, creates the backend
   network when `VIKING_BACKEND_NETWORK` names one that is missing, and runs the stack's `ModelScript`,
   `SegmentationServer/rebuild-and-start.ps1` in the Sam2Trainer checkout, with the stack's merged settings.
2. The script updates the table and writes three files from **all** of its rows (below).
3. `stack.ps1` builds the compose command again, now with the generated file, and starts the rows the script
   selected.
4. The proxy and the certificate renewer read the other two files, on this host or after you copy them to the host
   that runs them.

(models-json-files)=

## The files

| File | Written by | What it holds | Edit it? |
|---|---|---|---|
| `Run/viking-segmentation/models.json` | `model`, from the arguments | One row per model server. | You may; the change takes effect at the next `model`. |
| `Run/viking-segmentation/compose.generated.yaml` | `model`, from the table | One compose service per row. | Never: the next `model` overwrites it. |
| `Data/viking-segmentation/proxy-models.map` | `model`, from the table | One line per row: `<host name> <upstream>;`. | No. Copy it to `Data/viking-proxy/models.d/segmentation.map` on the proxy's host, or set `SEGMENTATION_PROXY_MAP_DIR` and the script writes it there. |
| `Data/viking-segmentation/cert-names.names` | `model`, from the table | The rows' host names. | No. It goes to `Data/viking-certs/names.d/segmentation.names` the same way, through `SEGMENTATION_CERT_NAMES_DIR`. |
| `SegmentationServer/docker-compose.yml` (Sam2Trainer) | the repository | The default server, `segmentation-server`, and the template every row copies, `segmentation-model`. | No: a change goes through Sam2Trainer. |

The default server is not a row. It serves the bare `segmentation.<domain>` with the weights in `SAM2_CHECKPOINT`
(the run env), publishes host port 40443 (`SEGMENTATION_HTTPS_PORT`), and the proxy reaches it through `VIKING_UPSTREAM_SEGMENTATION`. Nothing
in `models.json` changes it.

(models-json-row)=

## What one row becomes

A row as `model v7 v7/v7.3.pt` writes it:

% check: skip sample file content from a rehearsal, not a command
```json
{ "prefix": "v7", "model": "v7/v7.3.pt", "port": 40445 }
```

Optional fields are `hostname`, `network`, `mac`, `ip`, `dhcpHostname`, `identitySegmentationService` and
`cacheMaxMemoryBytes`; every field is listed in
[Segmentation deployment](https://connectomes.pitt.edu/reference/viking/server/deployment/segmentation.html). The generated service for that row
on a host with a backend network, from the rehearsal:

% check: skip sample output from a rehearsal, not a command
```yaml
  segmentation-v7:
    extends:
      file: <Sam2Trainer checkout>/SegmentationServer/docker-compose.yml
      service: segmentation-model
    profiles: !reset []
    depends_on:
      segmentation-init:
        condition: service_completed_successfully
    environment:
      SAM2_CHECKPOINT: /models/v7/v7.3.pt
      SEGMENTATION_MODEL_NAME: "v7"
    volumes:
      - ${SEGMENTATION_CACHE_DIR:-${STACK_DATA_DIR}/cache}/segmentation-v7-inductor:/home/user/.cache/torch_inductor
      - ${SEGMENTATION_CACHE_DIR:-${STACK_DATA_DIR}/cache}/segmentation-v7-embeddings:/var/cache/segmentation-embeddings
    networks:
      - backend
```

Line by line:

- **`extends: segmentation-model`.** The image, GPU, certificate folder, models folder and shared results store come
  from the one template, so every row runs the same image tag.
- **`profiles: !reset []`.** The template is in the `template` compose profile, which is never turned on, so
  it never starts by itself. The reset takes that profile off the row, so the row starts with the stack.
- **`SAM2_CHECKPOINT`.** The row's weights, a path below the models folder (mounted read-only at `/models`).
  `<stem>.model.json` beside it tells the server the model's name and prompt encoding; without it the script warns
  `<file> has no <stem>.model.json beside it; the server will serve it as an unnamed model with the legacy encoding.`
- **`SEGMENTATION_MODEL_NAME`.** The prefix. Finished outlines are cached per model, so two rows never share
  cached outlines.
- **Two cache folders of its own.** A server deletes other checkpoints' folders it finds in its cache, so each row
  needs its own. `segmentation-init`, rewritten in the same file, creates them for every row before the servers
  start.
- **The network part** depends on the row's `network` (next section).

(models-json-network)=

## How the proxy reaches each row

The row's `network` decides two things at once: what the generated service gets, and the upstream in the proxy map.

| `network` | Generated service gets | Proxy map line | Used when |
|---|---|---|---|
| `backend` | `networks: [backend]`, the external Docker network `VIKING_BACKEND_NETWORK`; no ports | `<host name> segmentation-<prefix>:443;` | The default when `VIKING_BACKEND_NETWORK` is set: the proxy runs on this host ([Run the proxy and segmentation on one host over the backend network](https://github.com/jamesra/connectomes-deploy/blob/main/guides/how-to/run-the-proxy-and-segmentation-on-one-host-over-the-backend-network.md)). |
| `macvlan` | `network_mode: service:segmentation-net-<prefix>`, plus that helper container on the LAN with the row's `mac` and `ip` | `<host name> <ip>:443;` | The row has its own address on the LAN (macvlan). |

Two things follow:

- **A row without `network` follows `host.env`.** Adding or removing `VIKING_BACKEND_NETWORK` changes every such row
  from `backend` to `published` or back at the next `model`, and with it every line of the map. The containers and
  the map change together only when you run `model` for every row and then reload the proxy.
- **`port` is kept for every row, and never reused.** `model` gives a new row a port one above the highest any row
  has had, from 40445, even when it is a `backend` row; it is used only when the row is `published`. The highest is
  kept as `lastPort` in `models.json`, so a removed row's port is never handed to other weights: anything that still
  names it fails instead of reaching another model. A `published` row you add by hand without a `port` is refused
  ([below](#models-json-checks)); give it one above `lastPort`.

(models-json-run)=

## What the model command starts

The script returns the services to start; `stack.ps1` then runs `docker compose ... up -d --remove-orphans` with them.

| Command | Rows the script selects | What compose does |
|---|---|---|
| `model <prefix> <file>` | That row (added or changed) | Creates or recreates its container (`--force-recreate`), even when only the weights file changed in place. |
| `model <prefix>` | That row | Recreates it with the stored weights. |
| `model` | Every row | Recreates every model container: each model stops for its restart. |
| `model -Remove <prefix>` | None | Runs `up` for the whole stack without `--force-recreate`; `--remove-orphans` removes the deleted row's container, and the others say `Running`. |
| `model ... -DryRun` | None | Prints the generated file and any certificate warning; writes, creates and starts nothing. |

The default server and `segmentation-init` come along with every `up`; compose leaves them `Running` when nothing
in them changed. Other actions (`up`, `restart`, `config`, `logs`) read the generated file as it is: a row you add
to `models.json` by hand runs only after `model`.

After `up`, `stack.ps1` warns when other model containers still run an older build of the image
(`<stack>: <services> still run an older build of their image. ...`).

(models-json-certificate)=

### When the certificate names change

With `SEGMENTATION_CERT_NAMES_DIR` set, the script compares the names it is about to write with the ones in
`names.d`. What happens depends on `TLS_MODE` and `TLS_HOSTNAMES`:

| Case | What the script does | It prints |
|---|---|---|
| Every added or removed name is under a `*.<parent>` wildcard in `TLS_HOSTNAMES` | Writes the names; the certificate stays as it is. | `... The changed names are under a wildcard in TLS_HOSTNAMES, so the certificate stays as it is.` |
| `TLS_MODE` is `letsencrypt` or `acme-eab` and a name is not under a wildcard | **Stops before writing anything**, because the re-issue uses a new key and may sign users out. With `-Force` it writes the names and `stack.ps1` restarts `viking-certs`. | Without `-Force`: `Changing the certificate names (<name>) restarts viking-certs, which re-issues the certificate with a new key now: ... Run again with -Force to go ahead, or list *.segmentation.<domain> in TLS_HOSTNAMES so model names need no new certificate.` With `-Force`: `viking-certs will be restarted to re-issue the certificate with the new name now.` (after `-Remove`: `without the removed name now.`) |
| `TLS_MODE=manual` | Writes the names; restarts nothing. | Adding: `TLS_MODE is manual, so the certificate comes from you: it must cover the new name.` Removing: `TLS_MODE is manual: the certificate may keep the removed name until you next replace it.` |
| `-DryRun` | Writes nothing; the re-issue case is only a warning. | `WARNING: Changing the certificate names (<name>) restarts viking-certs, ...` |

`stack.ps1` passes `-Force` on to the model script, locally and with `-Target`:

```powershell
stack.ps1 viking-segmentation model v8 v8/v8.0.pt -Force
```

Listing `*.segmentation.<domain>` in `TLS_HOSTNAMES` avoids the question for every later model.

(models-json-checks)=

## What the script refuses

The script checks every row, not only the one you name, before it writes anything. Its messages:

| Message | Cause |
|---|---|
| `Prefix '<prefix>' must be a DNS label (letters, digits, '-').` | The prefix becomes the first label of the host name. |
| `'<prefix>' is not in <path>/models.json. Give a weights file: model <prefix> <file.pt>` | A new prefix without weights. |
| `Model '<file>' for '<prefix>' must be a file name or a path relative to <models folder> (for example v5/serve_epoch4.pt).` | An absolute path, `..`, or a drive letter. |
| `Model file not found: <path>` | The weights are not in the models folder (checked for the selected rows only). |
| `Rows '<a>' and '<b>' both use the host name <name>.` / `... both use port <n>.` | Two rows would collide. |
| `Row '<prefix>': network backend needs VIKING_BACKEND_NETWORK in host.env (the Docker network viking-proxy shares).` | A row says `backend` on a host without the network. |
| `Row '<prefix>' is published, but neither SEGMENTATION_UPSTREAM_HOST nor VIKING_COMPUTE_HOST says where viking-proxy reaches this host. ...` | A `published` row with nowhere to point the proxy. |
| `Row '<prefix>': network macvlan needs 'mac' (the DHCP reservation).` (also `'ip'`, or `SEGMENTATION_LAN_PARENT` and the others in the run env) | A `macvlan` row without its address. |
| `Row '<prefix>' is published but has no port. Give it a free host port in models.json (each row its own).` | A `published` row written by hand without `port`. |
| `Changing the certificate names (<name>) restarts viking-certs, which re-issues the certificate with a new key now: ...` | A name not under a wildcard would change the certificate ([When the certificate names change](#models-json-certificate)). |

A certificate that doesn't cover a selected row's name is only a warning
(`The certificate in <folder> does not cover <name>. ...`): the server waits for valid files and Viking's requests to
that name fail until the certificate covers it.
