(retire-segmentation-model)=

# Retire or rename a segmentation model row safely

Take one row of `models.json` out of service, or move a model to a new prefix, and clean up everything
`model -Remove` leaves behind: the Identity resource, DNS, certificate names, cache folders, the freed port and
annotators' saved addresses.

> [!NOTE]
> The command output below comes from a rehearsal on scratch folders on 2026-12-07 (see `sources:`). Nothing on a
> live host was changed while writing this page.

A model row decides which weights draw the outlines an annotator accepts in Pen Mode. Retiring one carelessly does
not lose annotations, but it can sign every user out when the certificate is issued again without the old name, and
it breaks anything that still names the old port or address. The steps below avoid both. What a row is and how it becomes a container and a proxy line:
[How models.json becomes compose.generated.yaml and the segmentation servers](../explanation/how-models-json-becomes-compose-generated-yaml-and-the-segmentation-servers.md).

The commands run on the host that runs `viking-segmentation`, layout root `/srv/docker`. From the dev box, add
`-Target compute` ([Operate the segmentation server](operate-the-segmentation-server.md)).

(retire-model-leaves)=

## What `model -Remove` changes and what it leaves

`stack.ps1 viking-segmentation model -Remove <prefix>` deletes the row from `models.json`, writes the generated
compose file, the proxy map and the certificate names again from the rows that are left, and runs `up` without
recreating the other models; compose removes the old container as an orphan.

| Thing | After `model -Remove` | Who cleans it up |
|---|---|---|
| The row in `models.json` | Gone. A second `-Remove` stops with `'<prefix>' is not in <path>/models.json.` | Nothing to do. |
| The container `segmentation-<prefix>` (and `segmentation-net-<prefix>` for a `macvlan` row) | Removed. The other models keep running. | Nothing to do. |
| `proxy-models.map` | Written without the name. With `SEGMENTATION_PROXY_MAP_DIR` set it is already in the proxy's `models.d` folder. | You: copy it to the proxy's host if the proxy runs elsewhere, then reload the proxy ([step 4](#retire-model-steps)). |
| `cert-names.names` | Written without the name. With `SEGMENTATION_CERT_NAMES_DIR` set, `TLS_MODE` not `manual` and the name not under a wildcard, `model -Remove` **stops before writing anything** and asks for `-Force`; with `-Force`, `stack.ps1` restarts `viking-certs` at once, which re-issues the certificate. | You: plan for it ([Before you start](#retire-model-before)). |
| The name in DNS | Still there. The proxy now sends it to its default upstream (the IIS host), which presents a certificate for another name. | Your DNS owner, on request. |
| The Segmentation Service in Identity | Still listed, with its assigned annotated volumes and grants. | You, in the management site. |
| Annotators' saved address | Viking keeps the last-used service address. At the next sign-in the picker flags an address Identity no longer lists as `not listed by Identity (retired?)` and does not preselect it, and links and launch codes open the picker. Until the annotator picks another service, a running Viking keeps using it. | Each annotator, once you tell them. |
| The weights `<file>.pt` and `<stem>.model.json` | Still in `Data/viking-segmentation/models`. | Keep them while anyone may need to reproduce outlines made with that model. |
| The cache folders `segmentation-<prefix>-inductor` and `-embeddings` | Still on disk. `segmentation-init` stops creating them, nothing uses them. | You, [step 6](#retire-model-steps). |
| Outlines in `segmentation-results` | Still in the shared per-volume store, keyed by model version. | Nobody: they are evicted under the store's caps. Never delete the store: it holds the gallery's manual traces. |
| The row's host port (published rows) | Free, and never given to another row: new rows get a port above `lastPort` in `models.json`. Anything that still names it fails to connect. | You: anything that names the port, [Before you start](#retire-model-before), step 3. |
| A `macvlan` row's MAC and IP | The DHCP reservation stays with your network team. | Your network team, if you ask. |

The rehearsal, after rows `v7` (port 40445) and `v8` (port 40446), with `TLS_MODE=letsencrypt` and no
`*.segmentation.<domain>` wildcard in `TLS_HOSTNAMES`. Without `-Force` it stopped and wrote nothing:

% check: skip sample output from a rehearsal, not a command
```text
Changing the certificate names (v7.segmentation.example.org) restarts viking-certs, which re-issues the
certificate with a new key now: Identity reloads it and the servers that use it restart, so clients reconnect
and may have to sign in again. Run again with -Force to go ahead, or list *.segmentation.example.org in
TLS_HOSTNAMES so model names need no new certificate.
```

With `-Force`:

% check: skip sample output from a rehearsal, not a command
```text
Wrote the proxy map to <root>/Data/viking-proxy/models.d. Load it with a reload, not a restart (a bad line in a restart takes every name down): stack.ps1 viking-proxy exec -- nginx -t, then stack.ps1 viking-proxy exec -- nginx -s reload.
Wrote the certificate names to <root>/Data/viking-certs/names.d. viking-certs will be restarted to re-issue the certificate without the removed name now.

Segmentation servers (models.json):
    v8.segmentation.example.org                          v7/v7.3.pt                         published
  removed: segmentation-v7
  (* started by this run. A new host name needs a DNS record; viking-proxy routes it by SNI.)
```

With the wildcard listed the second line reads `The changed names are under a wildcard in TLS_HOSTNAMES, so the
certificate stays as it is.`, and with `TLS_MODE=manual` it reads `TLS_MODE is manual: the certificate may keep the
removed name until you next replace it.` A following `model v9 ...` was given a port above every earlier one, never
40445.

(retire-model-before)=

## Before you start

1. **Who uses the model.** In the Identity management site, open **Services > Segmentation Services**, then the
   model's service: note its **Assigned annotated volumes** (the annotated volumes) and who has **User** on it
   ([Manage users and permissions](https://connectomes.pitt.edu/how-to/manage-users-and-permissions.html)). These are the people to tell.
2. **Whether the certificate changes.** Read the renewer's start line on the host that runs `viking-certs`:

   ```bash
   stack.ps1 viking-certs logs -Tail 500
   ```

   Find the last line with `mode=... cert=... names=...`. If `names=` lists `*.segmentation.<domain>`, the model
   names under it are left out of the request, so removing one changes nothing on the certificate. If it lists the
   model's own name and `TLS_MODE` is not `manual`, removing the name issues a new certificate with a new key, which
   signs everyone out. `model -Remove` then stops and asks for `-Force` (step 2 below). Run the steps in a
   maintenance window and tell users first.
3. **What names the port.** For a `published` row, look for the row's port (from `models.json`) in anything that
   reaches a model by host port instead of by name, for example the gallery converter's
   `GALLERY_SEGMENTATION_TARGET` (`host:port`; the dev box's `docker/compose.cursor-dev.yaml` in Sam2Trainer defaults
   it to `host.docker.internal:40448`). Point it at another model first: once the row is gone that setting fails to
   connect. The port is never given to a later row, so it cannot reach different weights.
4. **Tell annotators** which service to pick instead, under **Annotation > Select Segmentation Service…**.

(retire-model-steps)=

## Retire a row

1. Read the row and keep a copy of the table:

   ```bash
   cp /srv/docker/Run/viking-segmentation/models.json /srv/docker/Run/viking-segmentation/models.json.bak-$(date +%Y%m%d-%H%M%S)
   cat /srv/docker/Run/viking-segmentation/models.json
   ```

2. Remove the row:

   ```bash
   stack.ps1 viking-segmentation model -Remove v7
   ```

   The list it prints no longer has the name and ends with `removed: segmentation-v7`. Compose prints `Removed`
   (orphan) for the container and `Running` for the others: no other model restarts.

   If it stops with `Changing the certificate names (v7.segmentation.<domain>) restarts viking-certs, ...`, it has
   written nothing. Inside the window from [Before you start](#retire-model-before), step 2, run it with `-Force`.
   ([When the certificate names change](../explanation/how-models-json-becomes-compose-generated-yaml-and-the-segmentation-servers.md#models-json-certificate)):

   ```powershell
   stack.ps1 viking-segmentation model -Remove v7 -Force
   ```
3. Check the name is out of both files:

   ```bash
   grep -c 'v7.segmentation' /srv/docker/Data/viking-segmentation/proxy-models.map /srv/docker/Data/viking-segmentation/cert-names.names
   ```

   Both counts must be `0`.
4. Load the new map in the proxy. On this host (`SEGMENTATION_PROXY_MAP_DIR` set), `nginx -t` and reload; with the
   proxy on the web host, copy the map there first (ask the person who runs your server):

   ```bash
   stack.ps1 viking-proxy exec -- nginx -t
   stack.ps1 viking-proxy exec -- nginx -s reload
   ```

   No other name stops, and open connections stay. Copy `cert-names.names` to the web host only in the window
   from [Before you start](#retire-model-before), step 2; a name left on the certificate does no harm.
5. In the Identity management site, delete the model's Segmentation Service (**Services > Segmentation Services**,
   the service, **Delete**). Viking stops offering it at the next sign-in.
6. Delete the row's two cache folders. The container is gone, so nothing holds them:

   ```bash
   ls /srv/docker/Data/viking-segmentation/cache/
   sudo rm -r /srv/docker/Data/viking-segmentation/cache/segmentation-v7-inductor /srv/docker/Data/viking-segmentation/cache/segmentation-v7-embeddings
   ```

   Leave `segmentation-results` and every other row's folders alone ([Operate the segmentation server](operate-the-segmentation-server.md), **Caches**).
7. Ask your DNS owner to delete `v7.segmentation.<domain>`, and your network team to release a `macvlan` row's
   reservation. Close the row's port in the host firewall if you opened it.
8. When the table is right, delete the backup from step 1.

(rename-model)=

## Rename a row (move a model to a new prefix)

There is no rename: the prefix is the row's key, its container name, its cache folders and its host name. Add the new
row, move people to it, then retire the old one. Done in this order, nobody is without a model.

If you only want different weights under the same name, don't rename: run `model <prefix> <new file>`
([Operate the segmentation server](operate-the-segmentation-server.md), **Swap or retire a model**).

1. Make sure the new name has a DNS record and is on the certificate. Adding a name that no wildcard covers issues a new certificate, with the same sign-out as in
   [Before you start](#retire-model-before), step 2: the next step then stops and asks for `-Force`, as in step 2 of
   [Retire a row](#retire-model-steps).
2. Add the new row with the same weights:

   ```bash
   stack.ps1 viking-segmentation model v7b v7/v7.3.pt
   ```

   The new container has empty cache folders, so it compiles its image encoder again (minutes); it serves outlines
   meanwhile. Outlines already in `segmentation-results` are keyed by the model version, not the prefix, so the
   new row reuses them.
3. Load the map (step 4 of [Retire a row](#retire-model-steps)) and check that the new name answers.
4. In Identity, **Edit** the existing Segmentation Service and change only its **Endpoint** to
   `https://v7b.segmentation.<domain>/`. Its assigned contexts and grants stay, so nobody loses access.
5. If the old row had `identitySegmentationService` and you also renamed the Identity service, put the new name in
   the new row of `models.json` and run `stack.ps1 viking-segmentation model v7b`. With the old name the server logs
   `Identity refresh of local contexts for <name> failed (HTTP Error 404: Not Found); keeping <n> known`, and after
   its next restart it reads no volumes itself.
6. Tell annotators to pick the service again, then retire the old row ([Retire a row](#retire-model-steps)), skipping
   its step 5: the Identity service now belongs to the new row.

(retire-model-check)=

## Check

1. `stack.ps1 viking-segmentation ps` shows no `segmentation-v7` container.
2. The proxy no longer has the name:

   ```bash
   stack.ps1 viking-proxy exec -- grep -c 'v7.segmentation' /etc/nginx/models.d/segmentation.map
   ```

   It prints `0`.
3. Every other model still answers: in Viking, pick each remaining service and segment a cell you know.
4. `stack.ps1 certs status` on the web host: if the certificate changed, push it to the other hosts.

(retire-model-troubleshooting)=

## Troubleshooting

| What you see | Cause | Fix |
|---|---|---|
| `'v7' is not in /srv/docker/Run/viking-segmentation/models.json.` | The row was already removed, or the prefix is misspelled (prefixes are lower case). | `cat models.json`. |
| The gallery or another tool stops getting outlines after the retirement | It names the retired row's host port, which nothing listens on now. | Point it at another model's name or port ([Before you start](#retire-model-before), step 3). |
| `model -Remove` stops with `Changing the certificate names (<name>) restarts viking-certs, ... Run again with -Force to go ahead, ...` | The name is on the certificate by itself (no wildcard in `TLS_HOSTNAMES`) and `TLS_MODE` is not `manual`. Nothing was written. | In a window: step 2 with `-Force`. Or list `*.segmentation.<domain>` in `TLS_HOSTNAMES` first. |
| `model -Remove` stops with `Row '<prefix>' is published, but neither SEGMENTATION_UPSTREAM_HOST nor VIKING_COMPUTE_HOST ...` | The script checks every remaining row, not only the one you remove. | Fix that row first ([How models.json becomes ...](../explanation/how-models-json-becomes-compose-generated-yaml-and-the-segmentation-servers.md#models-json-checks)). |
| The removed model's container is still running | `model -Remove` failed before `up` (read its output). | `stack.ps1 viking-segmentation up`: `--remove-orphans` removes it. |
