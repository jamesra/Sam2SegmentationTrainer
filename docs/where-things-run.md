# Where things run and who depends on them

*Environment map: workstation (Sam2Trainer services) and build2 (segmentation server).* The role-level rules are in
`CLAUDE.md` and `.cursor/rules`; this page binds those roles to this environment's containers, ports and hosts.

Written 2026-12-17; check against `docker ps` before relying on a detail. The full port table is in connectomes-docs (ports-and-remote-access), so this page does not repeat it.

## Purpose

Sam2Trainer trains models for use by the segmentation server. Good segmentation is faster for people tracing cells in Viking: the **segmentation server** answers Viking's
"segment this" requests, the **trainer** produces the models it serves, and the **annotation gallery** is where people
review the training masks. Nothing here may change what the tissue looks like to a scientist: a mask or a tile that is
wrong is worse than a slow one (accuracy first, see the scientific-goal rule).

Good models are trained using the same prompts or similar mechanisms of prompt generation that Viking and other clients will produce when operated by the users.

## The dev box (James's workstation)

All of these have `restart: unless-stopped`: Docker brings them back after a reboot or a Docker Desktop restart,
unless someone stopped them on purpose.

| Container | What it is | Needs | Used by |
|---|---|---|---|
| `viking-segmentation-latest-1`, `-v3-1`, `-sem-v1-1` | segmentation server, one per model (TLS 40449 / 40445 / 40447) | Identity, the model weights | Viking clients on this machine and `latest.`/`v3.`/`sem-v1.segmentation.<domain>`; Viking Client test runs |
| `sam2-trainer-cursor-dev-1` | the trainer shell, TensorBoard (8060) and the card scorer | the NAS mount `/storage4` (CIFS), the GPU, the WSL data disk (F:) | TensorBoard at `tensor.<domain>`; the galleries' re-score queue |
| `sam2-trainer-annotation-gallery-tem-1`, `-sem-1` | the two galleries (plain HTTP, this machine only) | Identity login, the websvc OData, `/data-local` | `gallery-router` |
| `gallery-router` | TLS front door for `gallery.`, `tem.gallery.`, `sem.gallery.<domain>` (8442) | the `gallery-letsencrypt` certificate | the proxy below |
| `reverseproxy-app-1` (Nginx Proxy Manager) | public 443 arrives on 444 (SNI passthrough by name) and plain HTTP on 80 for the few names that still use it | the router's port forward 443 to 444 | every public name |
| certbot renewers (gallery, identity, segmentation, section-correction) | renew certificates by DNS challenge (Cloudflare), so port 80 is not needed for renewal | Cloudflare API token | the TLS terminators |

Public path: internet or LAN client, router 443 to the proxy's 444, then by name to the gallery router (8442), the
segmentation models (40449 and so on), Identity or the section-correction service. The LAN's Pi-hole sends the same
names to the dev box, which is why the dev box's own 443 also leads to the same stream. Unknown names go to a
certificate-less listener that refuses them.

Working rules:
- Create the trainer with `-f D:\Docker\Run\sam2-dev\compose.net-mounts.override.yaml`: Docker restarts it with the
  config it was created with, so the override is what gives it `/storage4`;
- treat a commit to a file that is bind-mounted into a running container (`gallery.conf`, the entry scripts) as a
  deploy;
- give a new Docker network an explicit unused 10.x subnet.

## build2 (Pitt compute host)

Runs the same segmentation server, stack `viking-segmentation` from connectomes-deploy, as
`viking-segmentation-segmentation-server-1` (TLS 443, model v5). It shares the GPU with `nornir-build`, so GPU memory
is tight there. GHCR images of the server are private and still linked to the old Viking repository, so build2 builds
from source (`stack viking-segmentation build`) at the commit it is told to; it is not pulled. Deploys to build2
(recreate on new code) need James's go.

## Who depends on whom

- When a gallery name does not answer, check the proxy and Pi-hole path (DNS to the dev box, router 443 to 444) first, then the gallery.
- The galleries cannot sign anyone in without Identity; the galleries and the converter need the websvc OData and a
  segmentation server.
- Training needs the NAS (Storage6) for runs and TensorBoard events, and the WSL disk for the mirrored training sets.
- The whole of F: is the WSL disk; when it is full the container's data disk goes read-only.

## Which copy of the training sets and approvals is authoritative

Decided by James, 2026-12-17: the training set on the dev box (this machine) is authoritative, and so are the review
approvals. Set v4 is being built here. Hosting of the training data may move to other servers later. A versioning system
or a change log within a version, while a set is built until it is final, is a later topic; nothing is built for it now.
Training is an open topic.

How it works today (`scripts/WSL/sync_training_data.sh`):
- The training set (images, masks, `shapes.jsonl`) is produced by the nornir exporter onto the NAS
  (`SAM2TrainingData/TEM/<set>`) and mirrored one way, NAS to the dev box's local copy (`/data-local`, on the WSL disk).
- The galleries and the trainer read the local copy. `approved.json`, `ignore.json`, `ignored/` and the card scores live
  in each volume's folder there. The mirror keeps them, so a re-sync does not erase them; a new set version is seeded
  from the older one's files (`-seed-from`).
- Nothing copies approvals back into the training sets on the NAS. A one-way **mirror** (James approved it, q002231:
  one copy, updated in place, no dated copies) keeps the review state and gold files safe from a lost disk:
  `scripts/WSL/backup_approvals.sh` copies, per set and volume, `approved.json`, `ignore.json` and `ignored/` (plus the
  `gold/` folder of each mirror, TEM and SEM) to `Y:\SAM2TrainingData\_approvals-mirror\<TEM|SEM>\<set>\<volume>\`.
  Windows scheduled task `Sam2Trainer approvals mirror`, daily 03:00, runs it as root in WSL (the share is mounted
  read-write for the run only; the credentials file stays root-only). Files are compared by checksum because the share
  does not keep modification times. A mirror propagates deletions: a file removed on the dev box is removed from the
  copy at the next run. Restore by copying back by hand; nothing restores automatically. `-n` is a dry run.
