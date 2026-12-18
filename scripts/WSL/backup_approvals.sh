#!/usr/bin/env bash
# One-way mirror of the gallery's review state and gold files from the workstation to the NAS.
#
# What is copied (per modality mirror, per set, per volume): approved.json, ignore.json and ignored/ (the rejected
# masks), plus the gold/ folder of each mirror. The mirror is ONE copy, updated in place:
#   Y:\SAM2TrainingData\_approvals-mirror\<TEM|SEM>\<set>\<volume>\...   and   ...\<TEM|SEM>\gold\...
# It is a mirror: a file deleted or moved on the workstation is deleted from the NAS copy at the next run. Nothing is
# ever copied back, and nothing outside _approvals-mirror is touched on the NAS.
# Files are compared by checksum: the NAS share does not keep modification times, so times cannot tell a changed file.
# annotation_crops.sqlite (images, masks, location_scores) is not copied: the exporter and the card scorer rebuild it.
#
# Run on the WSL Ubuntu host as root (it mounts the share read-write for the run and unmounts it afterwards; the
# credentials file stays root-only and is never copied or printed):
#   wsl -d Ubuntu -u root -- bash /mnt/d/src/git/Sam2Trainer/scripts/WSL/backup_approvals.sh [-n]
# -n: dry run. Reads the NAS through the read-only /mnt/y mount, changes nothing, prints what rsync would do.
#
# Env:
#   SAM2_HOME=/home/jamesan            owner of ~/sam2-training and ~/sam2-training-sem
#   NAS_SHARE=//192.168.0.199/Data     the share (the same one /mnt/y mounts)
#   NAS_CRED=/root/.storage4.cred      credentials file for the mount
#   MIRROR_NAME=_approvals-mirror      folder under SAM2TrainingData
set -euo pipefail

SAM2_HOME="${SAM2_HOME:-/home/jamesan}"
NAS_SHARE="${NAS_SHARE:-//192.168.0.199/Data}"
NAS_CRED="${NAS_CRED:-/root/.storage4.cred}"
MIRROR_NAME="${MIRROR_NAME:-_approvals-mirror}"
RW=/mnt/y_rw
RO=/mnt/y
LOG="${SAM2_HOME}/backup-approvals/backup.log"

dry=0
if [[ "${1:-}" == "-n" ]]; then dry=1; fi
[[ "$(id -u)" == 0 ]] || { echo "Run as root (wsl -u root): the share is mounted for the run." >&2; exit 2; }
[[ -n "$MIRROR_NAME" && "$MIRROR_NAME" != */* && "$MIRROR_NAME" != .* ]] || { echo "Bad MIRROR_NAME" >&2; exit 2; }

mkdir -p "$(dirname "$LOG")"
exec 9>"$(dirname "$LOG")/.lock"
flock -n 9 || { echo "Another backup is running." >&2; exit 3; }

mounted_here=0
cleanup() {
  if [[ "$mounted_here" == 1 ]]; then umount "$RW" 2>/dev/null || true; fi
}
trap cleanup EXIT

if [[ "$dry" == 1 ]]; then
  base="$RO"
  rsync_dry=(-n)
else
  mkdir -p "$RW"
  if ! mountpoint -q "$RW"; then
    mount -t cifs "$NAS_SHARE" "$RW" -o "credentials=${NAS_CRED},uid=1000,gid=1000,vers=3.1.1,rw,cache=loose,actimeo=20,nostrictsync,nobrl,noperm,mfsymlinks,iocharset=utf8"
    mounted_here=1
  fi
  base="$RW"
  rsync_dry=()
fi
dest_root="${base}/SAM2TrainingData/${MIRROR_NAME}"
[[ -d "${base}/SAM2TrainingData" ]] || { echo "NAS folder SAM2TrainingData not found under ${base}" >&2; exit 1; }
[[ "$dry" == 1 ]] || mkdir -p "$dest_root"

changed=0 files=0 deleted=0 jobs_run=0
mirror() {  # mirror <src-dir> <dest-dir> [rsync filter args...]
  local src="$1" dest="$2"
  shift 2
  [[ "$dry" == 1 ]] || mkdir -p "$dest"
  local out
  out="$(rsync -rlH --checksum --delete --delete-excluded "${rsync_dry[@]}" --itemize-changes "$@" "${src}/" "${dest}/")"
  local c d
  c="$(printf '%s\n' "$out" | grep -c '^[<>c.][fdLDS]' || true)"
  d="$(printf '%s\n' "$out" | grep -c '^\*deleting' || true)"
  changed=$((changed + c))
  deleted=$((deleted + d))
  jobs_run=$((jobs_run + 1))
}

review_filter=(--include=/approved.json --include=/ignore.json --include='/ignored/***' --exclude='*')

echo "$(date -u +%FT%TZ) approvals backup start dry=${dry} dest=${dest_root}" | tee -a "$LOG"
for pair in "TEM:${SAM2_HOME}/sam2-training" "SEM:${SAM2_HOME}/sam2-training-sem"; do
  modality="${pair%%:*}"
  root="${pair#*:}"
  [[ -d "$root" ]] || continue
  for setdir in "$root"/v[0-9]*; do
    [[ -d "$setdir" && ! -L "$setdir" ]] || continue
    for voldir in "$setdir"/*/; do
      voldir="${voldir%/}"
      vol="$(basename "$voldir")"
      [[ "$vol" == _* ]] && continue
      # A volume with no review files has nothing to mirror (and must not empty an existing mirror folder).
      [[ -e "$voldir/approved.json" || -e "$voldir/ignore.json" || -d "$voldir/ignored" ]] || continue
      mirror "$voldir" "${dest_root}/${modality}/$(basename "$setdir")/${vol}" "${review_filter[@]}"
    done
  done
  if [[ -d "$root/gold" ]]; then
    # An empty gold folder would empty the mirror: refuse that.
    if [[ -n "$(find "$root/gold" -type f -print -quit)" ]]; then
      mirror "$root/gold" "${dest_root}/${modality}/gold"
    else
      echo "gold folder of ${modality} is empty: skipped" | tee -a "$LOG"
    fi
  fi
done
echo "$(date -u +%FT%TZ) approvals backup done dry=${dry} folders=${jobs_run} files_changed=${changed} files_deleted=${deleted}" | tee -a "$LOG"
