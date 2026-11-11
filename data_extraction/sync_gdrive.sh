#!/usr/bin/env bash
# Copy a finished run's merged latent files and manifest.json to Google Drive (not shards/ or chunks/).
#   sync_gdrive.sh [--dry-run] <run_dir> <remote:path>
# Prerequisite, once: `rclone authorize "drive"` on a machine with a browser, then `rclone config` here.
# Compute nodes reach Google (tuned.env: TM_COMPUTE_REACHES_GOOGLE=1), so the copy runs as a CPU Slurm job.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TUNED_ENV=${TM_TUNED_ENV:-$SCRIPT_DIR/tuned.env}
REPO=/home/mn448378/repo/terramind
die() { echo "sync_gdrive.sh: $*" >&2; exit 2; }

DRY=0
if [ "${1:-}" = "--dry-run" ]; then DRY=1; shift; fi
[ $# -eq 2 ] || die "usage: sync_gdrive.sh [--dry-run] <run_dir> <remote:path>"
run_dir=${1%/}
remote=$2
[ -f "$run_dir/manifest.json" ] || die "$run_dir/manifest.json is missing: the merge has not finished"
[[ $remote == *:* ]] || die "remote must look like name:path, got '$remote'"

if [ -f "$TUNED_ENV" ]; then
  set -a
  # shellcheck disable=SC1090
  . "$TUNED_ENV"
  set +a
fi

FILTER=(--include "/latents_*.pt" --include "/manifest.json")
COPY=(rclone copy --checksum "${FILTER[@]}" "$run_dir" "$remote")
CHECK=(rclone check "${FILTER[@]}" "$run_dir" "$remote")
quote() { printf '%q ' "$@"; }

if [ "${TM_COMPUTE_REACHES_GOOGLE:-0}" = 1 ]; then
  SBATCH=(sbatch --parsable --partition=common --qos=mn448378_bml --cpus-per-task=2 --mem-bind=local
    --time=00:30:00 --job-name=tm-gdrive "--chdir=$REPO" "--output=/home/mn448378/logs/%x-%j.out"
    --wrap "$(quote "${COPY[@]}")")
  if [ "$DRY" = 1 ]; then
    echo "$(quote "${SBATCH[@]}")"
  else
    echo "submitted copy job $("${SBATCH[@]}")"
  fi
else
  echo "compute nodes cannot reach Google; run this on the login node:"
  echo "$(quote "${COPY[@]}")"
  [ "$DRY" = 1 ] || "${COPY[@]}"
fi
echo "verify afterwards (expect 0 differences): $(quote "${CHECK[@]}")"
