#!/usr/bin/env bash
# In-job entry point: slurm_entry.sh <mode> [args...]. Always called through sbatch.
set -euo pipefail

PY=${TM_PYTHON:-/home/mn448378/venvs/terramind/bin/python}
REPO=/home/mn448378/repo/terramind
export HF_HOME=${HF_HOME:-/home/mn448378/data/terramind/hf}
# The xet chunk cache would grow inside HF_HOME (quota) without being seen by the disk guard.
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
cd "$REPO"

probe_dir() {
  local d=$1
  if [ ! -d "$d" ]; then echo "SKIP $d (missing)"; return; fi
  local sub="$d/tm_probe_$$"
  if ! mkdir -p "$sub" 2>/dev/null; then echo "SKIP $d (not writable)"; return; fi
  df -h "$d" | tail -1
  "$PY" - "$sub" <<'PYEOF'
import os, sys, time
from huggingface_hub import hf_hub_download
from data_extraction.settings import TERRAMESH_REVISION

dest = sys.argv[1]
t0 = time.time()
path = hf_hub_download(
    "ibm-esa-geospatial/TerraMesh", "train/DEM/majortom_shard_000001.tar",
    repo_type="dataset", revision=TERRAMESH_REVISION, local_dir=dest,
)
dt = time.time() - t0
mb = os.path.getsize(path) / 1e6
print(f"DOWNLOAD {dest}: {mb:.0f} MB in {dt:.1f} s = {mb / dt:.1f} MB/s")
PYEOF
  rm -rf "$sub"
}

mode_probe() {
  echo "HOST $(hostname)"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  echo "NPROC $(nproc)"
  free -g | sed -n 2p
  for d in /tmp /storage_* /home/mn448378/data/terramind/scratch; do
    [ "$d" = /home/mn448378/data/terramind/scratch ] && mkdir -p "$d"
    probe_dir "$d"
  done
  echo "HF_HOME size: $(du -sh "$HF_HOME" 2>/dev/null | cut -f1)"
  echo "EGRESS $(curl -sI --max-time 5 https://www.googleapis.com | head -1 || true)"
}

# This array task's shard ids: first + t*K .. min(first + (t+1)*K, first + N) - 1.
task_shards() {
  local first=${TM_FIRST_SHARD:?} total=${TM_NUM_SHARDS:?} per_task=${TM_SHARDS_PER_TASK:-1}
  local t=${SLURM_ARRAY_TASK_ID:?}
  local lo=$((first + t * per_task)) end=$((first + total))
  if [ "$lo" -ge "$end" ]; then
    echo "array task $t is outside the run: shards $first..$((end - 1)), $per_task per task" >&2
    exit 2
  fi
  local hi=$((lo + per_task))
  [ "$hi" -le "$end" ] || hi=$end
  seq -s, "$lo" "$((hi - 1))"
}

mode=${1:?usage: slurm_entry.sh <probe|task-shards|extract|merge|bench|test>}
shift
case "$mode" in
  probe) mode_probe ;;
  task-shards) task_shards ;;
  extract)
    shards=$(task_shards)
    rc=0
    "$PY" -u -m data_extraction.extract_shard --shards "$shards" || rc=$?
    # 75 = disk or quota full: every later task would load the model, encode a shard and fail at the write
    if [ "$rc" -eq 75 ] && [ -n "${SLURM_ARRAY_JOB_ID:-}" ]; then
      scancel --state=PENDING "$SLURM_ARRAY_JOB_ID" || true
    fi
    exit "$rc"
    ;;
  merge) "$PY" -u -m data_extraction.merge --purge-scratch ;;
  bench) "$PY" -u -m data_extraction.benchmark --samples 1000 --batch-sizes 32,64,128 --workers 2,4 "$@" ;;
  test) "$PY" -m pytest -m cluster data_extraction/tests -v -p no:cacheprovider ;;
  *) echo "unknown mode: $mode" >&2; exit 2 ;;
esac
