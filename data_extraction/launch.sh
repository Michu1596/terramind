#!/usr/bin/env bash
# Submit TerraMind latent extraction to Slurm.
#   launch.sh run   [--shards N=9] [--first S=1] [--model SIZE=base] [--time HH:MM:SS] [--concurrency C=4]
#                   [--shards-per-task K] [--gpu TYPE] [--no-merge] [--dry-run] [--force]
#   launch.sh probe | bench [--model SIZE] [--gpu TYPE] [--no-write] | test      (all accept --dry-run)
# Values in tuned.env are defaults; flags win. Re-running after a failure resubmits everything:
# finished shards exit immediately.
# model size: tiny, small, base, large
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=/home/mn448378/repo/terramind
LOGS=/home/mn448378/logs
TUNED_ENV=${TM_TUNED_ENV:-$SCRIPT_DIR/tuned.env}
ENTRY="bash data_extraction/slurm_entry.sh"
MAX_GPUS=4

die() { echo "launch.sh: $*" >&2; exit 2; }

[ $# -ge 1 ] || die "usage: launch.sh run|probe|bench|test [options]"
mode=$1
shift
case "$mode" in run | probe | bench | test) ;; *) die "unknown mode $mode" ;; esac

if [ -f "$TUNED_ENV" ]; then
  set -a
  # shellcheck disable=SC1090
  . "$TUNED_ENV"
  set +a
fi

SHARDS=9 FIRST=1 MODEL=base CONCURRENCY=${TM_CONCURRENCY:-$MAX_GPUS} GPU="" MERGE=1 DRY=0 FORCE=0 BENCH_ARGS=""
TIME=${TM_SLURM_TIME:-} PER_TASK=${TM_SHARDS_PER_TASK:-1}
while [ $# -gt 0 ]; do
  case "$1" in
    --shards) SHARDS=${2:?--shards needs a value}; shift 2 ;;
    --first) FIRST=${2:?--first needs a value}; shift 2 ;;
    --model) MODEL=${2:?--model needs a value}; shift 2 ;;
    --time) TIME=${2:?--time needs a value}; shift 2 ;;
    --concurrency) CONCURRENCY=${2:?--concurrency needs a value}; shift 2 ;;
    --shards-per-task) PER_TASK=${2:?--shards-per-task needs a value}; shift 2 ;;
    --gpu) GPU=${2:?--gpu needs a value}; shift 2 ;;
    --no-merge) MERGE=0; shift ;;
    --dry-run) DRY=1; shift ;;
    --force) FORCE=1; shift ;;
    --no-write) BENCH_ARGS="--no-write"; shift ;;
    *) die "unknown option $1" ;;
  esac
done

positive() { [[ $2 =~ ^[0-9]+$ ]] && [ "$2" -ge 1 ] || die "$1 must be a positive integer, got '$2'"; }
positive --shards "$SHARDS"
positive --first "$FIRST"
positive --concurrency "$CONCURRENCY"
positive --shards-per-task "$PER_TASK"
[ "$CONCURRENCY" -le "$MAX_GPUS" ] || CONCURRENCY=$MAX_GPUS

# Slurm exports this shell's environment to the jobs, so settings travel as TM_* variables.
export TM_MODEL_SIZE=$MODEL TM_FIRST_SHARD=$FIRST TM_NUM_SHARDS=$SHARDS TM_SHARDS_PER_TASK=$PER_TASK

COMMON=(--partition=common --qos=mn448378_bml --mem-bind=local "--chdir=$REPO")
GPU_ARGS=(--cpus-per-task=4 "--gres=gpu:${GPU:+$GPU:}1")
[ -z "${TM_EXCLUDE_NODES:-}" ] || GPU_ARGS+=("--exclude=$TM_EXCLUDE_NODES")

# Prints the job id (a placeholder in dry-run).
submit() {
  if [ "$DRY" = 1 ]; then
    printf 'sbatch' >&2
    printf ' %s' "$@" >&2
    printf '\n' >&2
    echo "<JOBID>"
  else
    sbatch --parsable "$@"
  fi
}

VERB=submitted
[ "$DRY" = 0 ] || VERB="would submit"

# Show the sbatch lines on stdout also when the job id is captured by the caller.
announce() { [ "$DRY" = 0 ] || echo "# env TM_MODEL_SIZE=$TM_MODEL_SIZE TM_FIRST_SHARD=$TM_FIRST_SHARD TM_NUM_SHARDS=$TM_NUM_SHARDS TM_SHARDS_PER_TASK=$TM_SHARDS_PER_TASK"; }

single_job() {  # name, time, wrap-command
  local id
  id=$(submit "${COMMON[@]}" "${GPU_ARGS[@]}" "--time=${TIME:-$2}" "--job-name=$1-$MODEL" \
    "--output=$LOGS/%x-%j.out" --wrap "$3")
  echo "$VERB $1 job $id (log $LOGS/$1-$MODEL-$id.out)"
}

case "$mode" in
  probe) single_job tm-probe 00:15:00 "$ENTRY probe" 2>&1 ;;
  bench) single_job tm-bench 00:45:00 "$ENTRY bench $BENCH_ARGS" 2>&1 ;;
  test) single_job tm-test 00:30:00 "$ENTRY test" 2>&1 ;;
  run)
    if [ "$DRY" = 0 ] && [ "$FORCE" = 0 ] && squeue -h -u "$USER" -n "tm-latents-$MODEL" | grep -q .; then
      die "jobs named tm-latents-$MODEL are already queued or running (use --force to submit anyway)"
    fi
    TASKS=$(((SHARDS + PER_TASK - 1) / PER_TASK))
    {
      announce
      if [ "$DRY" = 0 ]; then
        # only a merge whose dependency failed can never start; a merge that is merely waiting belongs to a live run
        stale=$(squeue -h -u "$USER" -n "tm-merge-$MODEL" -t PENDING -o "%i %R" |
          awk '$2 == "DependencyNeverSatisfied" { print $1 }')
        # shellcheck disable=SC2086
        [ -z "$stale" ] || scancel $stale
      fi
      ARRAY_ID=$(submit "${COMMON[@]}" "${GPU_ARGS[@]}" "--time=${TIME:-01:00:00}" \
        "--array=0-$((TASKS - 1))%$CONCURRENCY" "--job-name=tm-latents-$MODEL" \
        "--output=$LOGS/%x-%A_%a.out" --wrap "$ENTRY extract")
      echo "$VERB array job $ARRAY_ID ($TASKS tasks, $CONCURRENCY at a time)"
      if [ "$MERGE" = 1 ]; then
        MERGE_ID=$(submit "${COMMON[@]}" --cpus-per-task=2 --time=00:30:00 \
          "--dependency=afterok:$ARRAY_ID" "--job-name=tm-merge-$MODEL" \
          "--output=$LOGS/%x-%j.out" --wrap "$ENTRY merge")
        echo "$VERB merge job $MERGE_ID after $ARRAY_ID"
      fi
    } 2>&1
    ;;
esac
