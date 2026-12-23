#!/usr/bin/env bash
# Submit latent extraction (TerraMind or Prithvi) to Slurm, then follow the job logs until the jobs end.
#   launch.sh run   [--split train|val] [--shards N] [--first S=1] [--model NAME=base] [--time HH:MM:SS]
#                   [--concurrency C=4] [--shards-per-task K] [--gpu TYPE] [--mem SIZE] [--variants V[,V]] [--no-merge]
#                   [--dry-run] [--force] [--no-follow] [--no-disk-check]
#                   --shards defaults to 9 for train and to all 81 majortom shards for val
#   launch.sh probe | bench [--model NAME] [--gpu TYPE] [--no-write] | test      (all accept --dry-run, --no-follow)
# Values in tuned.env are defaults; flags win. Re-running after a failure resubmits everything:
# finished shards exit immediately.
# model: tiny, small, base, large (TerraMind), prithvi_eo_{v2_tiny_tl,v1_100,v2_300,v2_600} (Prithvi-EO tiny-TL / 1.0-100M / 2.0-300M / 2.0-600M) or thor_v1_{tiny,small,base,large} (THOR-1.0)
# variants: layer_norm_all, layer_norm_last (default: both; a variant doubles the disk a run needs)
# Following: the job logs are printed live; Ctrl-C only detaches (the jobs keep running) and the exit status
# is 1 when a job failed, was cancelled or timed out. --no-follow submits and returns (use it in scripts).
# Before submitting a run, `python -m data_extraction.disk` checks that the /home quota has room for the
# run's peak (shard files + merged files + weights); --no-disk-check skips it.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=/home/mn448378/repo/terramind
LOGS=${TM_LOGS:-/home/mn448378/logs}
PY=${TM_PYTHON:-/home/mn448378/venvs/terramind/bin/python}
FOLLOW_INTERVAL=${TM_FOLLOW_INTERVAL:-3}
KNOWN_VARIANTS="layer_norm_all layer_norm_last"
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

SPLIT=train SHARDS="" FIRST=1 MODEL=base CONCURRENCY=${TM_CONCURRENCY:-$MAX_GPUS} GPU="" MERGE=1 DRY=0 FORCE=0 BENCH_ARGS=""
VARIANTS="" FOLLOW=1 DISK_CHECK=1 MEM=""
TIME=${TM_SLURM_TIME:-} PER_TASK=${TM_SHARDS_PER_TASK:-1}
while [ $# -gt 0 ]; do
  case "$1" in
    --split) SPLIT=${2:?--split needs a value}; shift 2 ;;
    --shards) SHARDS=${2:?--shards needs a value}; shift 2 ;;
    --first) FIRST=${2:?--first needs a value}; shift 2 ;;
    --model) MODEL=${2:?--model needs a value}; shift 2 ;;
    --time) TIME=${2:?--time needs a value}; shift 2 ;;
    --concurrency) CONCURRENCY=${2:?--concurrency needs a value}; shift 2 ;;
    --shards-per-task) PER_TASK=${2:?--shards-per-task needs a value}; shift 2 ;;
    --gpu) GPU=${2:?--gpu needs a value}; shift 2 ;;
    --mem) MEM=${2:?--mem needs a value}; shift 2 ;;
    --no-merge) MERGE=0; shift ;;
    --dry-run) DRY=1; shift ;;
    --force) FORCE=1; shift ;;
    --no-write) BENCH_ARGS="--no-write"; shift ;;
    --variants) VARIANTS=${2:?--variants needs a value}; shift 2 ;;
    --no-follow) FOLLOW=0; shift ;;
    --no-disk-check) DISK_CHECK=0; shift ;;
    *) die "unknown option $1" ;;
  esac
done

VAL_SHARDS=81  # majortom shards of the val split in the pinned dataset revision
case "$SPLIT" in
  train) [ -n "$SHARDS" ] || SHARDS=9; LATENTS_NAME=tm-latents-$MODEL; MERGE_NAME=tm-merge-$MODEL ;;
  val) [ -n "$SHARDS" ] || SHARDS=$VAL_SHARDS; LATENTS_NAME=tm-latents-val-$MODEL; MERGE_NAME=tm-merge-val-$MODEL ;;
  *) die "--split must be train or val, got '$SPLIT'" ;;
esac

positive() { [[ $2 =~ ^[0-9]+$ ]] && [ "$2" -ge 1 ] || die "$1 must be a positive integer, got '$2'"; }
positive --shards "$SHARDS"
positive --first "$FIRST"
positive --concurrency "$CONCURRENCY"
positive --shards-per-task "$PER_TASK"
[ "$CONCURRENCY" -le "$MAX_GPUS" ] || CONCURRENCY=$MAX_GPUS
if [ "$SPLIT" = val ] && [ $((FIRST + SHARDS - 1)) -gt "$VAL_SHARDS" ]; then
  die "the val split has shards 1..$VAL_SHARDS, got --first $FIRST --shards $SHARDS"
fi

# Slurm exports this shell's environment to the jobs, so settings travel as TM_* variables.
export TM_MODEL_SIZE=$MODEL TM_FIRST_SHARD=$FIRST TM_NUM_SHARDS=$SHARDS TM_SHARDS_PER_TASK=$PER_TASK TM_SPLIT=$SPLIT
if [ -n "$VARIANTS" ]; then  # exported only when asked for: tuned.env is shared with TerraMind runs
  IFS=, read -ra requested <<< "$VARIANTS"
  for v in "${requested[@]}"; do
    case " $KNOWN_VARIANTS " in *" $v "*) ;; *) die "--variants: unknown variant '$v', known: ${KNOWN_VARIANTS// /, }" ;; esac
  done
  export TM_VARIANTS=$VARIANTS
fi

COMMON=(--partition=common --qos=mn448378_bml --mem-bind=local "--chdir=$REPO")
# The default (8000M for 4 CPUs) is too small to build a 600M-parameter model (the load alone peaks above it).
[ -z "$MEM" ] || COMMON+=("--mem=$MEM")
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
announce() { [ "$DRY" = 0 ] || echo "# env TM_MODEL_SIZE=$TM_MODEL_SIZE TM_FIRST_SHARD=$TM_FIRST_SHARD TM_NUM_SHARDS=$TM_NUM_SHARDS TM_SHARDS_PER_TASK=$TM_SHARDS_PER_TASK TM_SPLIT=$TM_SPLIT${TM_VARIANTS:+ TM_VARIANTS=$TM_VARIANTS}"; }

FOLLOW_IDS=() FOLLOW_FILES=() FOLLOW_GLOBS=()

single_job() {  # name, time, wrap-command
  local id
  id=$(submit "${COMMON[@]}" "${GPU_ARGS[@]}" "--time=${TIME:-$2}" "--job-name=$1-$MODEL" \
    "--output=$LOGS/%x-%j.out" --wrap "$3")
  echo "$VERB $1 job $id (log $LOGS/$1-$MODEL-$id.out)"
  FOLLOW_IDS+=("$id") FOLLOW_FILES+=("$LOGS/$1-$MODEL-$id.out") FOLLOW_GLOBS+=("$LOGS/$1-$MODEL-$id.out")
}

# The quota is readable only on the login node, so this is the one place a full /home is caught before a
# run starts; in the jobs a full disk surfaces as a clean, resumable DiskFull.
disk_preflight() {
  if [ ! -x "$PY" ] || [ ! -d "$REPO" ]; then
    echo "launch.sh: no $PY or $REPO here, disk check skipped" >&2
    return 0
  fi
  (cd "$REPO" && "$PY" -m data_extraction.disk) || {
    echo "launch.sh: disk check failed, nothing submitted (--no-disk-check overrides it)" >&2
    exit 1
  }
}

# One job's "id state reason" line from the controller. An id it no longer knows (finished and purged) is not an
# error; any other squeue failure is, and makes the caller retry. Each id is asked separately because one
# purged id in a list must not hide the live ones.
poll_jobs() {  # errfile
  local id out
  for id in "${FOLLOW_IDS[@]}"; do
    if out=$(squeue -h -j "$id" -o "%i %T %r" 2>"$1"); then
      printf '%s\n' "$out"
    elif ! grep -qi "invalid job id" "$1"; then
      return 1
    fi
  done
}

# Print the logs of the submitted jobs live until none of them can run any more; Ctrl-C only detaches.
# Returns 1 when a job failed, was cancelled, timed out, a merge can never start, or squeue could not be read.
follow_logs() {
  local ids tail_pid state live summary never="" misses=0 last="" errfile final bad=0
  ids=$(IFS=,; echo "${FOLLOW_IDS[*]}")
  errfile=$(mktemp)
  tail -n +1 -F --pid=$$ "${FOLLOW_FILES[@]}" 2>/dev/null &
  tail_pid=$!
  detach() {
    kill "$tail_pid" 2>/dev/null || true
    rm -f "$errfile"
    echo
    echo "# detached: job(s) $ids are still running. Re-attach: tail -F ${FOLLOW_GLOBS[*]}   status: squeue -u $USER"
    exit 130
  }
  trap detach INT TERM
  echo "# following the logs of job(s) $ids; Ctrl-C detaches and leaves them running"
  while :; do
    if state=$(poll_jobs "$errfile"); then
      misses=0
    else
      misses=$((misses + 1))
      if [ "$misses" -ge 20 ]; then
        echo "# squeue keeps failing ($(tr '\n' ' ' < "$errfile")); giving up following, the jobs may still be running" >&2
        bad=1
        break
      fi
      sleep "$FOLLOW_INTERVAL"
      continue
    fi
    state=$(printf '%s\n' "$state" | tr -d '()')  # %r is bare, older pending reasons come with parentheses
    live=$(printf '%s\n' "$state" |
      awk '$2 ~ /^(PENDING|RUNNING|CONFIGURING|COMPLETING|REQUEUED|RESIZING|SUSPENDED)$/ && $3 != "DependencyNeverSatisfied"')
    never=$(printf '%s\n' "$state" | awk '$3 == "DependencyNeverSatisfied" { print $1 }')
    summary=$(printf '%s\n' "$live" | awk 'NF { n[$2]++ } END { for (s in n) printf "%s=%d ", s, n[s] }')
    [ "$summary" = "$last" ] || { echo "# ${summary:-no job running}"; last=$summary; }
    [ -n "$live" ] || break
    sleep "$FOLLOW_INTERVAL"
  done
  sleep 3  # tail polls once a second (NFS has no inotify): let it print the last lines, often a traceback
  kill "$tail_pid" 2>/dev/null || true
  trap - INT TERM
  rm -f "$errfile"
  echo "# final states:"
  final=$(sacct -X -n -j "$ids" -o JobID%22,JobName%36,State%16,Elapsed,ExitCode 2>/dev/null || true)
  printf '%s\n' "$final"
  if printf '%s\n' "$final" | awk '$3 ~ /^(FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|BOOT_FAIL|DEADLINE)/ { found = 1 } END { exit !found }'; then
    bad=1
  fi
  if [ -n "$never" ]; then
    echo "# a job waiting on the failed array can never start; run the same command again to resume (it cancels it)"
    bad=1
  fi
  return "$bad"
}

case "$mode" in
  probe) single_job tm-probe 00:15:00 "$ENTRY probe" 2>&1 ;;
  bench) single_job tm-bench 00:45:00 "$ENTRY bench $BENCH_ARGS" 2>&1 ;;
  test) single_job tm-test 00:30:00 "$ENTRY test" 2>&1 ;;
  run)
    if [ "$DRY" = 0 ] && [ "$FORCE" = 0 ] && squeue -h -u "$USER" -n "$LATENTS_NAME" | grep -q .; then
      die "jobs named $LATENTS_NAME are already queued or running (use --force to submit anyway)"
    fi
    [ "$DRY" = 1 ] || [ "$DISK_CHECK" = 0 ] || disk_preflight
    TASKS=$(((SHARDS + PER_TASK - 1) / PER_TASK))
    {
      announce
      if [ "$DRY" = 0 ]; then
        # only a merge whose dependency failed can never start; a merge that is merely waiting belongs to a live run
        stale=$(squeue -h -u "$USER" -n "$MERGE_NAME" -t PENDING -o "%i %r" | tr -d '()' |
          awk '$2 == "DependencyNeverSatisfied" { print $1 }')
        # shellcheck disable=SC2086
        [ -z "$stale" ] || scancel $stale
      fi
      ARRAY_ID=$(submit "${COMMON[@]}" "${GPU_ARGS[@]}" "--time=${TIME:-01:00:00}" \
        "--array=0-$((TASKS - 1))%$CONCURRENCY" "--job-name=$LATENTS_NAME" \
        "--output=$LOGS/%x-%A_%a.out" --wrap "$ENTRY extract")
      echo "$VERB array job $ARRAY_ID ($TASKS tasks, $CONCURRENCY at a time; logs $LOGS/$LATENTS_NAME-${ARRAY_ID}_<task>.out)"
      FOLLOW_IDS+=("$ARRAY_ID")
      for ((t = 0; t < TASKS; t++)); do FOLLOW_FILES+=("$LOGS/$LATENTS_NAME-${ARRAY_ID}_$t.out"); done
      FOLLOW_GLOBS+=("\"$LOGS/$LATENTS_NAME-${ARRAY_ID}_\"*.out")
      if [ "$MERGE" = 1 ]; then
        MERGE_ID=$(submit "${COMMON[@]}" --cpus-per-task=2 --time=00:30:00 \
          "--dependency=afterok:$ARRAY_ID" "--job-name=$MERGE_NAME" \
          "--output=$LOGS/%x-%j.out" --wrap "$ENTRY merge")
        echo "$VERB merge job $MERGE_ID after $ARRAY_ID (log $LOGS/$MERGE_NAME-$MERGE_ID.out)"
        FOLLOW_IDS+=("$MERGE_ID") FOLLOW_FILES+=("$LOGS/$MERGE_NAME-$MERGE_ID.out") FOLLOW_GLOBS+=("$LOGS/$MERGE_NAME-$MERGE_ID.out")
      fi
    } 2>&1
    ;;
esac

if [ "$DRY" = 0 ] && [ "$FOLLOW" = 1 ] && [ "${#FOLLOW_IDS[@]}" -gt 0 ]; then
  follow_logs || exit 1
fi
