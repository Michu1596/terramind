import os
import subprocess
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1]
LAUNCH = PKG / "launch.sh"
ENTRY = PKG / "slurm_entry.sh"


def run_launch(tmp_path, *args, tuned="", check=True):
    tuned_file = tmp_path / "tuned.env"
    tuned_file.write_text(tuned)
    env = {k: v for k, v in os.environ.items() if not k.startswith("TM_")}
    env["TM_TUNED_ENV"] = str(tuned_file)
    result = subprocess.run(
        ["bash", str(LAUNCH), *args], env=env, capture_output=True, text=True
    )
    if check:
        assert result.returncode == 0, result.stderr
    return result


def test_defaults(tmp_path):
    out = run_launch(tmp_path, "run", "--dry-run").stdout
    for expected in (
        "--array=0-8%4",
        "--partition=common",
        "--qos=mn448378_bml",
        "--time=01:00:00",
        "--cpus-per-task=4",
        "--mem-bind=local",
        "--gres=gpu:1",
        "--job-name=tm-latents-base",
        "--output=/home/mn448378/logs/%x-%A_%a.out",
        "--dependency=afterok",
        "--job-name=tm-merge-base",
    ):
        assert expected in out, expected
    assert "--exclude" not in out


def test_settings_travel_as_env(tmp_path):
    out = run_launch(tmp_path, "run", "--dry-run", "--first", "3", "--shards", "5", "--model", "tiny").stdout
    assert "TM_MODEL_SIZE=tiny TM_FIRST_SHARD=3 TM_NUM_SHARDS=5 TM_SHARDS_PER_TASK=1" in out
    assert "--job-name=tm-latents-tiny" in out


def test_shards_per_task(tmp_path):
    assert "--array=0-2%4" in run_launch(tmp_path, "run", "--dry-run", "--shards-per-task", "3").stdout
    out = run_launch(tmp_path, "run", "--dry-run", "--shards", "10", "--shards-per-task", "3").stdout
    assert "--array=0-3%4" in out


def test_concurrency_is_capped_at_four_gpus(tmp_path):
    assert "--array=0-8%4" in run_launch(tmp_path, "run", "--dry-run", "--concurrency", "9").stdout
    assert "--array=0-8%2" in run_launch(tmp_path, "run", "--dry-run", "--concurrency", "2").stdout


def test_no_merge(tmp_path):
    out = run_launch(tmp_path, "run", "--dry-run", "--no-merge").stdout
    assert "tm-merge" not in out and "--dependency" not in out


def test_gpu_type(tmp_path):
    assert "--gres=gpu:titan_v:1" in run_launch(tmp_path, "run", "--dry-run", "--gpu", "titan_v").stdout


def test_tuned_env_is_used_and_flags_override(tmp_path):
    tuned = "TM_SLURM_TIME=00:40:00\nTM_SHARDS_PER_TASK=3\nTM_EXCLUDE_NODES=asusgpu3,asusgpu6\nTM_SCRATCH_DIR=/x\n"
    out = run_launch(tmp_path, "run", "--dry-run", tuned=tuned).stdout
    assert "--time=00:40:00" in out and "--array=0-2%4" in out and "--exclude=asusgpu3,asusgpu6" in out
    assert "TM_SHARDS_PER_TASK=3" in out
    out = run_launch(tmp_path, "run", "--dry-run", "--time", "00:20:00", "--shards-per-task", "1", tuned=tuned).stdout
    assert "--time=00:20:00" in out and "--array=0-8%4" in out


def test_rejects_bad_arguments(tmp_path):
    for args, message in (
        (("run", "--dry-run", "--bogus"), "unknown option --bogus"),
        (("run", "--dry-run", "--shards", "0"), "--shards must be a positive integer"),
        (("nonsense",), "unknown mode nonsense"),
    ):
        result = run_launch(tmp_path, *args, check=False)
        assert result.returncode == 2 and message in result.stderr


def test_other_modes_dry_run(tmp_path):
    assert "slurm_entry.sh probe" in run_launch(tmp_path, "probe", "--dry-run").stdout
    assert "slurm_entry.sh bench" in run_launch(tmp_path, "bench", "--dry-run", "--model", "base").stdout
    out = run_launch(tmp_path, "test", "--dry-run", "--gpu", "titan_v").stdout
    assert "slurm_entry.sh test" in out and "--gres=gpu:titan_v:1" in out


@pytest.mark.parametrize(
    "first,total,per_task,task,expected",
    [(1, 9, 1, 0, "1"), (1, 9, 1, 8, "9"), (1, 9, 3, 2, "7,8,9"), (1, 10, 3, 3, "10"), (5, 4, 3, 1, "8")],
)
def test_task_shards(first, total, per_task, task, expected):
    env = {k: v for k, v in os.environ.items() if not k.startswith("TM_")}
    env.update(
        TM_FIRST_SHARD=str(first), TM_NUM_SHARDS=str(total),
        TM_SHARDS_PER_TASK=str(per_task), SLURM_ARRAY_TASK_ID=str(task),
    )
    out = subprocess.run(["bash", str(ENTRY), "task-shards"], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == expected


def test_task_shards_rejects_task_beyond_range():
    env = {k: v for k, v in os.environ.items() if not k.startswith("TM_")}
    env.update(TM_FIRST_SHARD="1", TM_NUM_SHARDS="9", TM_SHARDS_PER_TASK="1", SLURM_ARRAY_TASK_ID="9")
    out = subprocess.run(["bash", str(ENTRY), "task-shards"], env=env, capture_output=True, text=True)
    assert out.returncode == 2 and "outside" in out.stderr


def test_bench_no_write_is_forwarded(tmp_path):
    assert "slurm_entry.sh bench --no-write" in run_launch(tmp_path, "bench", "--dry-run", "--no-write").stdout
    assert "--no-write" not in run_launch(tmp_path, "bench", "--dry-run").stdout


def test_tuned_concurrency_default_and_flag_override(tmp_path):
    assert "--array=0-8%1" in run_launch(tmp_path, "run", "--dry-run", tuned="TM_CONCURRENCY=1\n").stdout
    out = run_launch(tmp_path, "run", "--dry-run", "--concurrency", "3", tuned="TM_CONCURRENCY=1\n").stdout
    assert "--array=0-8%3" in out


def run_launch_with_stubs(tmp_path, merges):
    """Real (non-dry) submission against fake squeue/sbatch/scancel that record their calls."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "calls.log"
    (bin_dir / "squeue").write_text(
        '#!/usr/bin/env bash\necho "squeue $*" >> "%s"\n'
        'case "$*" in *PENDING*) printf "%%s" "$STUB_MERGES" ;; esac\n' % log
    )
    (bin_dir / "sbatch").write_text('#!/usr/bin/env bash\necho "sbatch $*" >> "%s"\necho 4242\n' % log)
    (bin_dir / "scancel").write_text('#!/usr/bin/env bash\necho "scancel $*" >> "%s"\n' % log)
    for stub in bin_dir.iterdir():
        stub.chmod(0o755)
    tuned = tmp_path / "tuned.env"
    tuned.write_text("")
    env = {k: v for k, v in os.environ.items() if not k.startswith("TM_")}
    env.update(PATH=f"{bin_dir}:{env['PATH']}", TM_TUNED_ENV=str(tuned), USER="tester", STUB_MERGES=merges)
    result = subprocess.run(["bash", str(LAUNCH), "run"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return log.read_text().splitlines()


def test_only_merges_that_can_never_start_are_cancelled(tmp_path):
    calls = run_launch_with_stubs(tmp_path, "111 DependencyNeverSatisfied\n222 Priority\n333 Dependency\n")
    assert [c for c in calls if c.startswith("scancel")] == ["scancel 111"]
    assert any(c.startswith("sbatch") for c in calls)


def test_nothing_is_cancelled_when_no_merge_is_stuck(tmp_path):
    calls = run_launch_with_stubs(tmp_path, "222 Priority\n")
    assert not [c for c in calls if c.startswith("scancel")]
