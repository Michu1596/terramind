import pytest

from data_extraction.benchmark import best_grid_point, recommend, write_tuned_env

GRID = {(32, 4): 100.0, (64, 4): 100.0, (128, 4): 90.0, (64, 2): 80.0}


def rec(s_per_sample, download_s, grid=GRID):
    return recommend(s_per_sample, download_s, grid)


def test_ten_minute_shard_needs_no_chunks_and_one_shard_per_task():
    r = rec(0.06, 30)  # 600 s compute + 30 s download
    assert "TM_CHUNK_SIZE" not in r
    assert r["TM_SHARDS_PER_TASK"] == "1" and r["TM_PREFETCH_AHEAD"] == "0"
    assert r["TM_SLURM_TIME"] == "00:15:00"


def test_forty_minute_shard_gets_four_minute_chunks():
    r = rec(0.24, 100)  # 2400 s compute
    assert r["TM_CHUNK_SIZE"] == "1000"  # 1000 x 0.24 s = 4 min
    assert r["TM_SHARDS_PER_TASK"] == "1"
    assert r["TM_SLURM_TIME"] == "01:00:00"


def test_chunk_size_never_below_500():
    assert rec(1.0, 100)["TM_CHUNK_SIZE"] == "500"


def test_slow_download_batches_shards_and_prefetches():
    r = rec(0.032, 160)  # 320 s compute + 160 s download = 8 min, download = 0.5 x compute
    assert r["TM_SHARDS_PER_TASK"] == "3" and r["TM_PREFETCH_AHEAD"] == "1"
    assert r["TM_SLURM_TIME"] == "00:35:00"
    assert "TM_CHUNK_SIZE" not in r


def test_slow_download_but_long_shards_stays_at_one():
    r = rec(0.2, 600)  # 2000 s compute, download 0.3 x compute, K = floor(3000 / 2600) = 1
    assert r["TM_SHARDS_PER_TASK"] == "1" and r["TM_PREFETCH_AHEAD"] == "0"


def test_best_point_prefers_smaller_batch_within_five_percent():
    assert best_grid_point({(32, 4): 100.0, (64, 4): 103.0, (128, 4): 90.0}) == (32, 4)
    assert best_grid_point({(32, 4): 90.0, (64, 4): 103.0}) == (64, 4)
    r = rec(0.06, 30, {(32, 4): 100.0, (64, 4): 103.0})
    assert (r["TM_BATCH_SIZE"], r["TM_NUM_WORKERS"]) == ("32", "4")


def test_write_tuned_env_replaces_managed_keys_and_keeps_the_rest(tmp_path):
    path = tmp_path / "tuned.env"
    path.write_text("# comment\nTM_SCRATCH_DIR=/x\nTM_CHUNK_SIZE=500\nTM_BATCH_SIZE=8\n")
    write_tuned_env(path, {"TM_BATCH_SIZE": "64", "TM_NUM_WORKERS": "4"})
    lines = path.read_text().splitlines()
    assert "# comment" in lines and "TM_SCRATCH_DIR=/x" in lines
    assert "TM_BATCH_SIZE=64" in lines and "TM_NUM_WORKERS=4" in lines
    assert not any(line.startswith("TM_CHUNK_SIZE") for line in lines)  # absent, not empty
    assert sum(line.startswith("TM_BATCH_SIZE") for line in lines) == 1


def test_benchmark_uses_its_own_scratch_directory(make_settings):
    from data_extraction.benchmark import benchmark_settings

    real = make_settings()
    bench = benchmark_settings(real)
    assert bench.shard_scratch_dir != real.shard_scratch_dir
    assert bench.run_dir != real.run_dir
