"""Measure loader and GPU throughput on one GPU and write the tuned values to tuned.env."""

import argparse
import math
import os
import sys
import time
from pathlib import Path

MANAGED_KEYS = (
    "TM_BATCH_SIZE",
    "TM_NUM_WORKERS",
    "TM_CHUNK_SIZE",
    "TM_PREFETCH_AHEAD",
    "TM_SHARDS_PER_TASK",
    "TM_SLURM_TIME",
)
CHUNK_FREE_SECONDS = 15 * 60  # a shard that finishes within this needs no chunk checkpoints
CHUNK_TARGET_SECONDS = 4 * 60
TIE_TOLERANCE = 0.05
BATCH_TARGET_SECONDS = 3000  # shards per task are sized so one task stays around 50 minutes
MAX_WALL_SECONDS = 3600


def best_grid_point(grid: dict[tuple[int, int], float]) -> tuple[int, int]:
    """Highest samples/s; among points within 5% of it, the smallest batch (then fewest workers)."""
    best = max(grid.values())
    return min(point for point, rate in grid.items() if rate >= (1 - TIE_TOLERANCE) * best)


def _hms(seconds: int) -> str:
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def recommend(
    s_per_sample: float,
    download_s: float,
    grid: dict[tuple[int, int], float],
    shard_samples: int = 10_000,
) -> dict[str, str]:
    batch, workers = best_grid_point(grid)
    t_compute = shard_samples * s_per_sample
    total = t_compute + download_s

    out = {"TM_BATCH_SIZE": str(batch), "TM_NUM_WORKERS": str(workers)}
    if total > CHUNK_FREE_SECONDS:
        out["TM_CHUNK_SIZE"] = str(int(max(500, round(CHUNK_TARGET_SECONDS / s_per_sample, -2))))

    per_task = 1
    if download_s >= 0.25 * t_compute:
        per_task = max(1, min(3, int(BATCH_TARGET_SECONDS // total)))
    out["TM_SHARDS_PER_TASK"] = str(per_task)
    out["TM_PREFETCH_AHEAD"] = "1" if per_task >= 2 else "0"
    wall = min(MAX_WALL_SECONDS, math.ceil(1.4 * per_task * total / 300) * 300)
    out["TM_SLURM_TIME"] = _hms(wall)
    return out


def write_tuned_env(path: Path, values: dict[str, str]) -> None:
    """Replace the managed keys, keep every other line. A managed key without a value is removed."""
    path = Path(path)
    kept = []
    if path.exists():
        for line in path.read_text().splitlines():
            if line.split("=", 1)[0].strip() not in MANAGED_KEYS:
                kept.append(line)
    kept.extend(f"{k}={v}" for k, v in values.items())
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join(kept) + "\n")
    os.replace(tmp, path)


def benchmark_settings(settings):
    """Own run name, so the benchmark's shard 1 is not the production run's shard 1."""
    return settings.model_copy(update={"run_name": "benchmark"})


def _measure(settings, dataset, encoder, batch_sizes, workers_list, n):
    import torch
    from torch.utils.data import DataLoader, Subset, default_collate

    def sync():
        torch.cuda.synchronize()

    def loader(batch, workers):
        return DataLoader(Subset(dataset, range(n)), batch_size=batch, num_workers=workers)

    rows = []
    gpu_only = {}
    for batch in batch_sizes:  # warm-up and GPU-only speed (no loader involved)
        sample_batch = default_collate([dataset[i] for i in range(min(batch, n))])
        for rep in range(4):  # rep 0 is warm-up
            if rep == 1:
                sync()
                t0 = time.perf_counter()
            encoder.taps(encoder.preprocess(sample_batch["image"]), settings.taps, settings.variants)
        sync()
        gpu_only[batch] = (time.perf_counter() - t0) / (3 * len(sample_batch["key"]))

    for batch in batch_sizes:
        for workers in workers_list:
            t0 = time.perf_counter()
            for b in loader(batch, workers):
                pass
            loader_s = (time.perf_counter() - t0) / n
            try:
                torch.cuda.reset_peak_memory_stats()
                sync()
                t0 = time.perf_counter()
                for b in loader(batch, workers):
                    encoder.taps(encoder.preprocess(b["image"]), settings.taps, settings.variants)
                sync()
                total_s = (time.perf_counter() - t0) / n
                peak_mb = torch.cuda.max_memory_allocated() / 2**20
            except torch.cuda.OutOfMemoryError:
                total_s, peak_mb = float("inf"), float("nan")
                torch.cuda.empty_cache()
            rows.append((batch, workers, total_s, loader_s, gpu_only[batch], peak_mb))
    return rows


def main(argv: list[str] | None = None) -> int:
    import torch

    from data_extraction.extract_shard import check_hf_home, load_settings
    from data_extraction.model import build_encoder
    from data_extraction.settings import TUNED_ENV
    from data_extraction.shards import ShardDataset, download_shard, release_shard

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--batch-sizes", default="32,64,128")
    parser.add_argument("--workers", default="2,4")
    parser.add_argument("--no-write", action="store_true", help="print the recommendation, leave tuned.env alone")
    args = parser.parse_args(argv)
    batch_sizes = [int(v) for v in args.batch_sizes.split(",")]
    workers_list = [int(v) for v in args.workers.split(",")]

    settings = benchmark_settings(load_settings())
    check_hf_home(settings)
    print(f"GPU {torch.cuda.get_device_name(0)}, model {settings.model_size}, taps {settings.taps}, "
          f"variants {settings.variants}", flush=True)

    t0 = time.perf_counter()
    files = download_shard(settings, 1)
    download_s = time.perf_counter() - t0
    print(f"shard 1 download: {download_s:.1f} s", flush=True)
    try:
        dataset = ShardDataset(files, limit=args.samples)
        encoder = build_encoder(settings.model_size, "cuda")
        rows = _measure(settings, dataset, encoder, batch_sizes, workers_list, len(dataset))
    finally:
        release_shard(files)

    print(f"{'batch':>5} {'workers':>7} {'s/sample':>9} {'loader s/sample':>16} {'gpu s/sample':>13} {'peak MB':>8}")
    for batch, workers, total_s, loader_s, gpu_s, peak in rows:
        print(f"{batch:5d} {workers:7d} {total_s:9.4f} {loader_s:16.4f} {gpu_s:13.4f} {peak:8.0f}")

    grid = {(b, w): 1.0 / total for b, w, total, *_ in rows if math.isfinite(total)}
    best = best_grid_point(grid)
    recommendation = recommend(1.0 / grid[best], download_s, grid)
    print("recommendation:", recommendation, flush=True)
    if not args.no_write:
        write_tuned_env(TUNED_ENV, recommendation)
        print(f"written to {TUNED_ENV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
