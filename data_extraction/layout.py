"""File names, paths and atomic writes."""

import os
from pathlib import Path

import torch


def latent_filename(layer: int, variant: str) -> str:
    return f"latents_{layer}_{variant}.pt"


def shard_file(run_dir: Path, shard_id: int) -> Path:
    return run_dir / "shards" / f"shard_{shard_id:06d}.pt"


def chunk_file(run_dir: Path, shard_id: int, k: int) -> Path:
    return run_dir / "chunks" / f"shard_{shard_id:06d}_c{k:04d}.pt"


def save_atomic(obj: object, path: Path) -> None:
    """Write via a sibling .tmp file, fsync, then rename: a torn file never has the final name."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
