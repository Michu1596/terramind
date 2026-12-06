"""File names, paths and atomic writes."""

import errno
import json
import os
from pathlib import Path

import torch

DISK_FULL_ERRNOS = (errno.ENOSPC, errno.EDQUOT)


class DiskFull(OSError):
    """A write was refused because the disk or the quota is full; the message names the file."""


def latent_filename(layer: int, variant: str) -> str:
    return f"latents_{layer}_{variant}.pt"


def shard_file(run_dir: Path, shard_id: int) -> Path:
    return run_dir / "shards" / f"shard_{shard_id:06d}.pt"


def chunk_file(run_dir: Path, shard_id: int, k: int) -> Path:
    return run_dir / "chunks" / f"shard_{shard_id:06d}_c{k:04d}.pt"


def _atomic_write(path: Path, write) -> None:
    """Run `write(file)` on a sibling .tmp, fsync, then rename: a torn file never has the final name.

    Whatever goes wrong (disk full, a signal turned into SystemExit, any error) the .tmp is removed, so a
    failed write never keeps holding the quota it ran out of. A full disk or quota becomes `DiskFull`.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException as exc:
        tmp.unlink(missing_ok=True)
        if isinstance(exc, OSError) and exc.errno in DISK_FULL_ERRNOS:
            raise DiskFull(exc.errno, f"disk or quota full while writing {path}: {exc.strerror}") from exc
        raise


def save_atomic(obj: object, path: Path) -> None:
    _atomic_write(path, lambda f: torch.save(obj, f))


def write_json_atomic(obj: dict, path: Path) -> None:
    _atomic_write(path, lambda f: f.write(json.dumps(obj, indent=2, sort_keys=True).encode()))
