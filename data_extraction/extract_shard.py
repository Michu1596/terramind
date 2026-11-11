"""Encode one TerraMesh shard into an atomic per-shard latent file, with chunk checkpoints and resume."""

import argparse
import importlib.metadata
import os
import signal
import sys
from pathlib import Path
from typing import Protocol

import torch
from torch.utils.data import DataLoader, Subset

from data_extraction.layout import chunk_file, save_atomic, shard_file
from data_extraction.model import Encoder, assert_input_sane
from data_extraction.sample import CLOUD_DEFINITION, META_COLUMNS
from data_extraction.settings import Settings
from data_extraction.shards import (
    Prefetcher,
    ShardDataset,
    ShardDatasetLike,
    ShardFiles,
    download_shard,
    release_shard,
)

_input_checked = False


class ResumeMismatch(RuntimeError):
    pass


class ConfigMismatch(RuntimeError):
    pass


class NonFiniteLatents(RuntimeError):
    pass


class EncoderLike(Protocol):
    dim: int
    depth: int
    device: str

    def preprocess(self, dn: torch.Tensor) -> torch.Tensor: ...

    def taps(self, x: torch.Tensor, layers, variants) -> dict[str, dict[int, torch.Tensor]]: ...


def load_settings() -> Settings:
    return Settings()


def fingerprint(settings: Settings) -> dict:
    return {
        "model_size": settings.model_size,
        "taps": settings.taps,
        "variants": list(settings.variants),
        "dataset_revision": settings.dataset_revision,
        "limit": settings.limit,
    }


def _load(path: Path, mmap: bool = False) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)


def _check_fingerprint(settings: Settings, found: dict, path: Path) -> None:
    expected = fingerprint(settings)
    found = {"limit": None, **found}  # shard files written before `limit` joined the fingerprint were full runs
    if found != expected:
        raise ConfigMismatch(f"{path} was written with {found}, current settings are {expected}")


def shard_is_done(settings: Settings, shard_id: int) -> bool:
    """True when the shard file exists; a finished file from other settings raises ConfigMismatch."""
    path = shard_file(settings.run_dir, shard_id)
    if not path.exists():
        return False
    _check_fingerprint(settings, _load(path, mmap=True)["info"]["fingerprint"], path)
    return True


def _version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _info(settings: Settings, shard_id: int) -> dict:
    return {
        "fingerprint": fingerprint(settings),
        "shard_id": shard_id,
        "settings": settings.model_dump(mode="json"),
        "meta_columns": list(META_COLUMNS),
        "cloud_definition": CLOUD_DEFINITION,
        "torch": str(torch.__version__),
        "terratorch": _version("terratorch"),
    }


def _check_finite(latents: dict, keys: list[str]) -> None:
    bad: set[int] = set()
    for per_layer in latents.values():
        for t in per_layer.values():
            bad.update(torch.nonzero(~torch.isfinite(t).all(dim=1)).flatten().tolist())
    if bad:
        raise NonFiniteLatents(f"non-finite latents for keys {[keys[i] for i in sorted(bad)]}")


def _encode_chunk(settings, dataset, encoder, lo: int, hi: int) -> dict:
    global _input_checked
    loader = DataLoader(
        Subset(dataset, range(lo, hi)),
        batch_size=settings.batch_size,
        num_workers=settings.num_workers,
    )
    latents: dict[str, dict[int, list]] = {v: {k: [] for k in settings.taps} for v in settings.variants}
    meta, time_ns, keys = [], [], []
    for batch in loader:
        x = encoder.preprocess(batch["image"])
        if not _input_checked:
            assert_input_sane(x)
            _input_checked = True
        taps = encoder.taps(x, settings.taps, settings.variants)
        _check_finite(taps, list(batch["key"]))
        for v, per_layer in taps.items():
            for k, t in per_layer.items():
                latents[v][k].append(t)
        meta.append(batch["meta"])
        time_ns.append(batch["time_ns"])
        keys.extend(batch["key"])
    return {
        "latents": {v: {k: torch.cat(parts) for k, parts in per.items()} for v, per in latents.items()},
        "meta": torch.cat(meta),
        "time_ns": torch.cat(time_ns),
        "keys": keys,
        "info": _info(settings, 0),
    }


def _concat(chunks: list[dict], info: dict) -> dict:
    first = chunks[0]
    return {
        "latents": {
            v: {k: torch.cat([c["latents"][v][k] for c in chunks]) for k in first["latents"][v]}
            for v in first["latents"]
        },
        "meta": torch.cat([c["meta"] for c in chunks]),
        "time_ns": torch.cat([c["time_ns"] for c in chunks]),
        "keys": [key for c in chunks for key in c["keys"]],
        "info": info,
    }


def process_shard(
    settings: Settings, shard_id: int, dataset: ShardDatasetLike, encoder: EncoderLike
) -> Path:
    out = shard_file(settings.run_dir, shard_id)
    if shard_is_done(settings, shard_id):
        return out

    n = len(dataset)
    if n == 0:
        raise ValueError(f"shard {shard_id} has no samples")
    size = settings.chunk_size or n
    bounds = [(lo, min(lo + size, n)) for lo in range(0, n, size)]
    info = _info(settings, shard_id)

    chunks = []
    for k, (lo, hi) in enumerate(bounds):
        path = chunk_file(settings.run_dir, shard_id, k)
        if len(bounds) > 1 and path.exists():
            chunk = _load(path)
            _check_fingerprint(settings, chunk["info"]["fingerprint"], path)
            if chunk["keys"] != dataset.keys[lo:hi]:
                raise ResumeMismatch(
                    f"{path} holds different samples than rows {lo}:{hi} of shard {shard_id}; "
                    "the shard's member order or keys changed. Delete the chunks directory to start over."
                )
        else:
            chunk = _encode_chunk(settings, dataset, encoder, lo, hi)
            chunk["info"] = info
            if len(bounds) > 1:
                save_atomic(chunk, path)
        chunks.append(chunk)

    result = chunks[0] if len(chunks) == 1 else _concat(chunks, info)
    result["info"] = info
    save_atomic(result, out)
    for k in range(len(bounds)):
        chunk_file(settings.run_dir, shard_id, k).unlink(missing_ok=True)
    return out


def check_hf_home(settings: Settings) -> None:
    current = os.environ.get("HF_HOME")
    if current is None or Path(current) != settings.hf_home:
        raise RuntimeError(
            f"HF_HOME is {current!r} but settings.hf_home is {settings.hf_home}; "
            "huggingface_hub reads HF_HOME at import, so export it (or TM_HF_HOME) before starting"
        )


def install_sigterm_handler() -> None:
    """Slurm stops a job with SIGTERM; turning it into SystemExit lets `finally` release the shard files."""
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))


def _parse_shards(text: str) -> list[int]:
    return [int(part) for part in text.split(",") if part.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", required=True, type=_parse_shards, help="comma-separated shard ids")
    parser.add_argument("--force", action="store_true", help="recompute shards that already have a file")
    args = parser.parse_args(argv)

    install_sigterm_handler()
    settings = load_settings()
    outside = [s for s in args.shards if s not in settings.shard_ids]
    if outside:
        parser.error(f"shards {outside} are outside the run's shard range {settings.shard_ids}")
    check_hf_home(settings)

    if args.force:
        for shard_id in args.shards:
            shard_file(settings.run_dir, shard_id).unlink(missing_ok=True)
            for k in range(1000):
                chunk_file(settings.run_dir, shard_id, k).unlink(missing_ok=True)

    todo = [s for s in args.shards if not shard_is_done(settings, s)]
    print(f"shards requested {args.shards}, to process {todo}", flush=True)
    if not todo:
        return 0

    prefetcher = Prefetcher(settings, todo) if settings.prefetch_ahead > 0 else None
    try:
        encoder = Encoder(settings.model_size, "cuda")
        for shard_id in todo:
            files: ShardFiles = prefetcher.get(shard_id) if prefetcher else download_shard(settings, shard_id)
            try:
                dataset = ShardDataset(files, limit=settings.limit)
                path = process_shard(settings, shard_id, dataset, encoder)
                print(f"shard {shard_id} written to {path}", flush=True)
            finally:
                release_shard(files)
    finally:
        if prefetcher:
            prefetcher.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
