"""Encode one TerraMesh shard into an atomic per-shard latent file, with chunk checkpoints and resume."""

import argparse
import importlib.metadata
import math
import os
import signal
import socket
import sys
import time
from pathlib import Path
from typing import Protocol

import torch
from torch.utils.data import DataLoader, Subset

from data_extraction.layout import DiskFull, chunk_file, save_atomic, shard_file
from data_extraction.log import get_logger, setup_logging
from data_extraction.model import assert_input_sane, build_encoder, preprocessing_id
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

log = get_logger("extract")

_input_checked = False


class ResumeMismatch(RuntimeError):
    pass


class ConfigMismatch(RuntimeError):
    pass


class NonFiniteLatents(RuntimeError):
    pass


class ShardsPurged(RuntimeError):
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
    """What a shard file must have been written with. Computable without loading the model.

    `preprocessing` is added only for families whose input handling is not the TerraMind default, so
    TerraMind shard files written before it existed still pass `_check_fingerprint`.
    """
    fp = {
        "model_size": settings.model_size,
        "taps": settings.taps,
        "variants": list(settings.variants),
        "dataset_revision": settings.dataset_revision,
        "limit": settings.limit,
        "split": settings.split,
    }
    preprocessing = preprocessing_id(settings.model_size)
    if preprocessing is not None:
        fp["preprocessing"] = preprocessing
    return fp


def _load(path: Path, mmap: bool = False) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)


def _check_fingerprint(settings: Settings, found: dict, path: Path) -> None:
    expected = fingerprint(settings)
    # shard files written before `limit` / `split` joined the fingerprint were full runs of the train split
    found = {"limit": None, "split": "train", **found}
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


def format_timings(timings: dict[str, float], encode_s: float) -> str:
    """One batch's (or a mean) stage times in ms: totals first, then every block. `other` = preprocess + Python overhead."""
    if not timings:
        return "stage timings unavailable"
    blocks = {k: v for k, v in timings.items() if k.startswith("block")}
    other = encode_s * 1000.0 - sum(timings.values())
    head = (
        f"embed {timings.get('embed', 0.0):.1f} blocks {sum(blocks.values()):.1f} "
        f"tap {timings.get('tap', 0.0):.1f} to_cpu {timings.get('to_cpu', 0.0):.1f} other {other:.1f} ms"
    )
    per_block = " ".join(f"b{name.removeprefix('block')} {ms:.1f}" for name, ms in blocks.items())
    return f"{head} | {per_block}" if per_block else head


class _BatchStats:
    """Sums over the batches of one chunk: samples, DataLoader wait, encode time, per-stage ms."""

    def __init__(self):
        self.batches = 0
        self.samples = 0
        self.wait_s = 0.0
        self.encode_s = 0.0
        self.stage_ms: dict[str, float] = {}

    def add(self, samples: int, wait_s: float, encode_s: float, timings: dict[str, float]) -> None:
        self.batches += 1
        self.samples += samples
        self.wait_s += wait_s
        self.encode_s += encode_s
        for name, ms in timings.items():
            self.stage_ms[name] = self.stage_ms.get(name, 0.0) + ms

    def mean_stage_ms(self) -> dict[str, float]:
        return {name: ms / self.batches for name, ms in self.stage_ms.items()}


def _encode_chunk(settings, dataset, encoder, lo: int, hi: int, label: str = "chunk") -> dict:
    global _input_checked
    loader = DataLoader(
        Subset(dataset, range(lo, hi)),
        batch_size=settings.batch_size,
        num_workers=settings.num_workers,
    )
    total_batches = math.ceil((hi - lo) / settings.batch_size)
    latents: dict[str, dict[int, list]] = {v: {k: [] for k in settings.taps} for v in settings.variants}
    meta, time_ns, keys = [], [], []
    stats = _BatchStats()
    t_start = t_ready = time.perf_counter()
    for i, batch in enumerate(loader, 1):
        wait_s = time.perf_counter() - t_ready  # time the GPU side sat idle waiting for decoded samples
        t_encode = time.perf_counter()
        x = encoder.preprocess(batch["image"])
        if not _input_checked:
            assert_input_sane(x)
            _input_checked = True
        taps = encoder.taps(x, settings.taps, settings.variants)
        encode_s = time.perf_counter() - t_encode  # taps ends in a device-to-host copy, so this includes the GPU work
        timings = getattr(encoder, "last_timings", None) or {}
        _check_finite(taps, list(batch["key"]))
        for v, per_layer in taps.items():
            for k, t in per_layer.items():
                latents[v][k].append(t)
        meta.append(batch["meta"])
        time_ns.append(batch["time_ns"])
        keys.extend(batch["key"])
        stats.add(len(batch["key"]), wait_s, encode_s, timings)
        if i == 1 or i == total_batches or i % settings.log_every == 0:
            rate = stats.samples / max(time.perf_counter() - t_start, 1e-9)
            log.info(
                "%s batch %d/%d (%d/%d samples, %.1f samples/s) wait %.3f s encode %.3f s | %s",
                label, i, total_batches, stats.samples, hi - lo, rate, wait_s, encode_s,
                format_timings(timings, encode_s),
            )
        t_ready = time.perf_counter()
    elapsed = time.perf_counter() - t_start
    log.info(
        "%s encoded %d samples in %d batches, %.1f s (%.1f samples/s); loader wait %.1f s, encode %.1f s",
        label, stats.samples, stats.batches, elapsed, stats.samples / max(elapsed, 1e-9), stats.wait_s, stats.encode_s,
    )
    log.info(
        "%s mean per batch: wait %.3f s encode %.3f s | %s",
        label, stats.wait_s / stats.batches, stats.encode_s / stats.batches,
        format_timings(stats.mean_stage_ms(), stats.encode_s / stats.batches),
    )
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
    info = {**_info(settings, shard_id), **getattr(encoder, "provenance", {})}

    chunks = []
    for k, (lo, hi) in enumerate(bounds):
        path = chunk_file(settings.run_dir, shard_id, k)
        label = f"shard {shard_id}" if len(bounds) == 1 else f"shard {shard_id} chunk {k + 1}/{len(bounds)}"
        if len(bounds) > 1 and path.exists():
            log.info("%s: resuming from checkpoint %s", label, path.name)
            chunk = _load(path)
            _check_fingerprint(settings, chunk["info"]["fingerprint"], path)
            if chunk["keys"] != dataset.keys[lo:hi]:
                raise ResumeMismatch(
                    f"{path} holds different samples than rows {lo}:{hi} of shard {shard_id}; "
                    "the shard's member order or keys changed. Delete the chunks directory to start over."
                )
        else:
            chunk = _encode_chunk(settings, dataset, encoder, lo, hi, label)
            chunk["info"] = info
            if len(bounds) > 1:
                save_atomic(chunk, path)
        chunks.append(chunk)

    result = chunks[0] if len(chunks) == 1 else _concat(chunks, info)
    result["info"] = info
    t_write = time.perf_counter()
    save_atomic(result, out)
    log.info(
        "shard %d: wrote %s (%.0f MB) in %.1f s", shard_id, out.name, out.stat().st_size / 1e6, time.perf_counter() - t_write
    )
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


def refuse_purged_shards(settings: Settings, shard_ids: list[int]) -> None:
    """Finished shards are detected by their shard file, so after `merge --purge-shards` every shard would
    look unfinished and the whole run would be encoded again."""
    if not (settings.run_dir / "manifest.json").exists():
        return
    missing = [s for s in shard_ids if not shard_file(settings.run_dir, s).exists()]
    if missing:
        raise ShardsPurged(
            f"{settings.run_dir} is already merged (manifest.json exists) but has no shard file for {missing}; "
            "its shard files were purged, so extracting would re-encode them. To do that deliberately run "
            "`python -m data_extraction.extract_shard --shards <ids> --force` as a Slurm job (launch.sh cannot pass --force)."
        )


def _parse_shards(text: str) -> list[int]:
    return [int(part) for part in text.split(",") if part.strip()]


def _device_description() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA device"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", required=True, type=_parse_shards, help="comma-separated shard ids")
    parser.add_argument(
        "--force", action="store_true", help="recompute shards that already have a file, or whose file was purged"
    )
    args = parser.parse_args(argv)

    setup_logging()
    install_sigterm_handler()
    settings = load_settings()
    outside = [s for s in args.shards if s not in settings.shard_ids]
    if outside:
        parser.error(f"shards {outside} are outside the run's shard range {settings.shard_ids}")
    check_hf_home(settings)

    if not args.force:
        refuse_purged_shards(settings, args.shards)
    if args.force:
        for shard_id in args.shards:
            shard_file(settings.run_dir, shard_id).unlink(missing_ok=True)
            for k in range(1000):
                chunk_file(settings.run_dir, shard_id, k).unlink(missing_ok=True)

    log.info(
        "host %s | GPU %s | torch %s | terratorch %s | slurm job %s task %s",
        socket.gethostname(), _device_description(), torch.__version__, _version("terratorch"),
        os.environ.get("SLURM_JOB_ID", "-"), os.environ.get("SLURM_ARRAY_TASK_ID", "-"),
    )
    log.info(
        "split %s | model %s | taps %s | variants %s | batch %d | workers %d | prefetch %d | log every %d batches",
        settings.split, settings.model_size, settings.taps, settings.variants, settings.batch_size,
        settings.num_workers, settings.prefetch_ahead, settings.log_every,
    )
    log.info("run dir %s | scratch %s", settings.run_dir, settings.shard_scratch_dir)
    todo = [s for s in args.shards if not shard_is_done(settings, s)]
    log.info("shards requested %s, to process %s", args.shards, todo)
    if not todo:
        return 0

    t_run = time.perf_counter()
    prefetcher = Prefetcher(settings, todo) if settings.prefetch_ahead > 0 else None
    try:
        t0 = time.perf_counter()
        encoder = build_encoder(settings.model_size, "cuda")
        log.info("encoder %s loaded in %.1f s", settings.model_size, time.perf_counter() - t0)
        for n, shard_id in enumerate(todo, 1):
            t_shard = time.perf_counter()
            log.info("shard %d (%d/%d of this task): waiting for files", shard_id, n, len(todo))
            files: ShardFiles = prefetcher.get(shard_id) if prefetcher else download_shard(settings, shard_id)
            log.info("shard %d: files ready after %.1f s wait", shard_id, time.perf_counter() - t_shard)
            try:
                t0 = time.perf_counter()
                dataset = ShardDataset(files, limit=settings.limit)
                log.info("shard %d: tar index built in %.1f s, %d samples", shard_id, time.perf_counter() - t0, len(dataset))
                path = process_shard(settings, shard_id, dataset, encoder)
                log.info("shard %d done in %.1f s: %s", shard_id, time.perf_counter() - t_shard, path)
            finally:
                release_shard(files)
    finally:
        if prefetcher:
            prefetcher.close()
    log.info("task finished: %d shards in %.1f s", len(todo), time.perf_counter() - t_run)
    return 0


def run() -> int:
    try:
        return main()
    except DiskFull as exc:
        log.error(
            "%s. Free space (see `entropy_account_info`), then submit the same launch command again: finished "
            "shards and chunk checkpoints are kept and the run resumes from them.", exc,
        )
        return 75  # EX_TEMPFAIL


if __name__ == "__main__":
    sys.exit(run())
