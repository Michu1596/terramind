"""Concatenate per-shard latent files into one file per (layer, variant) plus manifest.json."""

import argparse
import shutil
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import torch

from data_extraction.extract_shard import (
    ConfigMismatch,
    NonFiniteLatents,
    _check_fingerprint,
    install_sigterm_handler,
    load_settings,
)
from data_extraction.layout import DiskFull, latent_filename, save_atomic, shard_file, write_json_atomic
from data_extraction.log import get_logger, setup_logging
from data_extraction.sample import META_COLUMNS
from data_extraction.settings import Settings

log = get_logger("merge")


class MissingShards(RuntimeError):
    pass


class DuplicateKeys(RuntimeError):
    pass


def verify_outputs(written: list[Path], num_rows: int) -> None:
    """Re-open every merged file and check it holds `num_rows` rows in every field."""
    for path in written:
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        counts = {name: len(data[name]) for name in ("latents", "meta", "keys", "time_ns")}
        if set(counts.values()) != {num_rows}:
            raise RuntimeError(f"{path.name}: rows per field {counts}, expected {num_rows} rows in each")


def _shard_provenance(info: dict) -> dict:
    """What a shard says about how it was made, for the families that say anything: the checkpoint snapshot
    (recorded by the encoder) and the preprocessing id (part of the fingerprint)."""
    found = {}
    if "preprocessing" in info["fingerprint"]:
        found["preprocessing"] = info["fingerprint"]["preprocessing"]
    if "checkpoint" in info:
        found["checkpoint"] = info["checkpoint"]
    return found


def _provenance(shards: list[dict]) -> dict:
    """Provenance of the run; the checkpoint snapshot must be the same in every shard, because the weights
    are fetched unpinned in each task."""
    found = _shard_provenance(shards[0]["info"])
    for shard in shards[1:]:
        other = _shard_provenance(shard["info"])
        if other != found:
            raise ConfigMismatch(
                f"shard {shard['info'].get('shard_id')} was written with {other}, shard "
                f"{shards[0]['info'].get('shard_id')} with {found}: checkpoint or preprocessing differ"
            )
    return found


def merge_run(settings: Settings, purge_scratch: bool = False, purge_shards: bool = False) -> list[Path]:
    t_merge = time.perf_counter()
    run_dir = settings.run_dir
    ids = settings.shard_ids
    log.info("merge start: split %s, %d shards, run dir %s", settings.split, len(ids), run_dir)
    missing = [i for i in ids if not shard_file(run_dir, i).exists()]
    if missing:
        raise MissingShards(f"no shard file in {run_dir / 'shards'} for ids {missing}")

    # mmap: tensors stay on disk until a (variant, layer) is concatenated, so peak memory is one output.
    shards = []
    for i in ids:
        path = shard_file(run_dir, i)
        obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        _check_fingerprint(settings, obj["info"]["fingerprint"], path)
        shards.append(obj)

    keys = [k for s in shards for k in s["keys"]]
    duplicates = [k for k, n in Counter(keys).items() if n > 1]
    if duplicates:
        raise DuplicateKeys(f"{len(duplicates)} keys occur in more than one shard row, e.g. {duplicates[:5]}")
    meta = torch.cat([s["meta"] for s in shards])
    time_ns = torch.cat([s["time_ns"] for s in shards])
    for column, name in enumerate(META_COLUMNS):
        bad = int((~torch.isfinite(meta[:, column])).sum())
        if bad:
            warnings.warn(f"{bad} non-finite values in meta column {name}; rows kept", UserWarning)

    log.info("loaded %d shard files (mmap): %d rows", len(shards), len(keys))
    first_info = shards[0]["info"]
    provenance = _provenance(shards)
    written: list[Path] = []
    preexisting = {run_dir / latent_filename(k, v) for v in settings.variants for k in settings.taps}
    preexisting = {p for p in preexisting if p.exists()}
    try:
        _write_outputs(settings, shards, keys, meta, time_ns, first_info, provenance, written)
        verify_outputs(written, len(keys))
        write_json_atomic(
            {
                "settings": settings.model_dump(mode="json"),
                "versions": {"torch": first_info["torch"], "terratorch": first_info["terratorch"]},
                "provenance": provenance,
                "dataset_revision": settings.dataset_revision,
                "shards": {str(i): len(s["keys"]) for i, s in zip(ids, shards)},
                "total_rows": len(keys),
                "files": [p.name for p in written],
            },
            run_dir / "manifest.json",
        )
    except BaseException:
        # A half merge must not keep holding quota (a full quota is the likely reason it failed): remove the
        # files this attempt created. Files that a complete earlier merge left are kept (re-merging the same
        # shard files rewrites identical content), as is its manifest. The shard files are untouched.
        for path in written:
            if path not in preexisting:
                path.unlink(missing_ok=True)
        raise

    if purge_shards:
        removed = 0
        for i in ids:
            path = shard_file(run_dir, i)
            removed += path.stat().st_size
            path.unlink()
        log.info("purged %d shard files (%.1f GB) after verifying %d merged files", len(ids), removed / 1e9, len(written))
    if purge_scratch and settings.shard_scratch_dir.exists():
        for d in settings.shard_scratch_dir.glob("shard_*"):
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
    log.info("merge done: %d files, %d rows in %.1f s", len(written), len(keys), time.perf_counter() - t_merge)
    return written


def _write_outputs(settings, shards, keys, meta, time_ns, first_info, provenance, written) -> None:
    run_dir = settings.run_dir
    ids = settings.shard_ids
    for variant in settings.variants:
        for layer in settings.taps:
            latents = torch.cat([s["latents"][variant][layer] for s in shards])
            bad_rows = torch.nonzero(~torch.isfinite(latents).all(dim=1)).flatten().tolist()
            if bad_rows:
                raise NonFiniteLatents(
                    f"non-finite latents ({variant}, layer {layer}) for keys {[keys[i] for i in bad_rows[:10]]}"
                )
            info = {
                "model_size": settings.model_size,
                "split": settings.split,
                "variant": variant,
                "layer": layer,
                "dataset_revision": settings.dataset_revision,
                "shards": ids,
                "num_rows": len(keys),
                "meta_columns": first_info["meta_columns"],
                "cloud_definition": first_info["cloud_definition"],
                "torch": first_info["torch"],
                "terratorch": first_info["terratorch"],
                **provenance,
            }
            out = run_dir / latent_filename(layer, variant)
            t_write = time.perf_counter()
            save_atomic(
                {"latents": latents, "meta": meta, "keys": keys, "time_ns": time_ns, "info": info}, out
            )
            written.append(out)
            log.info("wrote %s (%.0f MB) in %.1f s", out.name, out.stat().st_size / 1e6, time.perf_counter() - t_write)
            del latents


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--purge-scratch", action="store_true")
    parser.add_argument(
        "--purge-shards",
        action="store_true",
        help="delete the per-shard files once the merged files are verified and manifest.json is written; "
        "extraction refuses to run on this run dir afterwards (it would re-encode every shard)",
    )
    args = parser.parse_args(argv)
    setup_logging()
    install_sigterm_handler()  # a scancel / time limit becomes SystemExit, so the cleanup in merge_run runs
    try:
        merge_run(load_settings(), purge_scratch=args.purge_scratch, purge_shards=args.purge_shards)
    except DiskFull as exc:
        log.error("%s. Free space (see `entropy_account_info`) and run the merge again: shard files are untouched.", exc)
        return 75  # EX_TEMPFAIL
    return 0


if __name__ == "__main__":
    sys.exit(main())
