"""Concatenate per-shard latent files into one file per (layer, variant) plus manifest.json."""

import argparse
import json
import os
import shutil
import sys
import warnings
from collections import Counter
from pathlib import Path

import torch

from data_extraction.extract_shard import (
    ConfigMismatch,
    NonFiniteLatents,
    _check_fingerprint,
    load_settings,
)
from data_extraction.layout import latent_filename, save_atomic, shard_file
from data_extraction.sample import META_COLUMNS
from data_extraction.settings import Settings


class MissingShards(RuntimeError):
    pass


class DuplicateKeys(RuntimeError):
    pass


def _write_json_atomic(obj: dict, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True))
    os.replace(tmp, path)


def merge_run(settings: Settings, purge_scratch: bool = False) -> list[Path]:
    run_dir = settings.run_dir
    ids = settings.shard_ids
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

    first_info = shards[0]["info"]
    written = []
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
                "variant": variant,
                "layer": layer,
                "dataset_revision": settings.dataset_revision,
                "shards": ids,
                "num_rows": len(keys),
                "meta_columns": first_info["meta_columns"],
                "cloud_definition": first_info["cloud_definition"],
                "torch": first_info["torch"],
                "terratorch": first_info["terratorch"],
            }
            out = run_dir / latent_filename(layer, variant)
            save_atomic(
                {"latents": latents, "meta": meta, "keys": keys, "time_ns": time_ns, "info": info}, out
            )
            written.append(out)
            del latents

    _write_json_atomic(
        {
            "settings": settings.model_dump(mode="json"),
            "versions": {"torch": first_info["torch"], "terratorch": first_info["terratorch"]},
            "dataset_revision": settings.dataset_revision,
            "shards": {str(i): len(s["keys"]) for i, s in zip(ids, shards)},
            "total_rows": len(keys),
            "files": [p.name for p in written],
        },
        run_dir / "manifest.json",
    )

    if purge_scratch and settings.shard_scratch_dir.exists():
        for d in settings.shard_scratch_dir.glob("shard_*"):
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--purge-scratch", action="store_true")
    args = parser.parse_args(argv)
    for path in merge_run(load_settings(), purge_scratch=args.purge_scratch):
        print(path, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
