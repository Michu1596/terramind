"""Checks: `provenance` (compare against the existing intervention files) and `probe` (ridge R^2)."""

import argparse
import io
import json
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

from data_extraction.sample import decode_pair
from data_extraction.settings import TERRAMESH_REVISION, VARIANT_NAMES
from data_extraction.shards import REPO_ID, shard_tar_name

RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


def layer_from_filename(name: str) -> int:
    match = re.search(r"latents_(\d+)_", Path(name).name)
    if not match:
        raise ValueError(f"cannot read a layer number from {name!r}")
    return int(match.group(1))


def cosine_and_relative_l2(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row cosine similarity and ||a - b|| / ||b||."""
    return F.cosine_similarity(a, b, dim=1), (a - b).norm(dim=1) / b.norm(dim=1)


def check_meta(sample_latlon: torch.Tensor, file_latlon: torch.Tensor, tol: float = 5e-5) -> None:
    diff = (sample_latlon.double() - file_latlon.double()).abs()
    if (diff > tol).any():
        raise SystemExit(
            f"lat/lon of the regenerated samples differ from the file rows (max diff {float(diff.max()):.6f}); "
            "the row mapping is wrong, so the comparison would be meaningless"
        )


def _standardize(x_train: torch.Tensor):
    mean, std = x_train.mean(0), x_train.std(0).clamp_min(1e-8)
    return mean, std


def _ridge_fit_predict(x_train, y_train, x_test, alpha: float) -> torch.Tensor:
    mean, std = _standardize(x_train)
    xt, xe = (x_train - mean) / std, (x_test - mean) / std
    y_mean = y_train.mean()
    eye = torch.eye(xt.shape[1], dtype=xt.dtype)
    w = torch.linalg.solve(xt.T @ xt + alpha * eye, xt.T @ (y_train - y_mean))
    return xe @ w + y_mean


def _folds(n: int, k: int, seed: int) -> list[torch.Tensor]:
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    return list(perm.tensor_split(k))


def _best_alpha(x, y, inner_folds: int, seed: int) -> float:
    folds = _folds(len(y), inner_folds, seed)
    scores = []
    for alpha in RIDGE_ALPHAS:
        sse = 0.0
        for i, test in enumerate(folds):
            train = torch.cat([f for j, f in enumerate(folds) if j != i])
            pred = _ridge_fit_predict(x[train], y[train], x[test], alpha)
            sse += float(((pred - y[test]) ** 2).sum())
        scores.append(sse)
    return RIDGE_ALPHAS[scores.index(min(scores))]


def ridge_cv_r2(x: torch.Tensor, y: torch.Tensor, folds: int = 5, inner_folds: int = 3, seed: int = 0) -> float:
    """Pooled out-of-fold R^2 of a ridge regression; the penalty is chosen by inner CV on each training fold."""
    x, y = x.double(), y.double()
    pred = torch.empty_like(y)
    split = _folds(len(y), folds, seed)
    for i, test in enumerate(split):
        train = torch.cat([f for j, f in enumerate(split) if j != i])
        alpha = _best_alpha(x[train], y[train], inner_folds, seed + 1)
        pred[test] = _ridge_fit_predict(x[train], y[train], x[test], alpha)
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot


def select_rows(total: int, rows: int, first: bool) -> torch.Tensor:
    """The first `rows` rows, or a seeded random draw of them."""
    count = min(rows, total)
    if first:
        return torch.arange(count)
    return torch.randperm(total, generator=torch.Generator().manual_seed(0))[:count]


def probe(run_dir: Path, rows: int, min_r2: float, first: bool = False) -> int:
    files = {layer_from_filename(p.name): p for p in run_dir.glob("latents_*_layer_norm_last.pt")}
    if not files:
        raise SystemExit(f"no latents_*_layer_norm_last.pt in {run_dir}")
    layer = max(files)
    data = torch.load(files[layer], map_location="cpu", weights_only=True)
    n = data["latents"].shape[0]
    idx = select_rows(n, rows, first)
    x = data["latents"][idx]
    meta = data["meta"][idx]
    targets = {"mean_elev": meta[:, 3], "abs_lat": meta[:, 0].abs()}
    results = {}
    for name, y in targets.items():
        ok = torch.isfinite(y)
        results[name] = ridge_cv_r2(x[ok], y[ok])
        print(f"layer {layer} layer_norm_last, {int(ok.sum())} rows: R^2({name}) = {results[name]:.3f}", flush=True)
    if results["mean_elev"] < min_r2:
        print(f"FAIL: elevation R^2 {results['mean_elev']:.3f} < {min_r2}", flush=True)
        return 1
    return 0


def _first_members(modality: str, count: int, revision: str) -> list[tuple[str, bytes]]:
    """First `count` samples of shard 1 via an HTTP range read (no 7 GB download)."""
    url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{revision}/train/{modality}/{shard_tar_name(1)}"
    request = urllib.request.Request(url, headers={"Range": f"bytes=0-{4_000_000 * count - 1}"})
    with urllib.request.urlopen(request, timeout=300) as response:
        head = response.read()
    members = []
    with tarfile.open(fileobj=io.BytesIO(head), mode="r:") as tf:
        for _ in range(count):
            member = tf.next()
            data = tf.extractfile(member).read()
            if len(data) != member.size:
                raise RuntimeError(f"{modality}: range read truncated member {member.name}")
            members.append((member.name.removesuffix(".zarr.zip"), data))
    return members


def provenance(files: list[str], rows: list[int]) -> int:
    from data_extraction.model import Encoder

    count = len(rows)
    s2, dem = _first_members("S2L2A", count, TERRAMESH_REVISION), _first_members("DEM", count, TERRAMESH_REVISION)
    if [k for k, _ in s2] != [k for k, _ in dem]:
        raise SystemExit("S2L2A and DEM keys differ")
    samples = [decode_pair(k, s2_bytes, dem_bytes) for (k, s2_bytes), (_, dem_bytes) in zip(s2, dem)]
    print("regenerated keys:", [s["key"] for s in samples], "for file rows", rows)

    loaded = {f: torch.load(f, map_location="cpu") for f in files}
    layers = sorted({layer_from_filename(f) for f in files})
    sample_latlon = torch.stack([s["meta"][:2] for s in samples])
    for f, data in loaded.items():
        check_meta(sample_latlon, data["meta"][rows, :2])
    print("lat/lon of the regenerated samples match the file rows")

    encoder = Encoder("tiny", "cuda")
    x = encoder.preprocess(torch.stack([s["image"] for s in samples]))
    taps = encoder.taps(x, layers, VARIANT_NAMES)
    for f, data in loaded.items():
        layer = layer_from_filename(f)
        reference = data["latents"][rows].float().cpu()
        for variant in VARIANT_NAMES:
            cos, rel = cosine_and_relative_l2(taps[variant][layer], reference)
            print(
                f"{Path(f).name:50s} layer {layer:2d} {variant:16s} "
                f"cosine {[round(c, 4) for c in cos.tolist()]} mean {float(cos.mean()):.4f}  "
                f"relL2 mean {float(rel.mean()):.4f}",
                flush=True,
            )
    return 0


def _load_run_file(run_dir: Path, layer: int, variant: str) -> dict:
    return torch.load(run_dir / f"latents_{layer}_{variant}.pt", map_location="cpu", weights_only=True)


def _run_files(run_dir: Path) -> dict[tuple[int, str], Path]:
    found = {}
    for path in run_dir.glob("latents_*.pt"):
        match = re.fullmatch(r"latents_(\d+)_(layer_norm_\w+)\.pt", path.name)
        if match:
            found[(int(match.group(1)), match.group(2))] = path
    return found


def compare_runs(reference: Path, candidate: Path, rows: str, latents: bool, min_cosine: float = 0.99999) -> int:
    """Rows of two runs: keys, meta and time must be identical; with `latents`, every (layer, variant) file
    both runs have must also agree (cosine >= min_cosine per row, at fp32 tolerance).

    rows: "all" (both runs must have the same number of rows), "first-shard" (the reference manifest's row
    count for shard 1, e.g. to compare a one-shard re-encode), or an integer count of leading rows.
    """
    ref_files, cand_files = _run_files(reference), _run_files(candidate)
    common = sorted(set(ref_files) & set(cand_files))
    if not common:
        raise SystemExit(f"no common (layer, variant) latent file in {reference} and {candidate}")
    layer, variant = common[-1]
    ref, cand = torch.load(ref_files[(layer, variant)], map_location="cpu", weights_only=True), torch.load(
        cand_files[(layer, variant)], map_location="cpu", weights_only=True
    )
    if rows == "all":
        if len(ref["keys"]) != len(cand["keys"]):
            raise SystemExit(f"rows differ: reference {len(ref['keys'])}, candidate {len(cand['keys'])}")
        n = len(ref["keys"])
    else:
        n = (
            int(json.loads((reference / "manifest.json").read_text())["shards"]["1"])
            if rows == "first-shard"
            else int(rows)
        )
        if min(len(ref["keys"]), len(cand["keys"])) < n:
            raise SystemExit(f"need {n} rows, reference has {len(ref['keys'])}, candidate {len(cand['keys'])}")
    if ref["keys"][:n] != cand["keys"][:n]:
        raise SystemExit("keys differ between the runs")
    if not torch.equal(ref["time_ns"][:n], cand["time_ns"][:n]):
        raise SystemExit("time_ns differs between the runs")
    if not torch.allclose(ref["meta"][:n], cand["meta"][:n], rtol=0, atol=0, equal_nan=True):
        raise SystemExit("meta differs between the runs")
    print(f"{n} rows: keys, time_ns and meta identical ({reference} vs {candidate})", flush=True)
    if latents:
        for layer, variant in common:
            a = _load_run_file(reference, layer, variant)["latents"][:n]
            b = _load_run_file(candidate, layer, variant)["latents"][:n]
            cos = F.cosine_similarity(a, b, dim=1)
            print(
                f"layer {layer:2d} {variant:16s} cosine min {float(cos.min()):.7f} "
                f"max |diff| {float((a - b).abs().max()):.2e}", flush=True,
            )
            if float(cos.min()) < min_cosine:
                raise SystemExit(f"cosine {float(cos.min()):.6f} < {min_cosine} at layer {layer} {variant}")
    return 0


def _shard_ids(run_dir: Path) -> list[int]:
    return sorted(int(p.stem.removeprefix("shard_")) for p in (run_dir / "shards").glob("shard_*.pt"))


def compare_shards(reference: Path, candidate: Path, shards: str, latents: bool, min_cosine: float = 0.99999) -> int:
    """Like `compare_runs`, on the per-shard files under `<run>/shards`, which exist before a merge and (unlike
    the merged files) may be all that is left of a run. `shards` is "all" (every shard of the reference) or
    comma-separated ids. Latents are compared for every (variant, layer) both shard files hold."""
    ids = _shard_ids(reference) if shards == "all" else [int(v) for v in shards.split(",")]
    if not ids:
        raise SystemExit(f"no shard files in {reference / 'shards'}")
    for shard_id in ids:
        paths = [r / "shards" / f"shard_{shard_id:06d}.pt" for r in (reference, candidate)]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"shard {shard_id}: missing {missing}")
        ref, cand = (torch.load(p, map_location="cpu", weights_only=True, mmap=True) for p in paths)
        if ref["keys"] != cand["keys"]:
            raise SystemExit(f"shard {shard_id}: keys differ between the runs")
        if not torch.equal(ref["time_ns"], cand["time_ns"]):
            raise SystemExit(f"shard {shard_id}: time_ns differs between the runs")
        if not torch.allclose(ref["meta"], cand["meta"], rtol=0, atol=0, equal_nan=True):
            raise SystemExit(f"shard {shard_id}: meta differs between the runs")
        line = f"shard {shard_id}: {len(ref['keys'])} rows, keys, time_ns and meta identical"
        if latents:
            common = [(v, k) for v in ref["latents"] if v in cand["latents"] for k in ref["latents"][v] if k in cand["latents"][v]]
            if not common:
                raise SystemExit(f"shard {shard_id}: no common (variant, layer) in the two shard files")
            worst = 1.0
            for variant, layer in common:
                cos = F.cosine_similarity(ref["latents"][variant][layer], cand["latents"][variant][layer], dim=1)
                worst = min(worst, float(cos.min()))
                if float(cos.min()) < min_cosine:
                    raise SystemExit(f"shard {shard_id}: cosine {float(cos.min()):.6f} < {min_cosine} at layer {layer} {variant}")
            line += f"; latents of {len(common)} (variant, layer) files agree, cosine min {worst:.7f}"
        print(line, flush=True)
    return 0


def layer_norms(run_dir: Path) -> dict[int, dict[str, float]]:
    """Mean L2 norm of the latents per layer and variant."""
    out: dict[int, dict[str, float]] = {}
    for (layer, variant), path in sorted(_run_files(run_dir).items()):
        latents = torch.load(path, map_location="cpu", weights_only=True)["latents"]
        out.setdefault(layer, {})[variant] = float(latents.norm(dim=1).mean())
    return out


PROCESSING_BASELINE_CUTOFF = "2022-01-25"  # processing baseline >= 04.00 adds +1000 to the DN
RADIOMETRY_BAND_NAMES = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")
PIXEL_STRIDE = 7


def band_summary(pixels, percentiles=(0.1, 1.0, 50.0)):
    """(12, N) int16 pixels -> per band: zero fraction, min, percentiles of the non-zero values, mean of them."""
    import numpy as np

    rows = []
    for band in pixels:
        valid = band[band > 0].astype(np.float64)
        rows.append(
            {
                "zero": float((band == 0).mean()),
                "min": float(valid.min()) if valid.size else float("nan"),
                "pct": [float(v) for v in np.percentile(valid, percentiles)] if valid.size else [],
                "mean": float(valid.mean()) if valid.size else float("nan"),
            }
        )
    return rows


def radiometry(split: str, shards: list[int], scenes: int) -> int:
    """Print the zarr band names, per-band DN percentiles before / after the processing-baseline change, and
    the per-channel statistics of 32-scene batches after Prithvi standardization with each DN offset."""
    import numpy as np
    from terratorch.models.backbones.prithvi_vit import PRITHVI_V2_MEAN, PRITHVI_V2_STD

    from data_extraction.prithvi import S2_BAND_INDICES
    from data_extraction.sample import _open_zarr_zip
    from data_extraction.settings import Settings
    from data_extraction.shards import _download_with_retries, build_tar_index, shard_tar_name

    def read(ds):
        bands = ds["bands"]
        return {
            "bands": bands.isel(time=0).values,
            "time": ds["time"].isel(time=0).values,
            "dims": bands.dims,
            "coords": {n: np.asarray(c.values).tolist() for n, c in bands.coords.items() if c.ndim == 1 and c.size == 12},
        }

    settings = Settings(split=split, run_name="radiometry_probe")
    cutoff = np.datetime64(PROCESSING_BASELINE_CUTOFF)
    periods: dict[str, list] = {"before": [], "after": []}
    scene_batches: list[tuple[str, np.ndarray]] = []
    printed_names = False
    for shard_id in shards:
        root = settings.shard_scratch_dir / f"probe_{shard_id}"
        path = _download_with_retries(settings, f"{split}/S2L2A/{shard_tar_name(shard_id)}", root)
        index = build_tar_index(path)
        chosen = np.linspace(0, len(index) - 1, min(scenes, len(index))).astype(int)
        with open(path, "rb") as fh:
            for i in chosen:
                key, offset, size = index[i]
                fh.seek(offset)
                scene = _open_zarr_zip(fh.read(size), read)
                if not printed_names:
                    print(f"zarr bands dims {scene['dims']}, 12-entry coordinates {scene['coords']}", flush=True)
                    printed_names = True
                when = scene["time"].astype("datetime64[D]")
                period = "after" if when >= cutoff else "before"
                pixels = scene["bands"][:, ::PIXEL_STRIDE, ::PIXEL_STRIDE].reshape(12, -1)
                periods[period].append(pixels)
                scene_batches.append((period, pixels))
        print(f"shard {shard_id}: {len(chosen)} scenes read", flush=True)
        import shutil

        shutil.rmtree(root, ignore_errors=True)

    mean_ref = dict(zip(S2_BAND_INDICES, PRITHVI_V2_MEAN))
    std_ref = dict(zip(S2_BAND_INDICES, PRITHVI_V2_STD))
    for period, parts in periods.items():
        if not parts:
            print(f"\n{period} {PROCESSING_BASELINE_CUTOFF}: no scenes")
            continue
        pixels = np.concatenate(parts, axis=1)
        print(f"\n{period} {PROCESSING_BASELINE_CUTOFF}: {len(parts)} scenes, {pixels.shape[1]} pixels per band")
        print(f"{'band':>5} {'zero':>6} {'min':>7} {'p0.1':>7} {'p1':>7} {'p50':>7} {'mean':>8}   Prithvi mean / std")
        for b, row in enumerate(band_summary(pixels)):
            ref = f"{mean_ref[b]:.0f} / {std_ref[b]:.0f}" if b in mean_ref else ""
            p01, p1, p50 = row["pct"] or (float("nan"),) * 3
            print(f"{RADIOMETRY_BAND_NAMES[b]:>5} {row['zero']:6.3f} {row['min']:7.0f} {p01:7.0f} {p1:7.0f} {p50:7.0f} {row['mean']:8.0f}   {ref}")

    print("\nper-channel statistics of 32-scene batches after standardization (assert_input_sane wants |mean| < 3, 0.1 < std < 5)")
    mean = np.array(PRITHVI_V2_MEAN)[:, None]
    std = np.array(PRITHVI_V2_STD)[:, None]
    for offset in (0, -1000):
        worst_mean, lowest_std, highest_std = 0.0, np.inf, 0.0
        for lo in range(0, len(scene_batches) - 31, 32):
            batch = np.concatenate([p[list(S2_BAND_INDICES)] for _, p in scene_batches[lo : lo + 32]], axis=1)
            z = (np.clip(batch.astype(np.float64) + offset, 0, None) - mean) / std
            worst_mean = max(worst_mean, float(np.abs(z.mean(axis=1)).max()))
            lowest_std = min(lowest_std, float(z.std(axis=1).min()))
            highest_std = max(highest_std, float(z.std(axis=1).max()))
        print(f"offset {offset:+5d}: worst |mean| {worst_mean:.2f}, std range {lowest_std:.2f} .. {highest_std:.2f}")
    return 0


def block_constant_fraction(band, factor: int) -> float:
    """Fraction of the factor x factor blocks of one (H, W) band that hold a single value."""
    import numpy as np

    h, w = band.shape
    blocks = band[: h - h % factor, : w - w % factor].reshape(h // factor, factor, w // factor, factor)
    return float((blocks.max(axis=(1, 3)) == blocks.min(axis=(1, 3))).mean())


def thor_radiometry(split: str, shards: list[int], scenes: int) -> int:
    """Step 0 for THOR: per-band TerraMesh DN statistics against THOR's pretraining statistics under both candidate
    scalings (DN / 10000 and (DN + 1000) / 10000), the no-data fraction, and how often the 2x2 / 6x6 blocks of the
    20 m / 60 m bands are constant (constant blocks mean average pooling returns the native pixels)."""
    import shutil

    import numpy as np

    from data_extraction.sample import _open_zarr_zip
    from data_extraction.settings import Settings
    from data_extraction.shards import _download_with_retries, build_tar_index, shard_tar_name
    from data_extraction.thor import POOL, S2_CHANNELS, S2_GSD, S2_MEAN, S2_STD

    settings = Settings(split=split, run_name="radiometry_probe")
    pixels: list = []
    constant: dict[str, list[float]] = {c: [] for c in S2_CHANNELS if POOL[S2_GSD[c]] > 1}
    for shard_id in shards:
        root = settings.shard_scratch_dir / f"thor_probe_{shard_id}"
        path = _download_with_retries(settings, f"{split}/S2L2A/{shard_tar_name(shard_id)}", root)
        index = build_tar_index(path)
        chosen = np.linspace(0, len(index) - 1, min(scenes, len(index))).astype(int)
        with open(path, "rb") as fh:
            for i in chosen:
                _key, offset, size = index[i]
                fh.seek(offset)
                bands = _open_zarr_zip(fh.read(size), lambda ds: ds["bands"].isel(time=0).values)
                pixels.append(bands[:, ::PIXEL_STRIDE, ::PIXEL_STRIDE].reshape(12, -1))
                for b, name in enumerate(S2_CHANNELS):
                    if name in constant:
                        constant[name].append(block_constant_fraction(bands[b], POOL[S2_GSD[name]]))
        print(f"shard {shard_id}: {len(chosen)} scenes read", flush=True)
        shutil.rmtree(root, ignore_errors=True)

    allpix = np.concatenate(pixels, axis=1).astype(np.float64)
    print(f"\n{allpix.shape[1]} pixels per band from {len(pixels)} scenes; non-zero values only for mean / std")
    print(f"{'band':>5} {'channel':>16} {'zero':>6} {'mean':>7} {'std':>7} {'THOR mean':>10} {'THOR std':>9} {'d/std +0':>9} {'d/std +1000':>12}")
    totals = {0: [], 1000: []}
    for b, name in enumerate(S2_CHANNELS):
        valid = allpix[b][allpix[b] > 0]
        t_mean, t_std = S2_MEAN[name] * 10000, S2_STD[name] * 10000
        row = []
        for offset in (0, 1000):
            delta = abs(valid.mean() + offset - t_mean) / t_std
            totals[offset].append(delta)
            row.append(delta)
        print(f"{RADIOMETRY_BAND_NAMES[b]:>5} {name:>16} {(allpix[b] == 0).mean():6.4f} {valid.mean():7.0f} {valid.std():7.0f} "
              f"{t_mean:10.0f} {t_std:9.0f} {row[0]:9.3f} {row[1]:12.3f}")
    for offset, deltas in totals.items():
        print(f"offset {offset:+5d}: mean |d|/std {np.mean(deltas):.3f}, worst {np.max(deltas):.3f}")
    print("\nconstant blocks (average pooling returns the native pixel when 1.0):")
    for name, values in constant.items():
        print(f"  {name:>16} {POOL[S2_GSD[name]]}x{POOL[S2_GSD[name]]}: {np.mean(values):.4f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_rad = sub.add_parser("radiometry")
    p_rad.add_argument("--split", default="val")
    p_rad.add_argument("--shards", default="1,27,54,81", help="comma-separated shard ids")
    p_rad.add_argument("--scenes", type=int, default=250, help="scenes per shard, evenly spread")
    p_rad.add_argument("--thor", action="store_true", help="THOR statistics, both scalings, no-data and block constancy")
    p_prov = sub.add_parser("provenance")
    p_prov.add_argument("--file", action="append", required=True, dest="files")
    p_prov.add_argument("--rows", default="0,1,2,4", help="file rows that the first samples of shard 1 should match")
    p_probe = sub.add_parser("probe")
    p_probe.add_argument("--run-dir", required=True, type=Path)
    p_probe.add_argument("--rows", type=int, default=1000)
    p_probe.add_argument("--min-r2", type=float, default=0.4)
    p_probe.add_argument("--first-rows", action="store_true", help="use the first --rows rows instead of a random draw")
    p_cmp = sub.add_parser("compare", help="check two runs hold the same scenes (and optionally the same latents)")
    p_cmp.add_argument("--reference", required=True, type=Path)
    p_cmp.add_argument("--candidate", required=True, type=Path)
    p_cmp.add_argument("--rows", default="all", help='"all", "first-shard" or a number of leading rows')
    p_cmp.add_argument("--latents", action="store_true", help="also compare the latents (same model on both sides)")
    p_cmp.add_argument("--shards", help='compare the per-shard files instead of the merged ones: "all" or ids like 1,2')
    p_norms = sub.add_parser("norms", help="mean latent L2 norm per layer and variant")
    p_norms.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "radiometry":
        if args.thor:
            return thor_radiometry(args.split, [int(v) for v in args.shards.split(",")], args.scenes)
        return radiometry(args.split, [int(v) for v in args.shards.split(",")], args.scenes)
    if args.command == "provenance":
        return provenance(args.files, [int(r) for r in args.rows.split(",")])
    if args.command == "compare":
        if args.shards:
            return compare_shards(args.reference, args.candidate, args.shards, args.latents)
        return compare_runs(args.reference, args.candidate, args.rows, args.latents)
    if args.command == "norms":
        for layer, per_variant in layer_norms(args.run_dir).items():
            print(f"layer {layer:2d} " + "  ".join(f"{v} {norm:9.3f}" for v, norm in per_variant.items()), flush=True)
        return 0
    return probe(args.run_dir, args.rows, args.min_r2, args.first_rows)


if __name__ == "__main__":
    sys.exit(main())
