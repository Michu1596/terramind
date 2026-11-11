"""Checks: `provenance` (compare against the existing intervention files) and `probe` (ridge R^2)."""

import argparse
import io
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


def probe(run_dir: Path, rows: int, min_r2: float) -> int:
    files = {layer_from_filename(p.name): p for p in run_dir.glob("latents_*_layer_norm_last.pt")}
    if not files:
        raise SystemExit(f"no latents_*_layer_norm_last.pt in {run_dir}")
    layer = max(files)
    data = torch.load(files[layer], map_location="cpu", weights_only=True)
    n = data["latents"].shape[0]
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(0))[: min(rows, n)]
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_prov = sub.add_parser("provenance")
    p_prov.add_argument("--file", action="append", required=True, dest="files")
    p_prov.add_argument("--rows", default="0,1,2,4", help="file rows that the first samples of shard 1 should match")
    p_probe = sub.add_parser("probe")
    p_probe.add_argument("--run-dir", required=True, type=Path)
    p_probe.add_argument("--rows", type=int, default=1000)
    p_probe.add_argument("--min-r2", type=float, default=0.4)
    args = parser.parse_args(argv)
    if args.command == "provenance":
        return provenance(args.files, [int(r) for r in args.rows.split(",")])
    return probe(args.run_dir, args.rows, args.min_r2)


if __name__ == "__main__":
    sys.exit(main())
