import math

import pytest
import torch

from data_extraction.verify import (
    band_summary,
    check_meta,
    compare_runs,
    compare_shards,
    cosine_and_relative_l2,
    layer_from_filename,
    layer_norms,
    ridge_cv_r2,
    select_rows,
)


def test_layer_from_filename():
    assert layer_from_filename("latents_12_92160_for_intervention(1).pt") == 12
    assert layer_from_filename("/x/latents_2_92160_for_intervention.pt") == 2
    with pytest.raises(ValueError):
        layer_from_filename("something.pt")


def test_cosine_and_relative_l2():
    a = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    cos, rel = cosine_and_relative_l2(a, a)
    assert cos.tolist() == pytest.approx([1.0, 1.0]) and rel.tolist() == pytest.approx([0.0, 0.0])
    cos, rel = cosine_and_relative_l2(a, -a)
    assert cos.tolist() == pytest.approx([-1.0, -1.0]) and rel.tolist() == pytest.approx([2.0, 2.0])


def test_check_meta_accepts_matching_and_rejects_mismatch():
    sample = torch.tensor([[38.5666, 111.5139], [54.9352, -72.0232]])
    check_meta(sample, torch.tensor([[38.56662, 111.51388], [54.93518, -72.02322]]))
    with pytest.raises(SystemExit):
        check_meta(sample, torch.tensor([[38.5666, 111.5139], [54.9352, -72.5]]))


def test_ridge_recovers_linear_signal():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(400, 20, generator=g)
    y = x @ torch.randn(20, generator=g) + 0.1 * torch.randn(400, generator=g)
    assert ridge_cv_r2(x, y) > 0.95


def test_ridge_on_noise_is_not_predictive():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(400, 20, generator=g)
    y = torch.randn(400, generator=g)
    assert ridge_cv_r2(x, y) < 0.1
    assert not math.isnan(ridge_cv_r2(x, y))


def write_run(root, n=6, dim=4, layers=(0, 2), variants=("layer_norm_last",), shards=None, seed=0, keys=None, meta_shift=0.0):
    root.mkdir(parents=True, exist_ok=True)
    keys = keys or [f"k{i}" for i in range(n)]
    meta = torch.arange(n * 7, dtype=torch.float32).reshape(n, 7) + meta_shift
    meta[1, 3] = float("nan")
    for variant in variants:
        for layer in layers:
            latents = torch.sin(torch.arange(n * dim, dtype=torch.float32).reshape(n, dim) * (1.0 + seed) + layer)
            torch.save(
                {"latents": latents, "meta": meta, "keys": keys, "time_ns": torch.arange(n), "info": {}},
                root / f"latents_{layer}_{variant}.pt",
            )
    (root / "manifest.json").write_text(__import__("json").dumps({"shards": shards or {"1": n}, "total_rows": n}))
    return root


def test_compare_identical_runs_passes(tmp_path):
    a = write_run(tmp_path / "a")
    b = write_run(tmp_path / "b")
    assert compare_runs(a, b, rows="all", latents=True) == 0


def test_compare_first_shard_rows_of_a_longer_reference(tmp_path):
    reference = write_run(tmp_path / "ref", n=6, shards={"1": 4, "2": 2})
    # the candidate is a one-shard run: same first four rows, different afterwards
    candidate = write_run(tmp_path / "cand", n=4, shards={"1": 4})
    assert compare_runs(reference, candidate, rows="first-shard", latents=False) == 0


def test_compare_rows_beyond_the_candidate_is_an_error(tmp_path):
    reference = write_run(tmp_path / "ref", n=6)
    candidate = write_run(tmp_path / "cand", n=4)
    with pytest.raises(SystemExit, match="rows"):
        compare_runs(reference, candidate, rows="all", latents=False)


def test_compare_key_mismatch_fails(tmp_path):
    a = write_run(tmp_path / "a")
    b = write_run(tmp_path / "b", keys=["k0", "k1", "k2", "k3", "k5", "k4"])
    with pytest.raises(SystemExit, match="keys"):
        compare_runs(a, b, rows="all", latents=False)


def test_compare_meta_mismatch_fails_but_matching_nan_is_equal(tmp_path):
    a = write_run(tmp_path / "a")
    with pytest.raises(SystemExit, match="meta"):
        compare_runs(a, write_run(tmp_path / "b", meta_shift=0.5), rows="all", latents=False)


def test_compare_latents_tolerance_and_failure(tmp_path):
    a = write_run(tmp_path / "a")
    same = write_run(tmp_path / "same")
    different = write_run(tmp_path / "diff", seed=1)
    assert compare_runs(a, same, rows="all", latents=True) == 0
    with pytest.raises(SystemExit, match="cosine"):
        compare_runs(a, different, rows="all", latents=True)


def test_compare_latents_needs_a_common_layer_and_variant(tmp_path):
    a = write_run(tmp_path / "a", layers=(0,))
    b = write_run(tmp_path / "b", layers=(5,))
    with pytest.raises(SystemExit, match="common"):
        compare_runs(a, b, rows="all", latents=True)


def test_compare_integer_rows(tmp_path):
    a = write_run(tmp_path / "a", n=6)
    b = write_run(tmp_path / "b", n=5)
    assert compare_runs(a, b, rows="5", latents=True) == 0


def test_select_rows_random_draw_or_first_rows():
    assert select_rows(100, 10, first=True).tolist() == list(range(10))
    drawn = select_rows(100, 10, first=False)
    assert len(drawn) == 10 and drawn.tolist() != list(range(10))
    assert len(select_rows(5, 10, first=False)) == 5


def test_layer_norms_per_variant(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    for variant, scale in (("layer_norm_all", 1.0), ("layer_norm_last", 3.0)):
        for layer in (0, 1):
            torch.save({"latents": torch.full((4, 9), scale * (layer + 1)), "meta": None, "keys": [], "time_ns": None, "info": {}},
                       run / f"latents_{layer}_{variant}.pt")
    norms = layer_norms(run)
    assert set(norms) == {0, 1}
    assert norms[0]["layer_norm_last"] == pytest.approx(9.0) and norms[1]["layer_norm_all"] == pytest.approx(6.0)


def test_band_summary_ignores_zero_pixels_and_reports_zero_fraction():
    import numpy as np

    pixels = np.zeros((12, 100), dtype=np.int16)
    pixels[0, :50] = np.arange(1, 51)
    rows = band_summary(pixels)
    assert rows[0]["zero"] == pytest.approx(0.5) and rows[0]["min"] == 1.0 and rows[0]["mean"] == pytest.approx(25.5)
    assert rows[1]["pct"] == [] and rows[1]["zero"] == 1.0


def write_shard_run(root, ids=(1, 2), n=3, seed=0, keys_prefix="k", meta_shift=0.0, layers=(0, 2), variants=("layer_norm_last",)):
    (root / "shards").mkdir(parents=True, exist_ok=True)
    for sid in ids:
        meta = torch.arange(n * 7, dtype=torch.float32).reshape(n, 7) + sid + meta_shift
        meta[0, 3] = float("nan")
        latents = {
            v: {k: torch.sin(torch.arange(n * 4, dtype=torch.float32).reshape(n, 4) * (1.0 + seed) + k + sid) for k in layers}
            for v in variants
        }
        torch.save(
            {"latents": latents, "meta": meta, "keys": [f"{keys_prefix}{sid}_{i}" for i in range(n)],
             "time_ns": torch.arange(n) + sid, "info": {}},
            root / "shards" / f"shard_{sid:06d}.pt",
        )
    return root


def test_compare_shards_identical_all_and_selected(tmp_path):
    a, b = write_shard_run(tmp_path / "a"), write_shard_run(tmp_path / "b")
    assert compare_shards(a, b, "all", latents=True) == 0
    assert compare_shards(a, b, "2", latents=False) == 0


def test_compare_shards_only_needs_the_shard_files_not_merged_latents(tmp_path):
    a = write_shard_run(tmp_path / "a", ids=(1,))
    b = write_shard_run(tmp_path / "b", ids=(1, 2))  # the candidate may have more shards
    assert compare_shards(a, b, "all", latents=True) == 0
    assert not list(a.glob("latents_*.pt"))


def test_compare_shards_detects_each_kind_of_difference(tmp_path):
    a = write_shard_run(tmp_path / "a")
    with pytest.raises(SystemExit, match="keys"):
        compare_shards(a, write_shard_run(tmp_path / "k", keys_prefix="x"), "all", latents=False)
    with pytest.raises(SystemExit, match="meta"):
        compare_shards(a, write_shard_run(tmp_path / "m", meta_shift=0.5), "all", latents=False)
    with pytest.raises(SystemExit, match="cosine"):
        compare_shards(a, write_shard_run(tmp_path / "l", seed=1), "all", latents=True)
    with pytest.raises(SystemExit, match="missing"):
        compare_shards(a, write_shard_run(tmp_path / "s", ids=(1,)), "all", latents=False)


def test_compare_shards_latents_need_a_common_variant_and_layer(tmp_path):
    a = write_shard_run(tmp_path / "a", variants=("layer_norm_all",))
    b = write_shard_run(tmp_path / "b", variants=("layer_norm_last",))
    assert compare_shards(a, b, "all", latents=False) == 0
    with pytest.raises(SystemExit, match="common"):
        compare_shards(a, b, "all", latents=True)
