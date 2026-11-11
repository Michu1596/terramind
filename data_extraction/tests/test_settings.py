import pytest
import torch
from pydantic import ValidationError

from data_extraction.layout import chunk_file, latent_filename, save_atomic, shard_file


def test_defaults(make_settings, tmp_path):
    s = make_settings()
    assert s.dim == 768
    assert s.depth == 12
    assert s.taps == [0, 2, 4, 6, 8, 10, 12]
    assert s.shard_ids == list(range(1, 10))
    assert s.run_dir == tmp_path / "out" / "base" / "majortom_1-9"


def test_large_taps(make_settings):
    s = make_settings(model_size="large")
    assert len(s.taps) == 13
    assert s.taps[-1] == 24
    assert s.dim == 1024


def test_tap_beyond_depth_rejected(make_settings):
    with pytest.raises(ValidationError, match="depth 12"):
        make_settings(tap_layers=[0, 24])


def test_taps_sorted_deduplicated(make_settings):
    assert make_settings(tap_layers=[6, 0, 6]).taps == [0, 6]


def test_unknown_variant_rejected(make_settings):
    with pytest.raises(ValidationError, match="bogus"):
        make_settings(variants=["bogus"])


def test_env_comma_lists(make_settings, monkeypatch):
    monkeypatch.setenv("TM_TAP_LAYERS", "0,6,12")
    monkeypatch.setenv("TM_VARIANTS", "layer_norm_last")
    s = make_settings()
    assert s.taps == [0, 6, 12]
    assert s.variants == ["layer_norm_last"]


def test_limit_in_run_name(make_settings):
    assert make_settings(limit=64).run_name == "majortom_1-9_limit64"


def test_shard_range(make_settings):
    s = make_settings(first_shard=3, num_shards=2)
    assert s.shard_ids == [3, 4]
    assert s.run_name == "majortom_3-4"


def test_latent_filename():
    assert latent_filename(8, "layer_norm_all") == "latents_8_layer_norm_all.pt"


def test_shard_and_chunk_paths(tmp_path):
    assert shard_file(tmp_path, 1) == tmp_path / "shards" / "shard_000001.pt"
    assert chunk_file(tmp_path, 1, 3) == tmp_path / "chunks" / "shard_000001_c0003.pt"


def test_save_atomic(tmp_path):
    path = tmp_path / "sub" / "x.pt"
    path.parent.mkdir()
    (tmp_path / "sub" / "x.pt.tmp").write_bytes(b"garbage from a killed writer")
    obj = {"latents": torch.arange(6.0).reshape(2, 3), "keys": ["a", "b"]}
    save_atomic(obj, path)
    loaded = torch.load(path, map_location="cpu")
    assert torch.equal(loaded["latents"], obj["latents"])
    assert loaded["keys"] == ["a", "b"]
    assert not (tmp_path / "sub" / "x.pt.tmp").exists()


def test_package_import_sets_hf_home_before_hub_import():
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k not in ("HF_HOME", "TM_HF_HOME")}
    out = subprocess.run(
        [sys.executable, "-c", "import data_extraction, os; print(os.environ['HF_HOME'])"],
        env=env, capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert out == "/home/mn448378/data/terramind/hf"
