import json
import warnings

import pytest
import torch

from data_extraction.extract_shard import ConfigMismatch, NonFiniteLatents, fingerprint
from data_extraction.layout import latent_filename, save_atomic, shard_file
from data_extraction.merge import DuplicateKeys, MissingShards, merge_run
from data_extraction.sample import CLOUD_DEFINITION, META_COLUMNS

ROWS = [7, 7, 4]
DIM = 5
VARIANTS = ["layer_norm_all", "layer_norm_last"]


@pytest.fixture
def settings(make_settings):
    return make_settings(model_size="tiny", tap_layers=[0, 12], first_shard=1, num_shards=3)


def write_shard(settings, shard_id, start, n, fp=None, nan_latent=False, nan_meta=False, keys=None):
    rows = torch.arange(start, start + n, dtype=torch.float32)
    meta = torch.zeros(n, 7)
    meta[:, 0] = rows
    if nan_meta:
        meta[0, 3] = float("nan")
    latents = {}
    for vi, v in enumerate(VARIANTS):
        latents[v] = {k: rows[:, None].repeat(1, DIM) + 1000 * k + 100 * vi for k in (0, 12)}
    if nan_latent:
        latents["layer_norm_all"][12][1, 2] = float("nan")
    obj = {
        "latents": latents,
        "meta": meta,
        "keys": keys or [f"s{shard_id}_{i}" for i in range(n)],
        "time_ns": (rows * 10).to(torch.int64),
        "info": {
            "fingerprint": fp or fingerprint(settings),
            "shard_id": shard_id,
            "meta_columns": list(META_COLUMNS),
            "cloud_definition": CLOUD_DEFINITION,
            "torch": "2.14.1+cu126",
            "terratorch": "1.2.14",
        },
    }
    save_atomic(obj, shard_file(settings.run_dir, shard_id))


@pytest.fixture
def shards(settings):
    start = 0
    for sid, n in zip((1, 2, 3), ROWS):
        write_shard(settings, sid, start, n)
        start += n
    return settings


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def test_merge_order_and_shapes(shards):
    paths = merge_run(shards)
    expected = [latent_filename(k, v) for v in VARIANTS for k in (0, 12)]
    assert sorted(p.name for p in paths) == sorted(expected)
    assert all(p.parent == shards.run_dir for p in paths)
    data = load(shards.run_dir / latent_filename(12, "layer_norm_last"))
    assert data["latents"].shape == (18, DIM)
    assert data["latents"][:, 0].tolist() == [float(i) + 12000 + 100 for i in range(18)]
    assert data["meta"].shape == (18, 7)
    assert data["meta"][:, 0].tolist() == [float(i) for i in range(18)]
    assert data["keys"][0] == "s1_0" and data["keys"][7] == "s2_0" and data["keys"][14] == "s3_0"
    assert data["time_ns"].dtype == torch.int64 and data["time_ns"][17] == 170


def test_info_contents(shards):
    merge_run(shards)
    info = load(shards.run_dir / latent_filename(0, "layer_norm_all"))["info"]
    assert info["model_size"] == "tiny"
    assert info["variant"] == "layer_norm_all" and info["layer"] == 0
    assert info["dataset_revision"] == shards.dataset_revision
    assert info["torch"] == "2.14.1+cu126" and info["terratorch"] == "1.2.14"
    assert info["shards"] == [1, 2, 3]
    assert info["meta_columns"] == list(META_COLUMNS)
    assert info["cloud_definition"] == CLOUD_DEFINITION


def test_missing_shard_raises(shards):
    shard_file(shards.run_dir, 2).unlink()
    with pytest.raises(MissingShards, match=r"\[2\]"):
        merge_run(shards)


def test_duplicate_keys_raise(settings):
    write_shard(settings, 1, 0, 7)
    write_shard(settings, 2, 7, 7, keys=[f"s1_{i}" for i in range(7)])
    write_shard(settings, 3, 14, 4)
    with pytest.raises(DuplicateKeys, match="s1_0"):
        merge_run(settings)


def test_fingerprint_mix_raises(settings):
    write_shard(settings, 1, 0, 7)
    write_shard(settings, 2, 7, 7, fp={**fingerprint(settings), "taps": [0, 6, 12]})
    write_shard(settings, 3, 14, 4)
    with pytest.raises(ConfigMismatch):
        merge_run(settings)


def test_nan_latent_raises(settings):
    write_shard(settings, 1, 0, 7)
    write_shard(settings, 2, 7, 7, nan_latent=True)
    write_shard(settings, 3, 14, 4)
    with pytest.raises(NonFiniteLatents):
        merge_run(settings)


def test_nan_meta_warns(settings):
    write_shard(settings, 1, 0, 7, nan_meta=True)
    write_shard(settings, 2, 7, 7)
    write_shard(settings, 3, 14, 4)
    with pytest.warns(UserWarning, match="mean_elev"):
        merge_run(settings)
    assert load(settings.run_dir / latent_filename(0, "layer_norm_all"))["meta"].shape == (18, 7)


def test_purge_scratch(shards):
    for name in ("shard_1", "shard_2", "keep_me"):
        d = shards.shard_scratch_dir / name
        d.mkdir(parents=True)
        (d / "f").write_bytes(b"1")
    (shards.shard_scratch_dir / "shard_loose_file").write_bytes(b"1")
    merge_run(shards, purge_scratch=True)
    assert not (shards.shard_scratch_dir / "shard_1").exists()
    assert not (shards.shard_scratch_dir / "shard_2").exists()
    assert (shards.shard_scratch_dir / "keep_me").exists()
    assert (shards.shard_scratch_dir / "shard_loose_file").exists()


def test_purge_scratch_skipped_when_merge_fails(shards):
    d = shards.shard_scratch_dir / "shard_1"
    d.mkdir(parents=True)
    shard_file(shards.run_dir, 3).unlink()
    with pytest.raises(MissingShards):
        merge_run(shards, purge_scratch=True)
    assert d.exists()


def test_purge_scratch_tolerates_missing_scratch_dir(shards):
    assert not shards.shard_scratch_dir.exists()
    merge_run(shards, purge_scratch=True)


def test_manifest_written(shards):
    merge_run(shards)
    manifest = json.loads((shards.run_dir / "manifest.json").read_text())
    assert manifest["shards"] == {"1": 7, "2": 7, "3": 4}
    assert manifest["total_rows"] == 18
    assert sorted(manifest["files"]) == sorted(
        latent_filename(k, v) for v in VARIANTS for k in (0, 12)
    )
    assert manifest["settings"]["model_size"] == "tiny"
    assert "torch" in manifest["versions"] and "terratorch" in manifest["versions"]


def test_no_warning_for_clean_meta(shards):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        merge_run(shards)


def test_purge_scratch_leaves_other_runs_alone(shards, make_settings):
    other = make_settings(model_size="tiny", run_name="some_other_run")
    foreign = other.shard_scratch_dir / "shard_1"
    foreign.mkdir(parents=True)
    own = shards.shard_scratch_dir / "shard_1"
    own.mkdir(parents=True)
    merge_run(shards, purge_scratch=True)
    assert not own.exists() and foreign.exists()
