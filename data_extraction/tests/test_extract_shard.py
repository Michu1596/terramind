import pytest
import torch

from data_extraction import extract_shard
from data_extraction.extract_shard import (
    ConfigMismatch,
    NonFiniteLatents,
    ResumeMismatch,
    process_shard,
)
from data_extraction.layout import chunk_file, shard_file
from data_extraction.sample import META_COLUMNS

N = 25
DIM = 6
POISON = 7


class FakeDataset:
    def __init__(self, n=N, keys=None, poison=None):
        self.n = n
        self.keys = keys or [f"k{i:03d}" for i in range(n)]
        self.poison = poison
        self.touched = 0

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        self.touched += 1
        g = torch.Generator().manual_seed(i)
        image = (torch.randn(12, 8, 8, generator=g) * 1000).to(torch.int16)
        if i == self.poison:
            image[0, 0, 0] = 30000
        meta = torch.tensor([i, -i, 0.5, 100.0 + i, 1.0, 2.0, 0.1 * i], dtype=torch.float32)
        return {
            "image": image,
            "meta": meta,
            "time_ns": torch.tensor(1_000_000_000 * i, dtype=torch.int64),
            "key": self.keys[i],
        }


class FakeEncoder:
    dim = DIM
    depth = 12
    device = "cpu"

    def __init__(self, fail_on_call=None, scale=1000.0):
        self.calls = 0
        self.fail_on_call = fail_on_call
        self.scale = scale

    def preprocess(self, dn):
        return dn.float() / self.scale

    def taps(self, x, layers, variants):
        self.calls += 1
        if self.fail_on_call == self.calls:
            raise RuntimeError("encoder killed")
        base = x[:, 0, 0, 0]
        out = {}
        for vi, v in enumerate(variants):
            out[v] = {}
            for k in layers:
                t = (base * (k + 1) + vi).unsqueeze(1).repeat(1, DIM)
                if (base > 20).any():
                    t = torch.where((base > 20).unsqueeze(1), torch.full_like(t, float("nan")), t)
                out[v][k] = t
        return out


@pytest.fixture(autouse=True)
def _fresh_input_check(monkeypatch):
    monkeypatch.setattr(extract_shard, "_input_checked", False)


@pytest.fixture
def settings(make_settings, monkeypatch):
    s = make_settings(model_size="tiny", tap_layers=[0, 6, 12], batch_size=4, num_workers=0, chunk_size=10)
    monkeypatch.setenv("HF_HOME", str(s.hf_home))
    return s


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def test_full_run_shapes_and_order(settings):
    path = process_shard(settings, 1, FakeDataset(), FakeEncoder())
    assert path == shard_file(settings.run_dir, 1)
    data = load(path)
    assert data["keys"] == [f"k{i:03d}" for i in range(N)]
    assert data["meta"].shape == (N, 7)
    assert data["meta"][:, 0].tolist() == list(range(N))
    assert data["time_ns"].dtype == torch.int64 and data["time_ns"][3] == 3_000_000_000
    assert set(data["latents"]) == {"layer_norm_all", "layer_norm_last"}
    for variant in data["latents"].values():
        assert set(variant) == {0, 6, 12}
        assert all(t.shape == (N, DIM) and t.dtype == torch.float32 for t in variant.values())
    assert not any(settings.run_dir.joinpath("chunks").glob("*"))
    info = data["info"]
    assert info["fingerprint"]["taps"] == [0, 6, 12]
    assert info["meta_columns"] == list(META_COLUMNS)
    assert "cloud_mask" in info["cloud_definition"]
    assert info["shard_id"] == 1


def test_resume_skips_finished_chunks(settings, make_settings, tmp_path):
    clean = make_settings(
        model_size="tiny", tap_layers=[0, 6, 12], batch_size=4, num_workers=0, chunk_size=10,
        output_root=tmp_path / "clean",
    )
    reference = load(process_shard(clean, 1, FakeDataset(), FakeEncoder()))

    with pytest.raises(RuntimeError, match="killed"):
        process_shard(settings, 1, FakeDataset(), FakeEncoder(fail_on_call=7))  # first batch of chunk 2
    assert chunk_file(settings.run_dir, 1, 0).exists() and chunk_file(settings.run_dir, 1, 1).exists()
    assert not chunk_file(settings.run_dir, 1, 2).exists()
    assert not shard_file(settings.run_dir, 1).exists()

    encoder = FakeEncoder()
    process_shard(settings, 1, FakeDataset(), encoder)
    assert encoder.calls == 2  # only the 5 rows of chunk 2 (batches of 4 and 1)
    resumed = load(shard_file(settings.run_dir, 1))
    assert resumed["keys"] == reference["keys"]
    assert torch.equal(resumed["meta"], reference["meta"])
    for v in reference["latents"]:
        for k in reference["latents"][v]:
            assert torch.equal(resumed["latents"][v][k], reference["latents"][v][k])
    assert not any(settings.run_dir.joinpath("chunks").glob("*"))


def test_resume_key_mismatch_raises(settings):
    with pytest.raises(RuntimeError, match="killed"):
        process_shard(settings, 1, FakeDataset(), FakeEncoder(fail_on_call=7))
    reordered = FakeDataset(keys=[f"x{i:03d}" for i in range(N)])
    with pytest.raises(ResumeMismatch):
        process_shard(settings, 1, reordered, FakeEncoder())


def test_resume_config_mismatch_raises(settings, make_settings):
    with pytest.raises(RuntimeError, match="killed"):
        process_shard(settings, 1, FakeDataset(), FakeEncoder(fail_on_call=7))
    other = make_settings(
        model_size="tiny", tap_layers=[0, 12], batch_size=4, num_workers=0, chunk_size=10,
        output_root=settings.output_root,
    )
    with pytest.raises(ConfigMismatch):
        process_shard(other, 1, FakeDataset(), FakeEncoder())


def test_existing_shard_is_noop(settings):
    path = process_shard(settings, 1, FakeDataset(), FakeEncoder())
    before = path.stat().st_mtime_ns
    dataset, encoder = FakeDataset(), FakeEncoder()
    assert process_shard(settings, 1, dataset, encoder) == path
    assert dataset.touched == 0 and encoder.calls == 0
    assert path.stat().st_mtime_ns == before


def test_config_mismatch_raises(settings, make_settings):
    process_shard(settings, 1, FakeDataset(), FakeEncoder())
    other = make_settings(
        model_size="tiny", tap_layers=[0, 12], batch_size=4, num_workers=0, chunk_size=10,
        output_root=settings.output_root,
    )
    with pytest.raises(ConfigMismatch):
        process_shard(other, 1, FakeDataset(), FakeEncoder())


def test_nonfinite_latents_raise(settings):
    with pytest.raises(NonFiniteLatents, match=f"k{POISON:03d}"):
        process_shard(settings, 1, FakeDataset(poison=POISON), FakeEncoder())
    assert not shard_file(settings.run_dir, 1).exists()


def test_stale_tmp_is_not_done(settings):
    path = shard_file(settings.run_dir, 1)
    path.parent.mkdir(parents=True)
    (path.parent / (path.name + ".tmp")).write_bytes(b"torn write")
    process_shard(settings, 1, FakeDataset(), FakeEncoder())
    assert load(path)["meta"].shape == (N, 7)
    assert not (path.parent / (path.name + ".tmp")).exists()


def test_no_chunking_writes_shard_directly(settings, monkeypatch):
    settings.chunk_size = None
    saved = []
    real = extract_shard.save_atomic
    monkeypatch.setattr(extract_shard, "save_atomic", lambda obj, path: (saved.append(path), real(obj, path))[1])
    process_shard(settings, 1, FakeDataset(), FakeEncoder())
    assert saved == [shard_file(settings.run_dir, 1)]


def test_input_sanity_checked_on_first_batch(settings):
    with pytest.raises(ValueError, match="mis-scaled"):
        process_shard(settings, 1, FakeDataset(), FakeEncoder(scale=1e6))


def test_main_skips_finished_shard_without_download(settings, monkeypatch):
    process_shard(settings, 1, FakeDataset(), FakeEncoder())
    settings.num_shards = 1

    def forbidden(*a, **k):
        raise AssertionError("must not be called for a finished shard")

    monkeypatch.setattr(extract_shard, "load_settings", lambda: settings)
    monkeypatch.setattr(extract_shard, "download_shard", forbidden)
    monkeypatch.setattr(extract_shard, "Encoder", forbidden)
    assert extract_shard.main(["--shards", "1"]) == 0


def test_main_processes_and_releases_shard(settings, monkeypatch, tmp_path):
    settings.num_shards = 1
    released = []
    scratch_root = tmp_path / "shard_1"
    scratch_root.mkdir()
    files = extract_shard.ShardFiles(scratch_root, scratch_root / "s2", scratch_root / "dem")
    monkeypatch.setattr(extract_shard, "load_settings", lambda: settings)
    monkeypatch.setattr(extract_shard, "download_shard", lambda s, i: files)
    monkeypatch.setattr(extract_shard, "ShardDataset", lambda f, limit=None: FakeDataset())
    monkeypatch.setattr(extract_shard, "Encoder", lambda size, device: FakeEncoder())
    monkeypatch.setattr(extract_shard, "release_shard", lambda f: released.append(f))
    assert extract_shard.main(["--shards", "1"]) == 0
    assert shard_file(settings.run_dir, 1).exists()
    assert released == [files]


def test_main_rejects_shard_outside_run(settings, monkeypatch):
    monkeypatch.setattr(extract_shard, "load_settings", lambda: settings)
    with pytest.raises(SystemExit):
        extract_shard.main(["--shards", "42"])


def test_main_rejects_hf_home_mismatch(settings, monkeypatch):
    monkeypatch.setenv("HF_HOME", "/somewhere/else")
    monkeypatch.setattr(extract_shard, "load_settings", lambda: settings)
    with pytest.raises(RuntimeError, match="HF_HOME"):
        extract_shard.main(["--shards", "1"])


def test_sigterm_becomes_systemexit_so_finally_blocks_run():
    import os
    import signal
    import time

    previous = signal.getsignal(signal.SIGTERM)
    extract_shard.install_sigterm_handler()
    try:
        with pytest.raises(SystemExit):
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(2)
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_loader_does_not_pin_memory(settings, monkeypatch):
    """cudaHostAlloc fails on some nodes (asusgpu2: 'OS call failed'); unpinned copies cost ~9 ms per batch."""
    seen = []
    real = extract_shard.DataLoader

    def spy(*args, **kwargs):
        seen.append(kwargs.get("pin_memory", False))
        return real(*args, **kwargs)

    monkeypatch.setattr(extract_shard, "DataLoader", spy)
    encoder = FakeEncoder()
    encoder.device = "cuda"
    process_shard(settings, 1, FakeDataset(), encoder)
    assert seen and not any(seen)


def test_limit_is_part_of_the_fingerprint(make_settings):
    """A smoke run with limit=5 must not count as a finished full shard of the same run directory."""
    common = dict(model_size="tiny", tap_layers=[0], batch_size=4, num_workers=0, run_name="shared")
    smoke = make_settings(limit=5, **common)
    process_shard(smoke, 1, FakeDataset(n=5), FakeEncoder())
    full = make_settings(**common)
    with pytest.raises(ConfigMismatch):
        process_shard(full, 1, FakeDataset(), FakeEncoder())


def test_shard_file_without_limit_key_counts_as_a_full_run(make_settings):
    """Shard files written before `limit` joined the fingerprint were all full runs."""
    s = make_settings(model_size="tiny", tap_layers=[0], batch_size=4, num_workers=0)
    path = process_shard(s, 1, FakeDataset(), FakeEncoder())
    data = load(path)
    del data["info"]["fingerprint"]["limit"]
    torch.save(data, path)
    dataset = FakeDataset()
    assert process_shard(s, 1, dataset, FakeEncoder()) == path
    assert dataset.touched == 0
    assert extract_shard.shard_is_done(s, 1)
