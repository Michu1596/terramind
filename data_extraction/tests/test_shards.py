import io
import pickle
import tarfile
import threading
from pathlib import Path

import pytest

from data_extraction import shards
from data_extraction.shards import (
    DiskBudgetExceeded,
    KeyMismatch,
    Prefetcher,
    ShardDataset,
    ShardFiles,
    build_tar_index,
    download_shard,
    release_shard,
    scratch_usage_gb,
    shard_tar_name,
)

S2_NAME = "train/S2L2A/majortom_shard_000001.tar"
DEM_NAME = "train/DEM/majortom_shard_000001.tar"


def write_tar(path: Path, members: dict[str, bytes]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


def make_files(tmp_path: Path, s2_keys, dem_keys=None) -> ShardFiles:
    dem_keys = s2_keys if dem_keys is None else dem_keys
    s2 = write_tar(tmp_path / "s2.tar", {f"{k}.zarr.zip": f"s2-{k}".encode() * 7 for k in s2_keys})
    dem = write_tar(tmp_path / "dem.tar", {f"{k}.zarr.zip": f"dem-{k}".encode() * 3 for k in dem_keys})
    return ShardFiles(tmp_path, s2, dem)


KEYS = ["k0", "k1", "k3", "k4", "k9"]


def test_shard_tar_name():
    assert shard_tar_name(1) == "majortom_shard_000001.tar"


def test_index_and_getitem(tmp_path):
    files = make_files(tmp_path, KEYS)
    index = build_tar_index(files.s2)
    assert [k for k, _, _ in index] == KEYS
    with open(files.s2, "rb") as f:
        for key, offset, size in index:
            f.seek(offset)
            assert f.read(size) == f"s2-{key}".encode() * 7

    ds = ShardDataset(files, decode=lambda key, s2, dem: (key, s2, dem))
    assert len(ds) == 5
    assert ds.keys == KEYS
    assert ds[2] == ("k3", b"s2-k3" * 7, b"dem-k3" * 3)


def test_unexpected_member_raises(tmp_path):
    path = write_tar(tmp_path / "bad.tar", {"k0.zarr.zip": b"a", "notes.txt": b"b"})
    with pytest.raises(ValueError, match="notes.txt"):
        build_tar_index(path)


def test_key_mismatch_raises(tmp_path):
    with pytest.raises(KeyMismatch):
        ShardDataset(make_files(tmp_path / "a", ["a", "b", "c"], ["a", "b", "x"]))
    with pytest.raises(KeyMismatch):
        ShardDataset(make_files(tmp_path / "b", ["a", "b", "c"], ["a", "b"]))
    with pytest.raises(KeyMismatch):
        ShardDataset(make_files(tmp_path / "c", ["a", "b", "c"], ["a", "c", "b"]))


def test_limit(tmp_path):
    ds = ShardDataset(make_files(tmp_path, KEYS), decode=lambda *a: a, limit=3)
    assert len(ds) == 3
    assert ds.keys == KEYS[:3]
    with pytest.raises(IndexError):
        ds[3]


def _decode_key(key, s2, dem):
    return key


def test_dataset_survives_pickle_for_workers(tmp_path):
    ds = ShardDataset(make_files(tmp_path, KEYS), decode=_decode_key)
    assert ds[0] == "k0"  # opens file handles
    clone = pickle.loads(pickle.dumps(ds))
    assert clone[4] == "k9"


class FakeHub:
    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on

    def __call__(self, **kw):
        self.calls.append(kw)
        if kw["filename"] == self.fail_on:
            raise ConnectionError("boom")
        path = Path(kw["local_dir"]) / kw["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 10)
        return str(path)


@pytest.fixture
def hub(monkeypatch):
    fake = FakeHub()
    monkeypatch.setattr(shards, "hf_hub_download", fake)
    monkeypatch.setattr(shards.time, "sleep", lambda s: None)
    return fake


def test_download_uses_exact_paths_and_revision(hub, make_settings):
    s = make_settings()
    files = download_shard(s, 1)
    assert [c["filename"] for c in hub.calls] == [S2_NAME, DEM_NAME]
    assert all(c["revision"] == s.dataset_revision for c in hub.calls)
    assert all(c["repo_type"] == "dataset" for c in hub.calls)
    assert all(c["repo_id"] == "ibm-esa-geospatial/TerraMesh" for c in hub.calls)
    assert all(Path(c["local_dir"]) == s.shard_scratch_dir / "shard_1" for c in hub.calls)
    assert files.root == s.shard_scratch_dir / "shard_1"
    assert files.s2 == files.root / S2_NAME and files.dem == files.root / DEM_NAME


def test_download_failure_never_falls_back(hub, make_settings):
    hub.fail_on = S2_NAME
    s = make_settings()
    with pytest.raises(ConnectionError):
        download_shard(s, 1)
    assert [c["filename"] for c in hub.calls] == [S2_NAME] * 3
    assert not (s.shard_scratch_dir / "shard_1").exists()


def test_budget_refuses_download(hub, make_settings):
    s = make_settings(max_data_gb=0.001)
    other = s.scratch_dir / "shard_9" / "kept.tar"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"1")
    with pytest.raises(DiskBudgetExceeded):
        download_shard(s, 1)
    assert hub.calls == []
    assert other.exists()


def test_stale_own_dir_cleared(hub, make_settings):
    s = make_settings()
    stale = s.shard_scratch_dir / "shard_3" / "old.tar"
    kept = s.shard_scratch_dir / "shard_4" / "keep.tar"
    for p in (stale, kept):
        p.parent.mkdir(parents=True)
        p.write_bytes(b"1")
    download_shard(s, 3)
    assert not stale.exists()
    assert kept.exists()


def test_scratch_usage_counts_scratch_and_run_dir(make_settings):
    s = make_settings()
    assert scratch_usage_gb(s) == 0.0
    for d in (s.scratch_dir, s.run_dir):
        d.mkdir(parents=True)
        (d / "f.bin").write_bytes(b"0" * 1024**2)
    assert scratch_usage_gb(s) == pytest.approx(2 / 1024)


def test_release_shard(tmp_path):
    root = tmp_path / "shard_1"
    (root / "train").mkdir(parents=True)
    release_shard(ShardFiles(root, root / "a", root / "b"))
    assert not root.exists()


def fake_downloader(log, gates=None):
    def download(settings, shard_id):
        log.append(("start", shard_id))
        if gates and shard_id in gates:
            assert gates[shard_id].wait(timeout=10)
        root = settings.shard_scratch_dir / f"shard_{shard_id}"
        root.mkdir(parents=True, exist_ok=True)
        log.append(("done", shard_id))
        return ShardFiles(root, root / "s2.tar", root / "dem.tar")

    return download


def test_prefetcher_order_and_overlap(make_settings):
    s = make_settings(prefetch_ahead=1)
    log = []
    gate2 = threading.Event()
    pf = Prefetcher(s, [1, 2, 3], downloader=fake_downloader(log, {2: gate2}))
    try:
        first = pf.get(1)
        assert first.root.name == "shard_1"
        # shard 2 download is running while the caller still holds shard 1
        for _ in range(500):
            if ("start", 2) in log:
                break
            threading.Event().wait(0.01)
        assert ("start", 2) in log and ("done", 2) not in log
        gate2.set()
        release_shard(first)
        assert pf.get(2).root.name == "shard_2"
        assert pf.get(3).root.name == "shard_3"
    finally:
        pf.close()


def test_prefetcher_bounds_shards_on_disk(make_settings):
    s = make_settings(prefetch_ahead=1)
    log = []
    pf = Prefetcher(s, [1, 2, 3, 4], downloader=fake_downloader(log))
    try:
        pf.get(1)
        threading.Event().wait(0.3)
        assert [e for e in log if e[0] == "start"] == [("start", 1), ("start", 2)]
    finally:
        pf.close()


def test_prefetcher_rejects_out_of_order_get(make_settings):
    pf = Prefetcher(make_settings(prefetch_ahead=1), [1, 2], downloader=fake_downloader([]))
    try:
        with pytest.raises(ValueError, match="order"):
            pf.get(2)
    finally:
        pf.close()


def test_prefetcher_propagates_download_error(make_settings):
    def failing(settings, shard_id):
        raise ConnectionError("boom")

    pf = Prefetcher(make_settings(prefetch_ahead=1), [1, 2], downloader=failing)
    try:
        with pytest.raises(ConnectionError):
            pf.get(1)
    finally:
        pf.close()


def test_prefetcher_close_removes_unclaimed_shards(make_settings):
    s = make_settings(prefetch_ahead=1)
    log = []
    pf = Prefetcher(s, [1, 2, 3], downloader=fake_downloader(log))
    pf.get(1)
    threading.Event().wait(0.3)  # shard 2 is downloaded but never claimed
    pf.close()
    assert not (s.shard_scratch_dir / "shard_2").exists()


def test_runs_do_not_touch_each_others_scratch(hub, make_settings):
    run_a = make_settings(run_name="run_a")
    run_b = make_settings(run_name="run_b")
    files_a = download_shard(run_a, 1)
    files_b = download_shard(run_b, 1)  # same shard id, same scratch_dir, other run
    assert files_a.root != files_b.root and files_a.s2.exists()
    release_shard(files_b)
    assert files_a.s2.exists()
