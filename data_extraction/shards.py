"""Shard download, tar index, index-addressable dataset, scratch budget, prefetch."""

import os
import shutil
import tarfile
import threading
import time
from pathlib import Path
from typing import Callable, NamedTuple, Protocol

import torch
from huggingface_hub import hf_hub_download

from data_extraction.sample import Sample, decode_pair
from data_extraction.settings import Settings

REPO_ID = "ibm-esa-geospatial/TerraMesh"
MODALITIES = ("S2L2A", "DEM")
SHARD_ESTIMATE_GB = 7.0
DOWNLOAD_ATTEMPTS = 3
MEMBER_SUFFIX = ".zarr.zip"


class ShardFiles(NamedTuple):
    root: Path
    s2: Path
    dem: Path


class DiskBudgetExceeded(RuntimeError):
    pass


class KeyMismatch(RuntimeError):
    pass


def shard_tar_name(shard_id: int) -> str:
    return f"majortom_shard_{shard_id:06d}.tar"


def _dir_bytes(path: Path) -> int:
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for name in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except FileNotFoundError:  # removed by a concurrent task
                pass
    return total


def scratch_usage_gb(settings: Settings) -> float:
    return (_dir_bytes(settings.scratch_dir) + _dir_bytes(settings.run_dir)) / 1024**3


def _download_with_retries(settings: Settings, filename: str, local_dir: Path) -> Path:
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            return Path(
                hf_hub_download(
                    repo_id=REPO_ID,
                    filename=filename,
                    repo_type="dataset",
                    revision=settings.dataset_revision,
                    local_dir=str(local_dir),
                )
            )
        except Exception:
            if attempt == DOWNLOAD_ATTEMPTS:
                raise
            time.sleep(10 * attempt)
    raise AssertionError("unreachable")


def download_shard(settings: Settings, shard_id: int) -> ShardFiles:
    root = settings.shard_scratch_dir / f"shard_{shard_id}"
    if root.exists():
        shutil.rmtree(root)
    usage = scratch_usage_gb(settings)
    if usage + SHARD_ESTIMATE_GB > settings.max_data_gb:
        raise DiskBudgetExceeded(
            f"{usage:.1f} GB in use under {settings.scratch_dir} and {settings.run_dir} "
            f"+ {SHARD_ESTIMATE_GB} GB for shard {shard_id} exceeds max_data_gb={settings.max_data_gb}"
        )
    name = shard_tar_name(shard_id)
    try:
        paths = [_download_with_retries(settings, f"train/{m}/{name}", root) for m in MODALITIES]
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return ShardFiles(root, *paths)


def release_shard(files: ShardFiles) -> None:
    shutil.rmtree(files.root, ignore_errors=True)


def build_tar_index(path: Path) -> list[tuple[str, int, int]]:
    index = []
    with tarfile.open(path, "r:") as tf:
        for member in tf:
            if not member.isfile():
                continue
            if not member.name.endswith(MEMBER_SUFFIX):
                raise ValueError(f"{path}: unexpected member {member.name!r}, expected *{MEMBER_SUFFIX}")
            index.append((member.name.removesuffix(MEMBER_SUFFIX), member.offset_data, member.size))
    return index


class ShardDatasetLike(Protocol):
    keys: list[str]

    def __len__(self) -> int: ...

    def __getitem__(self, i: int) -> Sample: ...


class ShardDataset(torch.utils.data.Dataset):
    def __init__(self, files: ShardFiles, decode=decode_pair, limit: int | None = None):
        self.files = files
        self.decode = decode
        s2_index = build_tar_index(files.s2)
        dem_index = build_tar_index(files.dem)
        s2_keys = [k for k, _, _ in s2_index]
        dem_keys = [k for k, _, _ in dem_index]
        if s2_keys != dem_keys:
            only_s2 = sorted(set(s2_keys) - set(dem_keys))[:5]
            only_dem = sorted(set(dem_keys) - set(s2_keys))[:5]
            raise KeyMismatch(
                f"S2L2A ({len(s2_keys)} members) and DEM ({len(dem_keys)} members) differ: "
                f"only in S2L2A {only_s2}, only in DEM {only_dem}, or order differs"
            )
        if len(set(s2_keys)) != len(s2_keys):
            raise KeyMismatch(f"{files.s2}: duplicate keys")
        self._s2_index = s2_index[:limit]
        self._dem_index = dem_index[:limit]
        self.keys = s2_keys[:limit]
        self._handles = None

    def __len__(self) -> int:
        return len(self.keys)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handles"] = None
        return state

    def _open(self):
        if self._handles is None or self._handles[0] != os.getpid():
            self._handles = (os.getpid(), open(self.files.s2, "rb"), open(self.files.dem, "rb"))
        return self._handles[1], self._handles[2]

    @staticmethod
    def _read(fh, offset: int, size: int) -> bytes:
        fh.seek(offset)
        data = fh.read(size)
        if len(data) != size:
            raise OSError(f"short read at offset {offset}: {len(data)} of {size} bytes")
        return data

    def __getitem__(self, i: int) -> Sample:
        if not 0 <= i < len(self.keys):
            raise IndexError(i)
        s2_fh, dem_fh = self._open()
        _, s2_off, s2_size = self._s2_index[i]
        _, dem_off, dem_size = self._dem_index[i]
        return self.decode(
            self.keys[i], self._read(s2_fh, s2_off, s2_size), self._read(dem_fh, dem_off, dem_size)
        )


class Prefetcher:
    """Downloads shards in order on one background thread, at most 1 + prefetch_ahead on disk."""

    def __init__(
        self,
        settings: Settings,
        shard_ids: list[int],
        downloader: Callable[[Settings, int], ShardFiles] = download_shard,
    ):
        self._settings = settings
        self._ids = list(shard_ids)
        self._downloader = downloader
        self._slots = threading.Semaphore(1 + settings.prefetch_ahead)
        self._ready: dict[int, ShardFiles | BaseException] = {}
        self._cond = threading.Condition()
        self._stop = False
        self._next = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        for shard_id in self._ids:
            while not self._slots.acquire(timeout=0.1):
                if self._stop:
                    return
            if self._stop:
                return
            try:
                result: ShardFiles | BaseException = self._downloader(self._settings, shard_id)
            except BaseException as exc:
                result = exc
            with self._cond:
                self._ready[shard_id] = result
                self._cond.notify_all()
            if isinstance(result, BaseException):
                return

    def get(self, shard_id: int) -> ShardFiles:
        if self._next >= len(self._ids) or shard_id != self._ids[self._next]:
            raise ValueError(f"shard {shard_id} requested out of order; expected {self._ids[self._next:][:1]}")
        if self._next > 0:
            self._slots.release()  # the caller released the previous shard before asking for this one
        with self._cond:
            self._cond.wait_for(lambda: shard_id in self._ready)
            result = self._ready.pop(shard_id)
        self._next += 1
        if isinstance(result, BaseException):
            raise result
        return result

    def close(self) -> None:
        self._stop = True
        self._thread.join()
        with self._cond:
            leftovers = [r for r in self._ready.values() if isinstance(r, ShardFiles)]
            self._ready.clear()
        for files in leftovers:
            release_shard(files)
