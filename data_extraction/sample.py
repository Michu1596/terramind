"""Decode one S2L2A + DEM sample pair into an image tensor and the 7 meta values."""

import io
import math
import zipfile
import zipfile
from datetime import datetime
from typing import TypedDict

import numpy as np
import torch
import xarray as xr

META_COLUMNS = ("lat", "lon", "cloud", "mean_elev", "std_elev", "range_elev", "season_angle")
CLOUD_CLASSES = (3, 4, 5)  # thin cloud, thick cloud, shadow
CLOUD_DEFINITION = (
    "fraction of the full 264x264 cloud_mask in classes 3 (thin cloud), 4 (thick cloud), "
    "5 (shadow); class 6 (no data) counts in the denominator"
)
IMAGE_SHAPE = (12, 264, 264)


class Sample(TypedDict):
    image: torch.Tensor  # int16 (12, 264, 264), raw DN
    meta: torch.Tensor  # float32 (7,), order of META_COLUMNS
    time_ns: torch.Tensor  # int64 ()
    key: str


def season_angle(timestamp: str) -> float:
    dt = datetime.fromisoformat(timestamp.split(".")[0])
    days_in_year = 366 if (dt.year % 4 == 0 and dt.year % 100 != 0) or dt.year % 400 == 0 else 365
    return ((dt.timetuple().tm_yday - 1) / days_in_year) * 2 * math.pi


def cloud_fraction(mask: np.ndarray) -> float:
    return float(np.isin(mask, CLOUD_CLASSES).mean())


def dem_stats(dem: np.ndarray) -> tuple[float, float, float]:
    d = np.asarray(dem, dtype=np.float64)
    return float(d.mean()), float(d.std(ddof=1)), float(d.max() - d.min())


def _open_zarr_zip(data: bytes, read):
    # zarr 2.18 ZipStore only takes a path, so the zip members become an in-memory dict store.
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        store = {n: zf.read(n) for n in zf.namelist() if not n.endswith("/")}
    ds = xr.open_zarr(store, consolidated=False)
    try:
        return read(ds)
    finally:
        ds.close()


def _read_s2(ds: xr.Dataset) -> dict:
    return {
        "bands": ds["bands"].isel(time=0).values,
        "cloud_mask": ds["cloud_mask"].isel(time=0).values,
        "lat": float(ds["center_lat"].values),
        "lon": float(ds["center_lon"].values),
        "time": ds["time"].isel(time=0).values,
    }


def _read_dem(ds: xr.Dataset) -> np.ndarray:
    return ds["bands"].isel(time=0).values


def decode_pair(key: str, s2_bytes: bytes, dem_bytes: bytes) -> Sample:
    s2 = _open_zarr_zip(s2_bytes, _read_s2)
    dem = _open_zarr_zip(dem_bytes, _read_dem)

    bands = s2["bands"]
    if bands.dtype != np.int16:
        raise ValueError(f"{key}: expected int16 bands (raw DN), got {bands.dtype}")
    if bands.shape != IMAGE_SHAPE:
        raise ValueError(f"{key}: expected bands shape {IMAGE_SHAPE}, got {bands.shape}")
    if s2["cloud_mask"].shape != IMAGE_SHAPE[1:] or dem.shape[-2:] != IMAGE_SHAPE[1:]:
        raise ValueError(
            f"{key}: cloud_mask {s2['cloud_mask'].shape} / DEM {dem.shape} are not 264x264"
        )

    time = s2["time"].astype("datetime64[ns]")
    mean_e, std_e, range_e = dem_stats(dem)
    meta = [
        s2["lat"],
        s2["lon"],
        cloud_fraction(s2["cloud_mask"]),
        mean_e,
        std_e,
        range_e,
        season_angle(str(time)),
    ]
    return Sample(
        image=torch.from_numpy(np.ascontiguousarray(bands)),
        meta=torch.tensor(meta, dtype=torch.float32),
        time_ns=torch.tensor(int(time.astype("int64")), dtype=torch.int64),
        key=key,
    )
