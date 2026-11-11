import io
import math
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
from zarr.storage import ZipStore

from data_extraction.sample import (
    META_COLUMNS,
    cloud_fraction,
    decode_pair,
    dem_stats,
    season_angle,
)
from data_extraction.settings import TERRAMESH_REVISION

TIME = "2021-03-01T10:20:30.123456789"


def zarr_zip_bytes(ds: xr.Dataset) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "x.zarr.zip"
        store = ZipStore(str(path), mode="w")
        ds.to_zarr(store, consolidated=False)
        store.close()
        return path.read_bytes()


def s2_dataset(bands, mask, time=TIME, lat=38.5666, lon=111.5139) -> xr.Dataset:
    return xr.Dataset(
        {
            "bands": (("time", "band", "y", "x"), bands[None]),
            "cloud_mask": (("time", "y", "x"), mask[None]),
            "center_lat": ((), np.float64(lat)),
            "center_lon": ((), np.float64(lon)),
        },
        coords={"time": np.array([np.datetime64(time, "ns")])},
    )


def dem_dataset(dem) -> xr.Dataset:
    return xr.Dataset(
        {"bands": (("time", "band", "y", "x"), dem[None, None].astype("float32"))},
        coords={"time": np.array([np.datetime64(0, "ns")])},
    )


def test_season_angle():
    assert season_angle("2021-01-01T00:00:00.000000000") == 0.0
    assert season_angle("2021-12-31T00:00:00.000000000") == pytest.approx(2 * math.pi * 364 / 365)
    assert season_angle("2020-12-31T00:00:00.000000000") == pytest.approx(2 * math.pi * 365 / 366)


def test_cloud_fraction():
    assert cloud_fraction(np.array([[3, 5], [6, 0]], dtype=np.uint8)) == 0.5
    assert cloud_fraction(np.full((2, 2), 4, dtype=np.uint8)) == 1.0
    assert cloud_fraction(np.zeros((2, 2), dtype=np.uint8)) == 0.0
    assert cloud_fraction(np.full((2, 2), 6, dtype=np.uint8)) == 0.0


def test_dem_stats():
    dem = np.array([[1.0, 2.0], [3.0, 6.0]])
    mean, std, rng = dem_stats(dem)
    assert mean == pytest.approx(3.0)
    assert std == pytest.approx(np.std(dem, ddof=1))
    assert rng == pytest.approx(5.0)
    assert dem_stats(np.full((4, 4), 7.0))[1] == 0.0


def test_dem_stats_nan_propagates():
    dem = np.ones((4, 4))
    dem[0, 0] = np.nan
    assert all(math.isnan(v) for v in dem_stats(dem))


def _synthetic_pair(seed=0):
    rng = np.random.default_rng(seed)
    bands = rng.integers(-999, 12000, size=(12, 264, 264), dtype=np.int16)
    mask = np.zeros((264, 264), dtype=np.uint8)
    mask[:66] = 4  # a quarter of the rows is thick cloud
    dem = rng.normal(500, 50, size=(264, 264))
    return bands, mask, dem


def test_decode_pair_synthetic():
    bands, mask, dem = _synthetic_pair()
    sample = decode_pair(
        "key0", zarr_zip_bytes(s2_dataset(bands, mask)), zarr_zip_bytes(dem_dataset(dem))
    )
    assert sample["key"] == "key0"
    assert sample["image"].dtype == torch.int16
    assert tuple(sample["image"].shape) == (12, 264, 264)
    assert np.array_equal(sample["image"].numpy(), bands)
    assert sample["meta"].dtype == torch.float32
    lat, lon, cloud, mean_e, std_e, range_e, angle = sample["meta"].tolist()
    assert len(META_COLUMNS) == 7
    assert (lat, lon) == (pytest.approx(38.5666, abs=1e-4), pytest.approx(111.5139, abs=1e-4))
    assert cloud == pytest.approx(0.25)
    dem32 = dem.astype("float32").astype("float64")
    assert mean_e == pytest.approx(dem32.mean(), rel=1e-5)
    assert std_e == pytest.approx(dem32.std(ddof=1), rel=1e-5)
    assert range_e == pytest.approx(dem32.max() - dem32.min(), rel=1e-5)
    assert angle == pytest.approx(59 / 365 * 2 * math.pi, rel=1e-6)
    assert sample["time_ns"].dtype == torch.int64
    assert int(sample["time_ns"]) == int(np.datetime64(TIME, "ns").astype("int64"))


def test_decode_rejects_non_int16():
    bands, mask, dem = _synthetic_pair()
    bad = s2_dataset(bands.astype("float32"), mask)
    with pytest.raises(ValueError, match="int16"):
        decode_pair("k", zarr_zip_bytes(bad), zarr_zip_bytes(dem_dataset(dem)))


@pytest.mark.cluster
def test_decode_first_real_sample():
    def first_member(modality):
        url = (
            "https://huggingface.co/datasets/ibm-esa-geospatial/TerraMesh/resolve/"
            f"{TERRAMESH_REVISION}/train/{modality}/majortom_shard_000001.tar"
        )
        req = urllib.request.Request(url, headers={"Range": "bytes=0-3145727"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            head = resp.read()
        with tarfile.open(fileobj=io.BytesIO(head), mode="r:") as tf:
            member = tf.next()
            return member.name.removesuffix(".zarr.zip"), tf.extractfile(member).read()

    key_s2, s2_bytes = first_member("S2L2A")
    key_dem, dem_bytes = first_member("DEM")
    assert key_s2 == key_dem
    sample = decode_pair(key_s2, s2_bytes, dem_bytes)
    lat, lon, cloud, mean_e, *_ = sample["meta"].tolist()
    assert (round(lat, 4), round(lon, 4)) == (38.5666, 111.5139)
    assert 0.0 <= cloud <= 1.0
    assert math.isfinite(mean_e)
