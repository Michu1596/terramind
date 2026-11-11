import os

import pytest

from data_extraction.settings import Settings


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "cluster: needs the GPU, the network or the real dataset (runs inside a Slurm job)"
    )


def pytest_collection_modifyitems(config, items):
    if os.environ.get("SLURM_JOB_ID"):
        return
    skip = pytest.mark.skip(reason="cluster test: runs only inside a Slurm job (launch.sh test)")
    for item in items:
        if "cluster" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _clean_tm_env(monkeypatch):
    """Tests never see TM_* variables from the shell, a Slurm job or tuned.env."""
    for name in [n for n in os.environ if n.startswith("TM_")]:
        monkeypatch.delenv(name)


@pytest.fixture
def make_settings(tmp_path):
    def _make(**overrides):
        values = dict(
            output_root=tmp_path / "out",
            scratch_dir=tmp_path / "scratch",
            hf_home=tmp_path / "hf",
        )
        values.update(overrides)
        return Settings(_env_file=None, **values)

    return _make
