import pytest


@pytest.fixture(autouse=True)
def _park_in_tmp(tmp_path, monkeypatch):
    """Parked prompt caches go to tmp, never to the live server's /dev/shm folder."""
    monkeypatch.setattr("sallm_server.config._default_park_dir", lambda: tmp_path / "park")


@pytest.fixture(autouse=True)
def _no_real_gpus(monkeypatch):
    """Managers in tests never read the real GPUs (nvidia-smi); tests that
    need GPU readings pass their own gpu_reader."""
    monkeypatch.setattr("sallm_server.manager.gpu_status", lambda: [])
