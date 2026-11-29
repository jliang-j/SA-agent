import pytest

from sa_agent.core import state, store


@pytest.fixture(autouse=True)
def isolated_local_state(tmp_path, monkeypatch):
    """每个测试使用独立的 trace 与检查点目录，避免落盘污染仓库。"""
    monkeypatch.setattr(store, "TRACE_DIR", tmp_path / "traces")
    monkeypatch.setattr(state, "RUNS_DIR", tmp_path / "runs")
    store.reset()
    yield
    store.reset()
