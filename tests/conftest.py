import pytest

from sa_agent.core import security, state, store


@pytest.fixture(autouse=True)
def isolated_local_state(tmp_path, monkeypatch):
    """每个测试使用独立的 trace 与检查点目录，并清空限流窗口。"""
    monkeypatch.setattr(store, "TRACE_DIR", tmp_path / "traces")
    monkeypatch.setattr(state, "RUNS_DIR", tmp_path / "runs")
    store.reset()
    security.clear_limits()
    yield
    store.reset()
    security.clear_limits()
