import pytest

from sa_agent.core import store


@pytest.fixture(autouse=True)
def isolated_trace_store(tmp_path, monkeypatch):
    """每个测试使用独立的 trace 目录，避免落盘污染仓库。"""
    monkeypatch.setattr(store, "TRACE_DIR", tmp_path / "traces")
    store.reset()
    yield
    store.reset()
