import pytest

from sa_agent.core import state
from sa_agent.workflows import execute


def make_plan(count=1):
    return {"tasks": [
        {"id": f"t{i}", "goal": f"目标{i}", "query": f"查询{i}"}
        for i in range(1, count + 1)
    ]}


def mock_skills(monkeypatch, calls):
    def retrieve(vector_store, question, k):
        calls.append("retrieve")
        # 检索结果带上 k，才能验证输入变化会让下游检查点失效。
        return {"question": question, "results": [
            {"source": "demo.md", "chunk_index": 0, "content": f"原文{k}"}]}

    def extract(data):
        calls.append("extract")
        return {"question": data["question"], "facts": []}

    def verify(extracted, retrieved):
        calls.append("verify")
        return {"facts": [], "passed_count": 0, "failed_count": 0}

    monkeypatch.setattr(execute, "run_retrieval", retrieve)
    monkeypatch.setattr(execute, "run_extract", extract)
    monkeypatch.setattr(execute, "run_verify", verify)


def test_input_hash_ignores_key_order():
    """指纹只取决于内容：键序不同应一致，内容不同应不同。"""
    assert state.input_hash({"a": 1, "b": [1, 2]}) == state.input_hash({"b": [1, 2], "a": 1})
    assert state.input_hash({"a": 1}) != state.input_hash({"a": 2})


def test_stage_roundtrip():
    state.write_stage("run_1", "t1", "retrieve", "digest", {"results": []})

    assert state.read_stage("run_1", "t1", "retrieve", "digest") == {"results": []}
    assert state.read_stage("run_1", "t1", "retrieve", "other") is None


def test_corrupt_checkpoint_is_miss():
    """损坏的检查点按未命中处理，不能让续跑整体失败。"""
    path = state.RUNS_DIR / "run_1" / "tasks" / "t1.json"
    path.parent.mkdir(parents=True)
    path.write_text("not json", encoding="utf-8")

    assert state.load_task("run_1", "t1") == {}
    assert state.read_stage("run_1", "t1", "retrieve", "digest") is None


def test_unsafe_ids_rejected():
    """运行编号与任务编号来自外部，不能拼出目录穿越路径。"""
    with pytest.raises(ValueError):
        state.read_stage("../escape", "t1", "retrieve", "digest")
    with pytest.raises(ValueError):
        state.write_stage("run_1", "../../x", "retrieve", "digest", {})


def test_without_run_id_no_checkpoint(monkeypatch):
    calls = []
    mock_skills(monkeypatch, calls)

    execute.run_tasks(object(), make_plan())

    assert calls == ["retrieve", "extract", "verify"]
    assert not state.RUNS_DIR.exists()


def test_second_run_reuses_checkpoints(monkeypatch):
    calls = []
    mock_skills(monkeypatch, calls)

    first = execute.run_tasks(object(), make_plan(), run_id="run_a")
    second = execute.run_tasks(object(), make_plan(), run_id="run_a")

    assert len(calls) == 3
    assert list(second["tasks"][0]["stages"].values()) == ["cached"] * 3
    assert second["tasks"][0]["retrieval"] == first["tasks"][0]["retrieval"]


def test_changed_input_invalidates_cache(monkeypatch):
    """k 变了就换了输入指纹，旧检查点不能被复用。"""
    calls = []
    mock_skills(monkeypatch, calls)

    execute.run_tasks(object(), make_plan(), run_id="run_b")
    execute.run_tasks(object(), make_plan(), k=5, run_id="run_b")

    assert len(calls) == 6


def test_partial_resume_after_failure(monkeypatch):
    """失败后续跑只重跑未完成阶段，已完成的检索直接复用。"""
    calls = []

    def retrieve(vector_store, question, k):
        calls.append("retrieve")
        return {"question": question, "results": [
            {"source": "demo.md", "chunk_index": 0, "content": "原文"}]}

    def extract(data):
        raise RuntimeError("提取失败")

    monkeypatch.setattr(execute, "run_retrieval", retrieve)
    monkeypatch.setattr(execute, "run_extract", extract)
    monkeypatch.setattr(execute, "run_verify", lambda **kwargs: pytest.fail("不应执行"))

    first = execute.run_tasks(object(), make_plan(), run_id="run_c")
    assert first["tasks"][0]["stages"]["extract"] == "failed"

    calls.clear()
    monkeypatch.setattr(execute, "run_extract", lambda data: (
        calls.append("extract") or {"question": data["question"], "facts": []}))
    monkeypatch.setattr(execute, "run_verify", lambda extracted, retrieved: (
        calls.append("verify") or {"facts": [], "passed_count": 0, "failed_count": 0}))

    second = execute.run_tasks(object(), make_plan(), run_id="run_c")

    assert calls == ["extract", "verify"]
    assert second["tasks"][0]["stages"]["retrieve"] == "cached"
