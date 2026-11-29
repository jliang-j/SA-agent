import json

import pytest

from sa_agent.core.trace import current_trace, span
from sa_agent.workflows import execute


def plan(count=1):
    return {"tasks": [
        {"id": f"t{i}", "goal": f"目标{i}", "query": f"查询{i}"}
        for i in range(1, count + 1)
    ]}


def mock_skills(monkeypatch, retrieve, verify=None):
    monkeypatch.setattr(execute, "run_retrieval", retrieve)
    monkeypatch.setattr(execute, "run_extract", lambda data: {
        "question": data["question"], "facts": data["results"],
    })
    monkeypatch.setattr(execute, "run_verify", verify or (
        lambda extracted, retrieved: {"facts": extracted["facts"]}
    ))


def test_nested_spans_share_trace():
    with span("root") as root:
        with span("child", count=2) as child:
            pass

    assert child.parent_id == root.span_id
    assert child.trace is root.trace
    assert [item.name for item in root.trace.spans] == ["root", "child"]
    assert all(item.status == "success" for item in root.trace.spans)
    assert all(item.duration_ms is not None for item in root.trace.spans)
    assert child.attrs["count"] == 2


def test_exception_marks_span_failed():
    with pytest.raises(RuntimeError):
        with span("boom") as node:
            raise RuntimeError("失败")

    assert node.status == "failed"
    assert node.attrs["error_type"] == "RuntimeError"
    assert node.trace.duration_ms is not None


def test_context_cleared_after_exit():
    assert current_trace() is None
    with span("one") as node:
        assert current_trace() is node.trace
    assert current_trace() is None


def test_mark_failed_survives_exit():
    with span("business") as node:
        node.mark_failed("ValueError")

    assert node.status == "failed"
    assert node.attrs["error_type"] == "ValueError"


def test_trace_is_json_serializable():
    with span("root") as root:
        with span("child"):
            pass

    data = json.loads(json.dumps(root.trace.to_dict()))
    assert data["totals"]["spans"] == 2
    assert data["totals"]["failed"] == 0
    assert data["duration_ms"] >= 0
    assert {item["name"] for item in data["spans"]} == {"root", "child"}


def test_stage_spans_cover_pipeline(monkeypatch):
    mock_skills(monkeypatch, lambda vector_store, question, k: {
        "question": question, "results": [question],
    })

    with span("root") as outer:
        execute.run_tasks(object(), plan())

    spans = outer.trace.spans
    names = [item.name for item in spans]
    assert names.count("task") == 1
    for stage in execute.STAGES:
        assert names.count(stage) == 1
    assert all(item.trace is outer.trace for item in spans)
    assert next(item for item in spans if item.name == "task").parent_id == next(
        item for item in spans if item.name == "run_tasks"
    ).span_id


def test_parallel_tasks_keep_parent(monkeypatch):
    mock_skills(monkeypatch, lambda vector_store, question, k: {
        "question": question, "results": [],
    })

    with span("root") as outer:
        execute.run_tasks(object(), plan(2))

    spans = outer.trace.spans
    parent = next(item for item in spans if item.name == "run_tasks")
    tasks = [item for item in spans if item.name == "task"]
    assert len(tasks) == 2
    assert all(item.parent_id == parent.span_id for item in tasks)
    assert all(item.trace is outer.trace for item in spans)


def test_failed_stage_is_marked(monkeypatch):
    def verify(extracted, retrieved):
        raise RuntimeError("核验失败")

    mock_skills(monkeypatch, lambda vector_store, question, k: {
        "question": question, "results": [question],
    }, verify)

    with span("root") as outer:
        result = execute.run_tasks(object(), plan())

    assert result["tasks"][0]["stages"] == {
        "retrieve": "success", "extract": "success", "verify": "failed",
    }
    spans = {item.name: item for item in outer.trace.spans}
    assert spans["verify"].status == "failed"
    assert spans["task"].status == "failed"
    assert spans["task"].attrs["error_type"] == "RuntimeError"
