import json

from fastapi.testclient import TestClient

from sa_agent import main
from sa_agent.core import store
from sa_agent.core.trace import span


def test_save_and_get():
    with span("agent") as node:
        with span("retrieve"):
            pass

    store.save(node.trace)

    saved = store.get(node.trace.trace_id)
    assert saved["trace_id"] == node.trace.trace_id
    assert saved["totals"]["spans"] == 2
    assert [item["name"] for item in saved["spans"]] == ["agent", "retrieve"]


def test_get_missing_returns_none():
    assert store.get("tr_missing") is None


def test_save_writes_jsonl(tmp_path):
    with span("agent") as node:
        pass

    store.save(node.trace)

    files = list((tmp_path / "traces").glob("*.jsonl"))
    assert len(files) == 1
    assert json.loads(files[0].read_text(encoding="utf-8"))["trace_id"] == node.trace.trace_id


def test_recent_is_newest_first():
    ids = []
    for _ in range(3):
        with span("agent") as node:
            pass
        store.save(node.trace)
        ids.append(node.trace.trace_id)

    assert [item["trace_id"] for item in store.recent(2)] == [ids[2], ids[1]]


def test_trace_endpoint_returns_spans():
    with span("agent") as node:
        pass
    store.save(node.trace)

    response = TestClient(main.app).get(f"/traces/{node.trace.trace_id}")

    assert response.status_code == 200
    assert response.json()["trace_id"] == node.trace.trace_id


def test_trace_endpoint_missing_returns_404():
    assert TestClient(main.app).get("/traces/tr_missing").status_code == 404


def test_trace_list_endpoint():
    with span("agent") as node:
        pass
    store.save(node.trace)

    data = TestClient(main.app).get("/traces").json()

    assert [item["trace_id"] for item in data["traces"]] == [node.trace.trace_id]
