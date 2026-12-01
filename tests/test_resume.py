import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import sa_agent.main as main
from sa_agent.core import state
from sa_agent.core.errors import NotFoundError
from sa_agent.workflows import agent, execute


class StubModel:
    """只返回固定内容，用于验证续跑不再规划任务。"""

    def __init__(self, content):
        self.content = content

    def invoke(self, prompt):
        return AIMessage(content=self.content)


def plan():
    return {"tasks": [{"id": "t1", "goal": "目标", "query": "查询"}]}


def mock_skills(monkeypatch, calls):
    def retrieve(vector_store, question, k):
        calls.append("retrieve")
        return {"question": question, "results": [
            {"source": "demo.md", "chunk_index": 0, "content": "原文"}]}

    def extract(data):
        calls.append("extract")
        return {"question": data["question"], "facts": [
            {"fact": "事实", "source": "demo.md", "chunk_index": 0, "evidence": "原文"}]}

    def verify(extracted, retrieved):
        calls.append("verify")
        return {"facts": [
            {**item, "status": "passed"} for item in extracted["facts"]
        ], "passed_count": 1, "failed_count": 0}

    monkeypatch.setattr(execute, "run_retrieval", retrieve)
    monkeypatch.setattr(execute, "run_extract", extract)
    monkeypatch.setattr(execute, "run_verify", verify)


def test_run_record_roundtrip():
    state.create_run("run_1", "问题", 3)
    state.append_plan("run_1", plan())
    state.append_plan("run_1", plan())

    record = state.load_run("run_1")

    assert record["question"] == "问题"
    assert record["k"] == 3
    assert len(record["plans"]) == 2


def test_create_run_does_not_overwrite():
    """重复创建同一个运行不能覆盖原问题，否则恢复会答错题。"""
    state.create_run("run_1", "原问题", 3)
    state.create_run("run_1", "新问题", 5)

    assert state.load_run("run_1")["question"] == "原问题"


def test_resume_missing_run():
    with pytest.raises(NotFoundError):
        agent.resume_agent(object(), "run_missing")


def test_resume_reuses_completed_stages(monkeypatch):
    calls = []
    mock_skills(monkeypatch, calls)

    state.create_run("run_2", "问题", 3)
    state.append_plan("run_2", plan())
    execute.run_tasks(object(), plan(), k=3, run_id="run_2")
    calls.clear()

    monkeypatch.setattr(agent, "create_chat_model", lambda: StubModel(json.dumps({
        "summary": "概述",
        "findings": [{"text": "结论", "evidence_ids": ["E1"]}],
        "gaps": [],
    }, ensure_ascii=False)))

    payload = agent.resume_agent(object(), "run_2")

    assert calls == []
    assert payload["resumed"] is True
    assert payload["evidence"][0]["id"] == "E1"
    assert payload["report"]["findings"][0]["text"] == "结论"
    assert payload["tasks"][0]["stages"] == {
        "retrieve": "cached", "extract": "cached", "verify": "cached",
    }


def test_resume_without_evidence_skips_model(monkeypatch):
    """没有证据时直接说明缺口，不再调用模型。"""
    state.create_run("run_3", "问题", 3)
    state.append_plan("run_3", plan())

    def fail():
        pytest.fail("没有证据时不应调用模型")

    monkeypatch.setattr(agent, "create_chat_model", fail)
    monkeypatch.setattr(agent, "run_tasks", lambda *args, **kwargs: {"tasks": []})

    payload = agent.resume_agent(object(), "run_3")

    assert payload["report"]["findings"] == []
    assert payload["report"]["gaps"]


def test_resume_endpoint_404(monkeypatch):
    monkeypatch.setattr(main, "create_embeddings", lambda: object())
    monkeypatch.setattr(main, "create_persistent_vector_store", lambda **kwargs: object())

    response = TestClient(main.app).post("/runs/run_missing/resume")

    assert response.status_code == 404
    assert response.json() == {"detail": "运行记录不存在或无法读取"}


def test_resume_endpoint_success(monkeypatch):
    monkeypatch.setattr(main, "create_embeddings", lambda: object())
    monkeypatch.setattr(main, "create_persistent_vector_store", lambda **kwargs: object())
    expected = {"run_id": "run_1", "resumed": True, "answer": "回答"}
    monkeypatch.setattr(main, "resume_agent", lambda **kwargs: expected)

    response = TestClient(main.app).post("/runs/run_1/resume")

    assert response.status_code == 200
    assert response.json() == expected
