import pytest
from fastapi.testclient import TestClient

import sa_agent.main as main
from sa_agent.core.errors import InvalidOutputError, RetryableError, http_status
from sa_agent.skills.report import collect_evidence
from sa_agent.workflows import execute


def test_http_status_mapping():
    """状态码按错误分类选择，而不是一律 500。"""
    assert http_status(RetryableError("超时")) == 503
    assert http_status(InvalidOutputError("格式")) == 422
    assert http_status(RuntimeError("内部")) == 500


@pytest.mark.parametrize("error,code,detail", [
    (RetryableError("模型超时"), 503, "模型服务暂时不可用，请稍后重试"),
    (InvalidOutputError("回答格式无效"), 422, "模型输出不符合要求，请调整问题后重试"),
    (RuntimeError("内部错误详情"), 500, "智能体研究执行失败，请检查服务日志"),
])
def test_agent_endpoint_maps_error(monkeypatch, error, code, detail):
    """接口按分类返回状态码，且不暴露内部异常详情。"""
    monkeypatch.setattr(main, "create_embeddings", lambda: object())
    monkeypatch.setattr(main, "create_persistent_vector_store", lambda **kwargs: object())

    def fail(**kwargs):
        raise error

    monkeypatch.setattr(main, "run_agent", fail)
    response = TestClient(main.app).post("/agent/research", json={"question": "研究问题"})

    assert response.status_code == code
    assert response.json() == {"detail": detail}


def test_needs_review_status(monkeypatch):
    """有事实未通过核验时，任务不能标记为成功。"""
    monkeypatch.setattr(execute, "run_retrieval", lambda vector_store, question, k: {
        "question": question,
        "results": [{"source": "demo.md", "chunk_index": 0, "content": "原文"}],
    })
    monkeypatch.setattr(execute, "run_extract", lambda data: {
        "question": data["question"], "facts": [{"fact": "事实"}],
    })
    monkeypatch.setattr(execute, "run_verify", lambda extracted, retrieved: {
        "facts": [], "passed_count": 1, "failed_count": 1,
    })

    result = execute.run_tasks(object(), {"tasks": [
        {"id": "t1", "goal": "目标", "query": "查询"},
    ]})

    assert result["tasks"][0]["status"] == "needs_review"


def test_evidence_from_needs_review():
    """未通过核验的分支里，通过核验的事实仍然进入证据库。"""
    tasks = [{"status": "needs_review", "verification": {"facts": [
        {"fact": "事实", "source": "demo.md", "chunk_index": 0,
         "evidence": "原文", "status": "passed"},
    ]}}]

    assert [item["id"] for item in collect_evidence(tasks)] == ["E1"]
