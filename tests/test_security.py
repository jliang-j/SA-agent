from fastapi.testclient import TestClient

import sa_agent.main as main
from sa_agent.core import security


def test_api_key_required_when_configured(monkeypatch):
    """配置密钥后，业务接口必须带正确的 X-API-Key。"""
    monkeypatch.setattr(security.settings, "api_access_key", "secret")
    client = TestClient(main.app)

    assert client.get("/traces").status_code == 401
    assert client.get("/traces", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/traces", headers={"X-API-Key": "secret"}).status_code == 200


def test_open_paths_bypass_key(monkeypatch):
    """健康检查与静态资源不受密钥限制。"""
    monkeypatch.setattr(security.settings, "api_access_key", "secret")

    assert TestClient(main.app).get("/health").status_code == 200


def test_rate_limit_returns_429(monkeypatch):
    """同一调用方超过每分钟配额后返回 429。"""
    monkeypatch.setattr(security.settings, "rate_limit_per_minute", 1)
    client = TestClient(main.app)

    assert client.get("/traces").status_code == 200
    assert client.get("/traces").status_code == 429


def test_rate_limit_message(monkeypatch):
    monkeypatch.setattr(security.settings, "rate_limit_per_minute", 1)
    client = TestClient(main.app)
    client.get("/traces")

    response = client.get("/traces")

    assert response.json() == {"detail": "请求过于频繁，请稍后重试"}
