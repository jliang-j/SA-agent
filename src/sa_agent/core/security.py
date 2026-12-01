"""访问控制：API Key 与按身份限流。

未配置 API_ACCESS_KEY 时只校验限流，用于本地开发与测试；
配置后所有业务接口都要求 X-API-Key，健康检查和静态资源不受影响。
"""

import time
from threading import Lock

from fastapi import Request

from sa_agent.config import settings


PROTECTED_PREFIXES = ("/agent", "/research", "/ask", "/documents", "/runs", "/traces")
WINDOW_SECONDS = 60.0

_buckets: dict[str, tuple[float, int]] = {}
_lock = Lock()


def _is_protected(path: str) -> bool:
    return path.startswith(PROTECTED_PREFIXES)


def _identity(request: Request) -> str:
    """优先按密钥区分调用方，没有密钥时退化为来源地址。"""
    key = request.headers.get("x-api-key")
    if key:
        return key
    return request.client.host if request.client else "unknown"


def _allow(identity: str, limit: int) -> bool:
    """固定窗口计数；单进程内存即可，服务重启后清零。"""
    now = time.monotonic()
    with _lock:
        start, count = _buckets.get(identity, (now, 0))
        if now - start >= WINDOW_SECONDS:
            start, count = now, 0
        count += 1
        _buckets[identity] = (start, count)
        return count <= limit


def check(request: Request) -> tuple[int, str] | None:
    """返回 (状态码, 提示)；None 表示放行。"""
    if not _is_protected(request.url.path):
        return None

    expected = settings.api_access_key
    if expected and request.headers.get("x-api-key") != expected:
        return 401, "缺少或无效的 API Key"

    if not _allow(_identity(request), settings.rate_limit_per_minute):
        return 429, "请求过于频繁，请稍后重试"
    return None


def clear_limits() -> None:
    """清空限流窗口，供测试隔离使用。"""
    with _lock:
        _buckets.clear()
