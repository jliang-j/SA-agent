"""trace 的本地持久化与按编号查询。

内存保留最近若干条供接口即时查询，同时按天追加到 JSONL；
写入失败只记录日志，不影响研究请求本身。
"""

import json
import logging
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from sa_agent.core.trace import Trace


logger = logging.getLogger(__name__)

TRACE_DIR = Path("data/traces")
MAX_RECENT = 200
_recent: deque = deque(maxlen=MAX_RECENT)
_lock = Lock()


def save(trace: Trace) -> None:
    """冻结 trace 快照，写入当天 JSONL 并保留最近记录。"""
    data = trace.to_dict()
    with _lock:
        _recent.append(data)
    try:
        TRACE_DIR.mkdir(parents=True, exist_ok=True)
        path = TRACE_DIR / f"{datetime.now(timezone.utc):%Y-%m-%d}.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(data, ensure_ascii=False) + "\n")
    except OSError:
        logger.exception("trace 落盘失败")


def get(trace_id: str) -> dict | None:
    """按编号返回最近记录，未命中返回 None。"""
    with _lock:
        for item in reversed(_recent):
            if item["trace_id"] == trace_id:
                return item
    return None


def recent(limit: int = 20) -> list[dict]:
    """返回最近若干条摘要，按时间倒序。"""
    limit = max(1, min(limit, MAX_RECENT))
    with _lock:
        items = list(_recent)[-limit:]
    return [
        {
            "trace_id": item["trace_id"],
            "started_at": item["started_at"],
            "duration_ms": item["duration_ms"],
            "totals": item["totals"],
        }
        for item in reversed(items)
    ]


def reset() -> None:
    """清空内存记录，供测试隔离使用。"""
    with _lock:
        _recent.clear()
