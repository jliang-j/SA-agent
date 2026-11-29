"""请求级 trace 与阶段级 span。

span 通过 contextvars 传递当前节点，业务函数因此不需要接收 trace 参数；
线程池不会自动继承上下文，提交任务时必须显式复制（见 workflows/execute.py）。
"""

from __future__ import annotations

import contextvars
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone


_current: contextvars.ContextVar["Span | None"] = contextvars.ContextVar(
    "current_span", default=None,
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Span:
    """一次可测量的操作；父节点来自上下文，同名 span 可以反复嵌套。"""

    def __init__(self, name: str, trace: "Trace", parent: "Span | None" = None, **attrs):
        self.name = name
        self.span_id = _new_id("sp")
        self.trace = trace
        self.parent_id = parent.span_id if parent is not None else None
        self.started_at = _now()
        self.ended_at: str | None = None
        self.duration_ms: float | None = None
        self.status = "running"
        self.attrs: dict = dict(attrs)
        self._started = time.perf_counter()
        self._override: str | None = None
        trace.spans.append(self)

    def set(self, **attrs) -> None:
        """补充属性，可在操作执行过程中多次调用。"""
        self.attrs.update(attrs)

    def mark_failed(self, error_type: str | None = None) -> None:
        """标记失败但继续正常返回；退出上下文时保留该状态。"""
        self._override = "failed"
        if error_type:
            self.attrs["error_type"] = error_type

    def finish(self, status: str, **attrs) -> None:
        """结算耗时与状态；重复调用只生效一次。"""
        if self.status != "running":
            return
        self.attrs.update(attrs)
        self.status = self._override or status
        self.duration_ms = round((time.perf_counter() - self._started) * 1000, 2)
        self.ended_at = _now()

    def to_dict(self) -> dict:
        return {
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attrs": self.attrs,
        }


class Trace:
    """一次请求内的全部 span，可整体序列化落盘。"""

    def __init__(self):
        self.trace_id = _new_id("tr")
        self.started_at = _now()
        self.ended_at: str | None = None
        self.duration_ms: float | None = None
        self.spans: list[Span] = []
        self._started = time.perf_counter()

    def finish(self) -> None:
        """结算整条 trace；重复调用只生效一次。"""
        if self.duration_ms is not None:
            return
        self.duration_ms = round((time.perf_counter() - self._started) * 1000, 2)
        self.ended_at = _now()

    def to_dict(self) -> dict:
        spans = sorted(self.spans, key=lambda item: item.started_at)
        return {
            "trace_id": self.trace_id,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_ms": self.duration_ms,
            "spans": [item.to_dict() for item in spans],
            "totals": {
                "spans": len(spans),
                "failed": sum(item.status == "failed" for item in spans),
                "latency_ms": self.duration_ms,
            },
        }


def current_trace() -> "Trace | None":
    """返回当前上下文所属的 trace，便于在调用链末端取出结果。"""
    node = _current.get()
    return node.trace if node is not None else None


def current_span() -> "Span | None":
    """返回当前上下文的 span，供重试等横切逻辑记录属性。"""
    return _current.get()


@contextmanager
def span(name: str, **attrs):
    """创建子 span；没有父节点时新建 trace，并在退出时结算。"""
    parent = _current.get()
    trace = parent.trace if parent is not None else Trace()
    node = Span(name, trace, parent, **attrs)
    token = _current.set(node)
    try:
        yield node
    except BaseException as exc:
        node.finish("failed", error_type=type(exc).__name__)
        raise
    else:
        node.finish("success")
    finally:
        _current.reset(token)
        if parent is None:
            trace.finish()
