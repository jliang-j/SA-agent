"""退避重试：只重试暂时性错误，并把重试次数写入当前 span。"""

import random
import time

from sa_agent.core.errors import is_retryable
from sa_agent.core.trace import current_span


def call_with_retry(call, *, attempts=3, base_delay=0.5, max_delay=8.0, jitter=0.1, sleep=None):
    """执行 call；暂时性错误按指数退避重试，其余错误立即抛出。"""
    if attempts < 1:
        raise ValueError("attempts 必须大于等于 1")

    waiter = sleep or time.sleep
    node = current_span()

    for attempt in range(1, attempts + 1):
        try:
            result = call()
        except Exception as exc:
            if node is not None:
                node.set(retry_count=attempt - 1, last_error=type(exc).__name__)
            if attempt == attempts or not is_retryable(exc):
                raise
            delay = min(max_delay, base_delay * 2 ** (attempt - 1))
            waiter(delay * (1 + random.uniform(0, jitter)))
        else:
            if node is not None and attempt > 1:
                node.set(retry_count=attempt - 1)
            return result
