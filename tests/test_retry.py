import pytest
from pydantic import BaseModel, ValidationError

from sa_agent.core import errors
from sa_agent.core.retry import call_with_retry
from sa_agent.core.trace import span


class Model(BaseModel):
    value: int


def test_success_first_attempt():
    sleeps = []

    assert call_with_retry(lambda: 42, attempts=3, sleep=sleeps.append) == 42
    assert sleeps == []


def test_retries_retryable_error_and_records_span():
    sleeps = []
    calls = []

    def call():
        calls.append(1)
        if len(calls) < 3:
            raise TimeoutError("超时")
        return "ok"

    with span("stage") as node:
        result = call_with_retry(
            call, attempts=3, base_delay=0.5, jitter=0, sleep=sleeps.append,
        )

    assert result == "ok"
    assert len(calls) == 3
    assert sleeps == [0.5, 1.0]
    assert node.attrs["retry_count"] == 2


def test_fatal_error_is_not_retried():
    sleeps = []

    with pytest.raises(ValueError):
        call_with_retry(lambda: Model(value="x"), sleep=sleeps.append)

    assert sleeps == []


def test_exhausted_attempts_raise():
    sleeps = []
    calls = []

    def call():
        calls.append(1)
        raise TimeoutError("仍然超时")

    with pytest.raises(TimeoutError):
        call_with_retry(call, attempts=2, jitter=0, sleep=sleeps.append)

    assert len(calls) == 2
    assert len(sleeps) == 1


def test_delay_grows_then_caps():
    sleeps = []

    def call():
        raise TimeoutError("x")

    with pytest.raises(TimeoutError):
        call_with_retry(
            call, attempts=5, base_delay=1, max_delay=3, jitter=0, sleep=sleeps.append,
        )

    assert sleeps == [1, 2, 3, 3]


def test_invalid_attempts():
    with pytest.raises(ValueError):
        call_with_retry(lambda: None, attempts=0)


def test_classify():
    assert errors.classify(errors.RetryableError("x")) == errors.RETRYABLE
    assert errors.classify(TimeoutError("x")) == errors.RETRYABLE
    assert errors.classify(errors.InvalidOutputError("x")) == errors.INVALID_OUTPUT
    assert errors.classify(ValueError("x")) == errors.FATAL
    assert errors.classify(errors.FatalError("x")) == errors.FATAL

    try:
        Model(value="x")
    except ValidationError as exc:
        assert errors.classify(exc) == errors.INVALID_OUTPUT
    else:
        pytest.fail("应当抛出校验错误")


def test_invalid_output_stays_a_value_error():
    """保留既有 pytest.raises(ValueError) 断言的兼容性。"""
    assert issubclass(errors.InvalidOutputError, ValueError)
