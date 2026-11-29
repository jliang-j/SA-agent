"""错误分类：决定能否重试，以及接口层如何映射状态码。"""

import json

import openai
from pydantic import ValidationError


RETRYABLE = "retryable"
INVALID_OUTPUT = "invalid_output"
FATAL = "fatal"
NOT_FOUND = "not_found"


class AgentError(Exception):
    """执行期错误的基类，子类通过 category 声明处理策略。"""

    category = FATAL


class RetryableError(AgentError):
    """暂时性故障：超时、限流、连接中断、服务端 5xx。"""

    category = RETRYABLE


class InvalidOutputError(AgentError, ValueError):
    """模型输出不满足结构或引用约束，重试通常无效。"""

    category = INVALID_OUTPUT


class FatalError(AgentError):
    """配置、鉴权或环境错误，重试无效。"""

    category = FATAL


class NotFoundError(AgentError):
    """请求的运行记录不存在或无法读取。"""

    category = NOT_FOUND


_RETRYABLE = (
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.RateLimitError,
    openai.InternalServerError,
    TimeoutError,
    ConnectionError,
)
_FATAL = (
    openai.AuthenticationError,
    openai.PermissionDeniedError,
    openai.BadRequestError,
    openai.NotFoundError,
)


def classify(exc: BaseException) -> str:
    """按异常类型给出分类，未识别的异常按不可重试处理。"""
    if isinstance(exc, AgentError):
        return exc.category
    if isinstance(exc, _RETRYABLE):
        return RETRYABLE
    # 其余 5xx 没有专用异常类，只能按状态码判断。
    if isinstance(exc, openai.APIStatusError) and exc.status_code >= 500:
        return RETRYABLE
    if isinstance(exc, (ValidationError, json.JSONDecodeError)):
        return INVALID_OUTPUT
    if isinstance(exc, _FATAL):
        return FATAL
    return FATAL


def is_retryable(exc: BaseException) -> bool:
    """该错误是否值得退避重试。"""
    return classify(exc) == RETRYABLE


HTTP_STATUS = {RETRYABLE: 503, INVALID_OUTPUT: 422, FATAL: 500, NOT_FOUND: 404}


def http_status(exc: BaseException) -> int:
    """接口层状态码：暂时性故障返回 503，模型输出问题返回 422，其余 500。"""
    return HTTP_STATUS[classify(exc)]
