"""运行记录与阶段检查点。

运行记录保存问题、检索参数与逐轮任务计划，恢复时不需要客户端重传；
阶段检查点把输出与输入指纹一起落盘，只有指纹一致才复用，
因此重复续跑不会重复调用模型，也不会重复产出证据。
"""

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4


logger = logging.getLogger(__name__)

RUNS_DIR = Path("data/runs")
_lock = Lock()
_SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_run_id() -> str:
    """生成运行编号；恢复接口按此编号查找运行记录。"""
    return f"run_{uuid4().hex[:12]}"


def input_hash(payload) -> str:
    """对规范化后的输入取指纹，键序与中文不影响结果。"""
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _safe_id(value: str) -> str:
    """运行编号和任务编号会进入路径，必须是受限字符集。"""
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise ValueError("运行编号或任务编号格式无效")
    return value


def _write_json(path: Path, data: dict) -> None:
    """先写临时文件再替换，避免留下半截记录。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.parent / f".{path.name}.tmp"
    temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def _run_path(run_id: str) -> Path:
    return RUNS_DIR / _safe_id(run_id) / "run.json"


def _task_path(run_id: str, task_id: str) -> Path:
    return RUNS_DIR / _safe_id(run_id) / "tasks" / f"{_safe_id(task_id)}.json"


def create_run(run_id: str, question: str, k: int) -> None:
    """记录问题与检索参数；已存在时不覆盖，保证重复调用安全。"""
    path = _run_path(run_id)
    with _lock:
        if path.is_file():
            return
        try:
            _write_json(path, {
                "run_id": run_id,
                "question": question,
                "k": k,
                "created_at": _now(),
                "plans": [],
            })
        except OSError:
            logger.warning("运行记录写入失败，继续执行", exc_info=True)


def append_plan(run_id: str, plan: dict) -> None:
    """追加一轮任务计划；恢复时按顺序重放。"""
    with _lock:
        record = load_run(run_id)
        if record is None:
            return
        record.setdefault("plans", []).append(plan)
        try:
            _write_json(_run_path(run_id), record)
        except OSError:
            logger.warning("任务计划写入失败，继续执行", exc_info=True)


def load_run(run_id: str) -> dict | None:
    """读取运行记录；不存在或损坏时返回 None。"""
    path = _run_path(run_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("运行记录读取失败", exc_info=True)
        return None
    return data if isinstance(data, dict) else None


def load_task(run_id: str, task_id: str) -> dict:
    """读取一个任务的阶段记录；文件缺失或损坏时按空记录处理。"""
    path = _task_path(run_id, task_id)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("检查点读取失败，按未命中处理", exc_info=True)
        return {}
    stages = data.get("stages") if isinstance(data, dict) else None
    return stages if isinstance(stages, dict) else {}


def read_stage(run_id: str, task_id: str, stage: str, digest: str):
    """只有输入指纹一致才复用输出；返回 None 表示需要重新执行。"""
    record = load_task(run_id, task_id).get(stage)
    if isinstance(record, dict) and record.get("input_hash") == digest and "output" in record:
        return record["output"]
    return None


def write_stage(run_id: str, task_id: str, stage: str, digest: str, output) -> None:
    """写入阶段输出；落盘失败只记日志，不影响本次研究。"""
    path = _task_path(run_id, task_id)
    with _lock:
        stages = load_task(run_id, task_id)
        stages[stage] = {
            "input_hash": digest,
            "output": output,
            "completed_at": _now(),
        }
        try:
            _write_json(path, {"run_id": run_id, "task_id": task_id, "stages": stages})
        except OSError:
            logger.warning("检查点写入失败，继续执行", exc_info=True)
