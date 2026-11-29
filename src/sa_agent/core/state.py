"""阶段检查点：把每个阶段的输出与输入指纹落盘，支持失败后的幂等续跑。

只复用输入指纹一致的阶段：输入变了（例如换了 k，或资料变化导致检索结果不同），
旧输出会被忽略并重新执行，避免把过期结果当成新结果。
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


def new_run_id() -> str:
    """生成运行编号；恢复接口按此编号查找检查点。"""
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


def _task_path(run_id: str, task_id: str) -> Path:
    return RUNS_DIR / _safe_id(run_id) / "tasks" / f"{_safe_id(task_id)}.json"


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
    try:
        with _lock:
            stages = load_task(run_id, task_id)
            stages[stage] = {
                "input_hash": digest,
                "output": output,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.parent / f".{path.name}.tmp"
            temp.write_text(
                json.dumps(
                    {"run_id": run_id, "task_id": task_id, "stages": stages},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            temp.replace(path)
    except OSError:
        logger.warning("检查点写入失败，继续执行", exc_info=True)
