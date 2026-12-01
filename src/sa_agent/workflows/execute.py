import contextvars
from concurrent.futures import ThreadPoolExecutor

from sa_agent.core import state
from sa_agent.core.trace import span
from sa_agent.schemas import Plan, Task
from sa_agent.skills.extract import run_extract
from sa_agent.skills.retrieve import run_retrieval
from sa_agent.skills.verify import run_verify


STAGES = ("retrieve", "extract", "verify")
MAX_PARALLEL_TASKS = 2


def _result_count(value) -> int | None:
    """取阶段产出的条目数，便于在看板上区分"空结果"与"未执行"。"""
    if not isinstance(value, dict):
        return None
    for key in ("results", "facts"):
        items = value.get(key)
        if isinstance(items, list):
            return len(items)
    return None


def run_task(vector_store, task: Task, k: int, run_id: str | None = None) -> dict:
    """顺序执行检索、提取、核验；任一阶段失败后，后续阶段标记为跳过。

    传入 run_id 时按输入指纹复用检查点，使续跑幂等。
    """
    states = {stage: "pending" for stage in STAGES}
    outputs = {"retrieval": None, "extraction": None, "verification": None}
    error = None

    with span("task", task_id=task.id, query=task.query) as task_span:

        def step(name: str, inputs: dict, call):
            """执行一个阶段并记录状态；前序已失败时不再调用，检查点命中则复用。"""
            nonlocal error
            if error is not None:
                states[name] = "skipped"
                return None

            digest = state.input_hash(inputs) if run_id else ""
            cached = state.read_stage(run_id, task.id, name, digest) if run_id else None
            if cached is not None:
                with span(name, task_id=task.id, cached=True):
                    pass
                states[name] = "cached"
                return cached

            try:
                with span(name, task_id=task.id) as stage_span:
                    value = call()
                    stage_span.set(result_count=_result_count(value))
            except Exception as exc:
                states[name] = "failed"
                error = exc
                return None

            states[name] = "success"
            if run_id:
                state.write_stage(run_id, task.id, name, digest, value)
            return value

        outputs["retrieval"] = step(
            "retrieve", {"query": task.query, "k": k},
            lambda: run_retrieval(vector_store, task.query, k),
        )
        # 检索保留查询词；提取依据完整研究目标，不修改上游结果。
        outputs["extraction"] = step(
            "extract", {"goal": task.goal, "retrieval": outputs["retrieval"]},
            lambda: run_extract({**outputs["retrieval"], "question": task.goal}),
        )
        outputs["verification"] = step(
            "verify", {"extraction": outputs["extraction"], "retrieval": outputs["retrieval"]},
            lambda: run_verify(
                extracted=outputs["extraction"], retrieved=outputs["retrieval"],
            ),
        )

        verification = outputs["verification"] or {}
        if error is not None:
            task_span.mark_failed(type(error).__name__)
            task_status = "failed"
        elif verification.get("failed_count", 0):
            # 分支跑完了，但存在未通过核验的事实，不能算成功。
            task_status = "needs_review"
        else:
            task_status = "success"

    return {
        **task.model_dump(),
        "status": task_status,
        "stages": states,
        "error": None if error is None else {"type": type(error).__name__, "message": str(error)},
        **outputs,
    }


def run_tasks(vector_store, plan: dict, k: int = 3, run_id: str | None = None) -> dict:
    """并行执行一轮计划中的独立任务，单任务失败不影响其他任务。"""
    checked = Plan.model_validate(plan)
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 10:
        raise ValueError("k 必须是 1 到 10 之间的整数")

    with span("run_tasks", task_count=len(checked.tasks)):
        # 线程池不继承上下文，每个任务复制一份，父 span 才能正确关联。
        contexts = [contextvars.copy_context() for _ in checked.tasks]
        with ThreadPoolExecutor(max_workers=MAX_PARALLEL_TASKS) as pool:
            futures = [
                pool.submit(context.run, run_task, vector_store, task, k, run_id)
                for context, task in zip(contexts, checked.tasks)
            ]
            tasks = [future.result() for future in futures]

    return {"tasks": tasks}
