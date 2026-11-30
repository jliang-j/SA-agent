"""逐条执行评测用例，产出可汇总的单条结果。"""

import time
from dataclasses import dataclass, field

from sa_agent.eval import metrics
from sa_agent.eval.dataset import Case
from sa_agent.workflows.agent import run_agent


@dataclass
class CaseResult:
    """一条用例的执行结果；指标在结果上就地计算，便于报告直接使用。"""

    case: Case
    skipped: bool = False
    skip_reason: str = ""
    error: str = ""
    duration_ms: float = 0.0
    report: dict = field(default_factory=dict)
    evidence: list = field(default_factory=list)
    tasks: list = field(default_factory=list)
    trace_id: str = ""
    passed: bool = False
    gold_hit: bool | None = None
    grounding: float | None = None

    @property
    def usable(self) -> bool:
        """是否真的跑完并拿到结果。"""
        return not self.skipped and not self.error


def run_case(case: Case, vector_store, k: int) -> CaseResult:
    """执行单条用例；异常被记录而不是中断整轮评测。"""
    started = time.perf_counter()
    try:
        payload = run_agent(vector_store, case.question, k=k)
    except Exception as exc:
        return CaseResult(
            case=case,
            error=f"{type(exc).__name__}: {exc}",
            duration_ms=round((time.perf_counter() - started) * 1000, 1),
        )

    result = CaseResult(
        case=case,
        duration_ms=round((time.perf_counter() - started) * 1000, 1),
        report=payload.get("report") or {},
        evidence=payload.get("evidence") or [],
        tasks=payload.get("tasks") or [],
        trace_id=str(payload.get("trace_id") or ""),
    )
    result.passed = metrics.is_pass(case, result.report, result.evidence, result.tasks)
    result.gold_hit = metrics.gold_hit(case, result.tasks)
    result.grounding = metrics.grounding(result.tasks)
    return result


def run_all(cases: list[Case], vector_store, k: int, available: set[str], sleep: float = 0.0) -> list[CaseResult]:
    """按顺序执行用例；缺少资料的用例标记为跳过而不是失败。"""
    results: list[CaseResult] = []
    for case in cases:
        missing = [name for name in case.referenced_files() if name not in available]
        if missing:
            results.append(CaseResult(
                case=case,
                skipped=True,
                skip_reason=f"缺少资料：{'、'.join(sorted(missing))}",
            ))
            continue
        results.append(run_case(case, vector_store, k))
        if sleep:
            time.sleep(sleep)
    return results
