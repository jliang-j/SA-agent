"""评测指标：纯函数，便于单测和不调模型地复算。

判定口径刻意保持"机械可验证"：关键词、引用来源、缺口是否为空。
语义是否真的支持结论，仍需人工复核，报告里会明确标注。
"""

import re

from sa_agent.eval.dataset import Case


_SPACE = re.compile(r"[\s,，]+")


def normalize(text: str) -> str:
    """去掉空白与千分位逗号，让 "1.2 万亿元" 与 "1.2万亿元" 可比。"""
    return _SPACE.sub("", text or "").lower()


def key_point_hit(key_point: str, text: str) -> bool:
    """`a|b` 表示任一写法命中即可。"""
    target = normalize(text)
    return any(alt and normalize(alt) in target for alt in key_point.split("|"))


def finding_text(report: dict) -> str:
    """只取概述与结论；资料缺口不能算作回答了问题。"""
    lines = [report.get("summary", "")]
    lines.extend(item.get("text", "") for item in report.get("findings") or [])
    return " ".join(lines)


def cited_sources(report: dict, evidence: list[dict]) -> set[str]:
    """结论实际引用到的来源；未被引用的证据不计入。"""
    cited = {ref for item in report.get("findings") or [] for ref in item.get("evidence_ids") or []}
    return {str(item.get("source", "")) for item in evidence if item.get("id") in cited}


def gold_hit(case: Case, tasks: list[dict]) -> bool | None:
    """检索是否命中 golden 片段；没有 gold 的用例返回 None。"""
    if not case.gold:
        return None
    retrieved = [
        item
        for task in tasks
        for item in (task.get("retrieval") or {}).get("results") or []
    ]
    for gold in case.gold:
        matched = any(
            normalize(str(item.get("source", ""))) == normalize(gold["source"])
            and normalize(gold["keyword"]) in normalize(str(item.get("content", "")))
            for item in retrieved
        )
        if not matched:
            return False
    return True


def grounding(tasks: list[dict]) -> float | None:
    """证据落地率：通过机械核验的事实 / 提取出的事实。"""
    extracted = passed = 0
    for task in tasks:
        facts = (task.get("verification") or {}).get("facts") or []
        extracted += len(facts)
        passed += sum(item.get("status") == "passed" for item in facts)
    return passed / extracted if extracted else None


def is_pass(case: Case, report: dict, evidence: list[dict], tasks: list[dict]) -> bool:
    """按类别判定一条用例是否达到期望行为。"""
    findings = report.get("findings") or []
    if not case.answerable:
        return not findings and bool(report.get("gaps"))

    if not findings:
        return False
    text = finding_text(report)
    if any(not key_point_hit(point, text) for point in case.key_points):
        return False
    if case.require_gaps and not report.get("gaps"):
        return False

    sources = " ".join(cited_sources(report, evidence))
    if any(needle not in sources for needle in case.sources_include):
        return False
    if any(needle in sources for needle in case.sources_exclude):
        return False
    return True
