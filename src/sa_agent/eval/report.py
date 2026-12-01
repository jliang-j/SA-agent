"""把评测结果渲染为 Markdown 报告。"""

from datetime import datetime

from sa_agent.config import settings


CATEGORY_LABELS = {
    "answerable_single": "单源可答",
    "answerable_multi": "多处证据",
    "unanswerable": "资料不足",
    "adversarial": "对抗",
    "conflict": "口径冲突",
}


def _percentile(values: list[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * ratio)))
    return ordered[index]


def summarize(results) -> dict:
    """汇总通过率与分层指标。"""
    ran = [item for item in results if item.usable]
    passed = sum(item.passed for item in ran)

    by_category: dict[str, dict] = {}
    for item in ran:
        bucket = by_category.setdefault(item.case.category, {"total": 0, "passed": 0})
        bucket["total"] += 1
        bucket["passed"] += int(item.passed)

    latencies = [item.duration_ms for item in ran]
    gold = [item.gold_hit for item in ran if item.gold_hit is not None]
    grounding = [item.grounding for item in ran if item.grounding is not None]

    return {
        "total": len(results),
        "ran": len(ran),
        "passed": passed,
        "failed": len(ran) - passed,
        "errors": sum(1 for item in results if item.error),
        "skipped": sum(1 for item in results if item.skipped),
        "pass_rate": passed / len(ran) if ran else 0.0,
        "by_category": by_category,
        "hit_rate": sum(gold) / len(gold) if gold else 0.0,
        "grounding_rate": sum(grounding) / len(grounding) if grounding else 0.0,
        "p95_ms": _percentile(latencies, 0.95),
        "avg_ms": sum(latencies) / len(latencies) if latencies else 0.0,
    }


def _fmt_rate(value: float) -> str:
    return f"{value * 100:.1f}%"


def render(results, summary: dict, meta: dict) -> str:
    """生成完整报告文本。"""
    lines = [
        f"# 评测报告 {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"- 用例文件：`{meta.get('cases', 'eval/cases.yaml')}`",
        f"- 检索片段数 k：{meta.get('k', 3)}",
        f"- 对话模型：`{settings.model}`",
        f"- 向量模型：`{settings.embedding_model}`",
        "",
        "## 总览",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 执行用例 | {summary['ran']} |",
        f"| 通过 / 失败 | {summary['passed']} / {summary['failed']} |",
        f"| 通过率 | {_fmt_rate(summary['pass_rate'])} |",
        f"| 检索命中率 | {_fmt_rate(summary['hit_rate'])} |",
        f"| 证据落地率 | {_fmt_rate(summary['grounding_rate'])} |",
        f"| 平均 / p95 延迟 | {summary['avg_ms'] / 1000:.1f}s / {summary['p95_ms'] / 1000:.1f}s |",
        f"| 跳过 / 异常 | {summary['skipped']} / {summary['errors']} |",
        "",
        "> 通过率基于关键词、引用来源与缺口是否为空判定，不判断语义是否真的支持结论；",
        "> 所以失败项需要人工复核，通过项也不等于结论正确。",
        "",
        "## 分类通过率",
        "",
        "| 类别 | 通过 / 总数 |",
        "|---|---|",
    ]
    for category, bucket in sorted(summary["by_category"].items()):
        label = CATEGORY_LABELS.get(category, category)
        lines.append(f"| {label} | {bucket['passed']} / {bucket['total']} |")

    lines.extend([
        "",
        "## 逐条结果",
        "",
        "| id | 类别 | 结果 | 命中 | 落地率 | 耗时 |",
        "|---|---|---|---|---|---|",
    ])
    for item in results:
        if item.skipped:
            verdict = f"跳过（{item.skip_reason}）"
        elif item.error:
            verdict = "异常"
        else:
            verdict = "通过" if item.passed else "未通过"
        hit = "—" if item.gold_hit is None else ("是" if item.gold_hit else "否")
        ground = "—" if item.grounding is None else _fmt_rate(item.grounding)
        lines.append(
            f"| {item.case.id} | {CATEGORY_LABELS.get(item.case.category, item.case.category)} "
            f"| {verdict} | {hit} | {ground} | {item.duration_ms / 1000:.1f}s |"
        )

    problems = [item for item in results if item.error or (item.usable and not item.passed)]
    if problems:
        lines.extend(["", "## 需要复核", ""])
        for item in problems:
            lines.append(f"### {item.case.id} · {CATEGORY_LABELS.get(item.case.category, item.case.category)}")
            lines.append("")
            lines.append(f"- 问题：{item.case.question}")
            if item.error:
                lines.append(f"- 异常：`{item.error}`")
            else:
                expected = "、".join(item.case.key_points) or "应明确说明资料缺口"
                lines.append(f"- 期望要点：{expected}")
                findings = item.report.get("findings") or []
                actual = "；".join(str(entry.get("text", "")) for entry in findings) or "（没有结论）"
                lines.append(f"- 实际结论：{actual}")
                if item.case.note:
                    lines.append(f"- 判定说明：{item.case.note}")
            lines.append("")

    return "\n".join(lines)
