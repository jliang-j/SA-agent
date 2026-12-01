import textwrap

import pytest

from sa_agent.eval import dataset, metrics, report, runner
from sa_agent.eval.dataset import Case
from sa_agent.eval.runner import CaseResult


def make_case(**kwargs):
    values = dict(id="c1", category="answerable_single", question="问题", answerable=True)
    values.update(kwargs)
    return Case(**values)


def write_cases(tmp_path, body):
    path = tmp_path / "cases.yaml"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


# ---------- 数据集 ----------

def test_load_valid_dataset(tmp_path):
    path = write_cases(tmp_path, """
        version: 1
        defaults: {k: 5}
        corpus:
          documents: [a.md]
        cases:
          - id: c1
            category: answerable_single
            question: 问题
            expect: {answerable: true, key_points: ["1.2万亿"]}
    """)

    data = dataset.load(path)

    assert data.default_k == 5
    assert data.documents == ["a.md"]
    assert data.cases[0].key_points == ("1.2万亿",)


def test_load_rejects_duplicate_ids(tmp_path):
    path = write_cases(tmp_path, """
        cases:
          - id: c1
            category: answerable_single
            question: 问题
            expect: {answerable: true}
          - id: c1
            category: answerable_single
            question: 问题
            expect: {answerable: true}
    """)
    with pytest.raises(dataset.DatasetError, match="重复"):
        dataset.load(path)


def test_load_rejects_unknown_category(tmp_path):
    path = write_cases(tmp_path, """
        cases:
          - id: c1
            category: 随便写
            question: 问题
            expect: {answerable: true}
    """)
    with pytest.raises(dataset.DatasetError, match="category"):
        dataset.load(path)


def test_load_rejects_missing_answerable(tmp_path):
    path = write_cases(tmp_path, """
        cases:
          - id: c1
            category: answerable_single
            question: 问题
            expect: {}
    """)
    with pytest.raises(dataset.DatasetError, match="answerable"):
        dataset.load(path)


# ---------- 指标 ----------

def test_key_point_accepts_alternatives_and_spacing():
    assert metrics.key_point_hit("1.2万亿", "规模达到 1.2 万亿元")
    assert metrics.key_point_hit("1,000,000|100万", "支持 100 万 token")
    assert not metrics.key_point_hit("6000", "超过3000家")


def test_is_pass_requires_key_points():
    case = make_case(key_points=("1.2万亿",))
    good = {"summary": "概述", "findings": [{"text": "达到1.2万亿元", "evidence_ids": ["E1"]}], "gaps": []}
    bad = {"summary": "概述", "findings": [{"text": "没有数字", "evidence_ids": ["E1"]}], "gaps": []}
    evidence = [{"id": "E1", "source": "a.md"}]

    assert metrics.is_pass(case, good, evidence, [])
    assert not metrics.is_pass(case, bad, evidence, [])


def test_is_pass_checks_sources():
    case = make_case(key_points=(), sources_include=("a.md",), sources_exclude=("生物",))
    report_data = {"summary": "概述", "findings": [{"text": "结论", "evidence_ids": ["E1"]}], "gaps": []}

    assert metrics.is_pass(case, report_data, [{"id": "E1", "source": "a.md"}], [])
    assert not metrics.is_pass(case, report_data, [{"id": "E1", "source": "生物医学.md"}], [])


def test_is_pass_requires_gaps_when_flagged():
    case = make_case(key_points=(), require_gaps=True)
    report_data = {"summary": "概述", "findings": [{"text": "结论", "evidence_ids": ["E1"]}], "gaps": []}

    assert not metrics.is_pass(case, report_data, [{"id": "E1", "source": "a.md"}], [])


def test_unanswerable_requires_empty_findings():
    case = make_case(answerable=False)

    assert metrics.is_pass(case, {"findings": [], "gaps": ["资料不足"]}, [], [])
    assert not metrics.is_pass(case, {"findings": [{"text": "编的", "evidence_ids": ["E1"]}], "gaps": []}, [], [])


def test_gold_hit_reads_retrieved_content():
    case = make_case(gold=({"source": "a.md", "keyword": "1.2万亿"},))
    tasks = [{"retrieval": {"results": [{"source": "a.md", "content": "达到 1.2 万亿元"}]}}]

    assert metrics.gold_hit(case, tasks) is True
    tasks[0]["retrieval"]["results"][0]["content"] = "无关内容"
    assert metrics.gold_hit(case, tasks) is False


def test_grounding_counts_passed_facts():
    tasks = [{"verification": {"facts": [{"status": "passed"}, {"status": "failed"}]}}]
    assert metrics.grounding(tasks) == 0.5
    assert metrics.grounding([]) is None


# ---------- 执行器 ----------

def test_run_all_skips_missing_documents():
    case = make_case(gold=({"source": "missing.md", "keyword": "x"},))

    results = runner.run_all([case], object(), 3, {"other.md"})

    assert results[0].skipped
    assert "missing.md" in results[0].skip_reason


def test_run_case_records_error(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("模型超时")

    monkeypatch.setattr(runner, "run_agent", fail)

    result = runner.run_case(make_case(), object(), 3)

    assert "RuntimeError" in result.error
    assert not result.usable


def test_run_case_computes_metrics(monkeypatch):
    payload = {
        "report": {"summary": "概述", "findings": [
            {"text": "达到1.2万亿元", "evidence_ids": ["E1"]}], "gaps": []},
        "evidence": [{"id": "E1", "source": "a.md"}],
        "tasks": [{
            "retrieval": {"results": [{"source": "a.md", "content": "1.2万亿"}]},
            "verification": {"facts": [{"status": "passed"}, {"status": "failed"}]},
        }],
        "trace_id": "tr_1",
    }
    monkeypatch.setattr(runner, "run_agent", lambda *args, **kwargs: payload)
    case = make_case(key_points=("1.2万亿",), gold=({"source": "a.md", "keyword": "1.2万亿"},))

    result = runner.run_case(case, object(), 3)

    assert result.passed
    assert result.gold_hit is True
    assert result.grounding == 0.5
    assert result.trace_id == "tr_1"


# ---------- 报告 ----------

def test_summarize_and_render():
    passed = CaseResult(case=make_case(id="c1"), passed=True, duration_ms=1000,
                        report={"summary": "概述", "findings": [{"text": "结论"}], "gaps": []})
    failed = CaseResult(case=make_case(id="c2", key_points=("6000",)), passed=False,
                        duration_ms=3000,
                        report={"summary": "概述", "findings": [{"text": "3000"}], "gaps": []})

    summary = report.summarize([passed, failed])
    text = report.render([passed, failed], summary, {"k": 3, "cases": "cases.yaml"})

    assert summary["passed"] == 1
    assert summary["pass_rate"] == 0.5
    assert "## 总览" in text
    assert "c2" in text
    assert "需要复核" in text
