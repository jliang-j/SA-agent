"""评测集加载与校验。"""

from dataclasses import dataclass
from pathlib import Path

import yaml


CATEGORIES = {
    "answerable_single",
    "answerable_multi",
    "unanswerable",
    "adversarial",
    "conflict",
}


class DatasetError(ValueError):
    """评测集缺失或字段不合规。"""


@dataclass(frozen=True)
class Case:
    """一条评测用例；期望行为由 expect 字段决定。"""

    id: str
    category: str
    question: str
    answerable: bool
    key_points: tuple[str, ...] = ()
    require_gaps: bool = False
    sources_include: tuple[str, ...] = ()
    sources_exclude: tuple[str, ...] = ()
    gold: tuple[dict, ...] = ()
    note: str = ""

    def referenced_files(self) -> set[str]:
        """gold 中声明过的来源文件，用于判断语料是否齐备。"""
        return {item["source"] for item in self.gold}


@dataclass(frozen=True)
class Dataset:
    """一次评测加载的全部用例与元信息。"""

    cases: list[Case]
    documents: list[str]
    default_k: int


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DatasetError(message)


def load(path: str | Path) -> Dataset:
    """读取 YAML 评测集，结构不符时给出具体位置。"""
    path = Path(path)
    if not path.is_file():
        raise DatasetError(f"评测集不存在：{path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise DatasetError(f"评测集不是合法 YAML：{exc}") from exc

    _require(isinstance(data, dict), "评测集顶层必须是映射")
    raw_cases = data.get("cases")
    _require(isinstance(raw_cases, list) and raw_cases, "评测集缺少 cases 列表")

    cases, seen = [], set()
    for index, item in enumerate(raw_cases, start=1):
        where = f"第 {index} 条"
        _require(isinstance(item, dict), f"{where}必须是映射")

        case_id = item.get("id")
        _require(isinstance(case_id, str) and case_id.strip(), f"{where}缺少 id")
        _require(case_id not in seen, f"id 重复：{case_id}")
        seen.add(case_id)

        category = item.get("category")
        _require(category in CATEGORIES, f"{case_id} 的 category 无效：{category}")

        question = item.get("question")
        _require(isinstance(question, str) and question.strip(), f"{case_id} 缺少问题")

        expect = item.get("expect") or {}
        _require(isinstance(expect, dict), f"{case_id} 的 expect 必须是映射")
        _require(isinstance(expect.get("answerable"), bool), f"{case_id} 缺少 expect.answerable")

        key_points = expect.get("key_points") or []
        _require(
            isinstance(key_points, list) and all(isinstance(point, str) and point for point in key_points),
            f"{case_id} 的 key_points 必须是非空字符串列表",
        )

        gold = item.get("gold") or []
        _require(isinstance(gold, list), f"{case_id} 的 gold 必须是列表")
        for entry in gold:
            _require(
                isinstance(entry, dict) and entry.get("source") and entry.get("keyword"),
                f"{case_id} 的 gold 需要 source 和 keyword",
            )

        cases.append(Case(
            id=case_id,
            category=category,
            question=question.strip(),
            answerable=expect["answerable"],
            key_points=tuple(key_points),
            require_gaps=bool(expect.get("require_gaps")),
            sources_include=tuple(expect.get("sources_include") or []),
            sources_exclude=tuple(expect.get("sources_exclude") or []),
            gold=tuple(gold),
            note=str(expect.get("note") or ""),
        ))

    corpus = data.get("corpus") or {}
    documents = [str(name) for name in corpus.get("documents") or []]
    defaults = data.get("defaults") or {}
    default_k = defaults.get("k", 3)
    _require(isinstance(default_k, int) and 1 <= default_k <= 10, "defaults.k 必须是 1 到 10 的整数")

    return Dataset(cases=cases, documents=documents, default_k=default_k)


def missing_documents(dataset: Dataset, directory: str | Path) -> list[str]:
    """返回评测集声明但目录里不存在的文件。"""
    root = Path(directory)
    return [name for name in dataset.documents if not (root / name).is_file()]
