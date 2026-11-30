"""命令行入口：python -m sa_agent.eval run --limit 3"""

import argparse
from datetime import datetime
from pathlib import Path

from sa_agent.config import settings
from sa_agent.embeddings import create_embeddings
from sa_agent.eval import dataset, report, runner
from sa_agent.retrieval.store import create_persistent_vector_store


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m sa_agent.eval")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="执行评测集并生成 Markdown 报告")
    run.add_argument("--cases", default="eval/cases.yaml")
    run.add_argument("--limit", type=int, default=0, help="只跑前 N 条")
    run.add_argument("--only", default="", help="只跑指定 id，逗号分隔")
    run.add_argument("--k", type=int, default=0, help="覆盖评测集里的默认 k")
    run.add_argument("--out", default="eval/reports", help="报告输出目录")
    run.add_argument("--sleep", type=float, default=0.0, help="用例之间的间隔秒数")
    return parser


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    data = dataset.load(args.cases)

    cases = data.cases
    if args.only:
        wanted = {item.strip() for item in args.only.split(",") if item.strip()}
        cases = [case for case in cases if case.id in wanted]
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        print("没有匹配的用例")
        return 2

    root = Path("data/documents")
    available = {path.name for path in root.iterdir() if path.is_file()} if root.is_dir() else set()
    missing = dataset.missing_documents(data, root)
    if missing:
        print(f"注意：评测集声明了 {len(missing)} 份资料但目录里不存在，相关用例会被跳过。")

    k = args.k or data.default_k
    vector_store = create_persistent_vector_store(
        persist_directory="data/chroma",
        collection_name="industry_documents",
        embeddings=create_embeddings(),
    )

    print(f"开始评测：{len(cases)} 条，k={k}，对话模型={settings.model}")
    results = runner.run_all(cases, vector_store, k, available, sleep=args.sleep)
    summary = report.summarize(results)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{datetime.now():%Y-%m-%d-%H%M}.md"
    path.write_text(report.render(results, summary, {"k": k, "cases": args.cases}), encoding="utf-8")

    print(
        f"通过 {summary['passed']} / {summary['ran']}，"
        f"异常 {summary['errors']}，跳过 {summary['skipped']}，"
        f"通过率 {summary['pass_rate'] * 100:.1f}%"
    )
    print(f"报告：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
