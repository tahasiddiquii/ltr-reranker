"""Command line interface: demo, eval, weights."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from ltr_reranker.data import generate_dataset
from ltr_reranker.evals import K, render_markdown, run_eval
from ltr_reranker.model import RankNet
from ltr_reranker.rerank import bm25_ranking, reranked_ranking

console = Console()


def cmd_demo(args: argparse.Namespace) -> int:
    report = run_eval()
    d = report.as_dict()
    table = Table(title="BM25 baseline vs learned reranker", show_lines=True)
    table.add_column("metric")
    table.add_column("BM25")
    table.add_column("reranker")
    table.add_row(f"nDCG@{K}", str(d["bm25_ndcg"]), str(d["rerank_ndcg"]))
    table.add_row("MAP", str(d["bm25_map"]), str(d["rerank_map"]))
    console.print(table)
    console.print(f"nDCG gain: +{d['ndcg_gain']}")

    ds = generate_dataset()
    model = RankNet().fit(ds.train)
    qid = next(iter(ds.test))
    cands = ds.test[qid]
    console.print("\nexample held-out query grades in ranked order (2 = title hit, 1 = body, 0 = none):")
    console.print(f"  BM25:     {bm25_ranking(cands)}")
    console.print(f"  reranker: {reranked_ranking(cands, model)}")
    console.print(f"\nlearned weights: {d['weights']}")
    return 0


def cmd_weights(args: argparse.Namespace) -> int:
    ds = generate_dataset()
    model = RankNet().fit(ds.train)
    table = Table(title="Learned reranker weights (standardized features)")
    table.add_column("feature")
    table.add_column("weight")
    for name, w in model.weights().items():
        table.add_row(name, f"{w:.3f}")
    console.print(table)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    report = run_eval()
    d = report.as_dict()
    table = Table(title="Reranker gate")
    table.add_column("metric")
    table.add_column("value")
    table.add_column("gate")
    table.add_row("rerank_ndcg", str(d["rerank_ndcg"]), ">= 0.90")
    table.add_row("bm25_ndcg", str(d["bm25_ndcg"]), "reference")
    table.add_row("ndcg_gain", str(d["ndcg_gain"]), ">= 0.03")
    table.add_row("rerank_map", str(d["rerank_map"]), ">= bm25_map")
    table.add_row("bm25_map", str(d["bm25_map"]), "reference")
    console.print(table)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(render_markdown(report))
        console.print(f"wrote {args.report}")
    if report.passed:
        console.print("[bold green]gate: PASS[/bold green]")
        return 0
    console.print("[bold red]gate: FAIL[/bold red]")
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rerank", description="A learning-to-rank reranker over BM25.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="BM25 vs learned reranker, with an example query")
    sub.add_parser("weights", help="show the learned feature weights")
    p_eval = sub.add_parser("eval", help="run the gate")
    p_eval.add_argument("--report", default="reports/reranker_report_example.md")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {"demo": cmd_demo, "weights": cmd_weights, "eval": cmd_eval}
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
