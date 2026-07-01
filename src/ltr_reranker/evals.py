"""Evaluation harness and CI gate for the reranker.

The model trains on the training queries and is measured on held-out queries it
never saw. The gate requires the learned reranking to beat the BM25 baseline on
nDCG by a real margin and to not lose on MAP. The win comes from a signal BM25
cannot use: a title-only match is highly relevant but scores zero under body BM25,
and the reranker learns to weight it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ltr_reranker.data import generate_dataset
from ltr_reranker.metrics import mean_ap, mean_ndcg
from ltr_reranker.model import RankNet
from ltr_reranker.rerank import bm25_ranking, reranked_ranking

K = 10
MIN_NDCG_GAIN = 0.03
MIN_RERANK_NDCG = 0.90


@dataclass
class EvalReport:
    test_queries: int
    bm25_ndcg: float
    rerank_ndcg: float
    bm25_map: float
    rerank_map: float
    weights: dict[str, float] = field(default_factory=dict)

    @property
    def ndcg_gain(self) -> float:
        return self.rerank_ndcg - self.bm25_ndcg

    @property
    def passed(self) -> bool:
        return (
            self.ndcg_gain >= MIN_NDCG_GAIN
            and self.rerank_ndcg >= MIN_RERANK_NDCG
            and self.rerank_map >= self.bm25_map
        )

    def as_dict(self) -> dict:
        d = asdict(self)
        for k in ("bm25_ndcg", "rerank_ndcg", "bm25_map", "rerank_map"):
            d[k] = round(d[k], 3)
        d["ndcg_gain"] = round(self.ndcg_gain, 3)
        d["weights"] = {k: round(v, 3) for k, v in self.weights.items()}
        d["passed"] = self.passed
        return d


def run_eval(seed: int = 0) -> EvalReport:
    ds = generate_dataset(seed=seed)
    model = RankNet().fit(ds.train)

    bm25_rankings = [bm25_ranking(cands) for cands in ds.test.values()]
    rerank_rankings = [reranked_ranking(cands, model) for cands in ds.test.values()]

    return EvalReport(
        test_queries=len(ds.test),
        bm25_ndcg=mean_ndcg(bm25_rankings, K),
        rerank_ndcg=mean_ndcg(rerank_rankings, K),
        bm25_map=mean_ap(bm25_rankings),
        rerank_map=mean_ap(rerank_rankings),
        weights=model.weights(),
    )


def render_markdown(report: EvalReport) -> str:
    d = report.as_dict()
    weights = ", ".join(f"{k}={v}" for k, v in d["weights"].items())
    lines = [
        "# Learning-to-rank reranker: results",
        "",
        f"Trained on training queries, evaluated on {report.test_queries} held-out queries.",
        "",
        "| metric | BM25 baseline | learned reranker |",
        "| --- | --- | --- |",
        f"| nDCG@{K} | {d['bm25_ndcg']} | **{d['rerank_ndcg']}** |",
        f"| MAP | {d['bm25_map']} | {d['rerank_map']} |",
        "",
        f"nDCG gain: **+{d['ndcg_gain']}** (gate: >= {MIN_NDCG_GAIN})",
        "",
        f"**gate: {'PASS' if report.passed else 'FAIL'}**",
        "",
        f"Learned feature weights: {weights}",
        "",
        "The reranker wins because relevance depends on more than body BM25. A "
        "title-only match is highly relevant yet scores zero under body BM25; the "
        "model learns a large weight on `title_match` and promotes those documents, "
        "which is what lifts nDCG.",
    ]
    return "\n".join(lines) + "\n"
