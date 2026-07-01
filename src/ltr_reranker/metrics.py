"""Ranking metrics: nDCG and average precision, from scratch."""

from __future__ import annotations

import math


def dcg(grades: list[int], k: int | None = None) -> float:
    if k is not None:
        grades = grades[:k]
    return sum((2**g - 1) / math.log2(rank + 2) for rank, g in enumerate(grades))


def ndcg_at_k(ranked_grades: list[int], k: int = 10) -> float:
    ideal = sorted(ranked_grades, reverse=True)
    idcg = dcg(ideal, k)
    return 0.0 if idcg == 0 else dcg(ranked_grades, k) / idcg


def average_precision(ranked_grades: list[int]) -> float:
    """Treat grade > 0 as relevant."""
    relevant = [1 if g > 0 else 0 for g in ranked_grades]
    total_relevant = sum(relevant)
    if total_relevant == 0:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for i, rel in enumerate(relevant, start=1):
        if rel:
            hits += 1
            precision_sum += hits / i
    return precision_sum / total_relevant


def mean_ndcg(rankings: list[list[int]], k: int = 10) -> float:
    return 0.0 if not rankings else sum(ndcg_at_k(r, k) for r in rankings) / len(rankings)


def mean_ap(rankings: list[list[int]]) -> float:
    return 0.0 if not rankings else sum(average_precision(r) for r in rankings) / len(rankings)
