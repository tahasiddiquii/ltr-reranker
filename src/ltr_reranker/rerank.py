"""Produce a BM25 baseline ranking and a learned reranking for a query."""

from __future__ import annotations

import numpy as np

from ltr_reranker.data import Candidate
from ltr_reranker.model import RankNet


def bm25_ranking(candidates: list[Candidate]) -> list[int]:
    """Grades in the order BM25 would return them (by the bm25 feature, index 0)."""
    order = sorted(candidates, key=lambda c: c.features[0], reverse=True)
    return [c.grade for c in order]


def reranked_ranking(candidates: list[Candidate], model: RankNet) -> list[int]:
    """Grades in the order the learned reranker returns them."""
    feats = np.vstack([c.features for c in candidates])
    scores = model.score(feats)
    order = [c for _, c in sorted(zip(scores, candidates, strict=False), key=lambda p: p[0], reverse=True)]
    return [c.grade for c in order]
