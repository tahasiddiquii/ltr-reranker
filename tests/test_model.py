from ltr_reranker.data import generate_dataset
from ltr_reranker.model import RankNet


def test_learns_positive_title_weight():
    ds = generate_dataset(seed=0)
    model = RankNet().fit(ds.train)
    weights = model.weights()
    assert weights["title_match"] > 0
    # title match is the signal BM25 misses; it should carry real weight
    assert weights["title_match"] >= weights["len_norm"]


def test_scores_relevant_above_irrelevant():
    ds = generate_dataset(seed=0)
    model = RankNet().fit(ds.train)
    cands = next(iter(ds.test.values()))
    scores = model.score(_matrix(cands))
    grade2 = max(s for s, c in zip(scores, cands, strict=False) if c.grade == 2)
    grade0 = max(s for s, c in zip(scores, cands, strict=False) if c.grade == 0)
    assert grade2 > grade0


def _matrix(cands):
    import numpy as np

    return np.vstack([c.features for c in cands])
