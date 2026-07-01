from ltr_reranker.data import generate_dataset
from ltr_reranker.metrics import ndcg_at_k
from ltr_reranker.model import RankNet
from ltr_reranker.rerank import bm25_ranking, reranked_ranking


def test_reranker_beats_bm25_on_a_query():
    ds = generate_dataset(seed=0)
    model = RankNet().fit(ds.train)
    cands = next(iter(ds.test.values()))
    bm25 = ndcg_at_k(bm25_ranking(cands), k=10)
    rer = ndcg_at_k(reranked_ranking(cands, model), k=10)
    assert rer >= bm25


def test_rankings_are_permutations_of_grades():
    ds = generate_dataset(seed=0)
    model = RankNet().fit(ds.train)
    cands = next(iter(ds.test.values()))
    grades = sorted(c.grade for c in cands)
    assert sorted(bm25_ranking(cands)) == grades
    assert sorted(reranked_ranking(cands, model)) == grades
