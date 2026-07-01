from ltr_reranker.metrics import average_precision, dcg, mean_ndcg, ndcg_at_k


def test_ndcg_perfect_order_is_one():
    assert ndcg_at_k([2, 1, 0], k=3) == 1.0


def test_ndcg_penalizes_bad_order():
    good = ndcg_at_k([2, 1, 0], k=3)
    bad = ndcg_at_k([0, 1, 2], k=3)
    assert bad < good


def test_dcg_matches_formula():
    # single grade-2 item at rank 1: (2^2 - 1)/log2(2) = 3
    assert abs(dcg([2]) - 3.0) < 1e-9


def test_average_precision():
    # relevant items at ranks 1 and 3: (1/1 + 2/3) / 2
    assert abs(average_precision([1, 0, 1]) - (1.0 + 2 / 3) / 2) < 1e-9
    assert average_precision([0, 0, 0]) == 0.0


def test_mean_ndcg_over_rankings():
    assert mean_ndcg([[2, 1, 0], [2, 1, 0]], k=3) == 1.0
