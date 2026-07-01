from ltr_reranker.evals import MIN_NDCG_GAIN, render_markdown, run_eval


def test_gate_passes():
    report = run_eval()
    assert report.rerank_ndcg >= 0.90
    assert report.ndcg_gain >= MIN_NDCG_GAIN
    assert report.rerank_map >= report.bm25_map
    assert report.passed


def test_reranker_beats_bm25():
    report = run_eval()
    assert report.rerank_ndcg > report.bm25_ndcg


def test_markdown_reports_gate():
    md = render_markdown(run_eval())
    assert "gate: PASS" in md
    assert "nDCG" in md
