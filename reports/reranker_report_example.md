# Learning-to-rank reranker: results

Trained on training queries, evaluated on 4 held-out queries.

| metric | BM25 baseline | learned reranker |
| --- | --- | --- |
| nDCG@10 | 0.763 | **1.0** |
| MAP | 0.939 | 1.0 |

nDCG gain: **+0.237** (gate: >= 0.03)

**gate: PASS**

Learned feature weights: bm25=0.696, title_match=3.953, body_hits=0.787, term_freq=0.558, len_norm=0.158

The reranker wins because relevance depends on more than body BM25. A title-only match is highly relevant yet scores zero under body BM25; the model learns a large weight on `title_match` and promotes those documents, which is what lifts nDCG.
