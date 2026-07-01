# ltr-reranker

> **A learning-to-rank reranker that beats BM25, from scratch in numpy.** BM25
> scores lexical body matches only, but real relevance also depends on where a term
> matches. This trains a pairwise RankNet scorer over per-pair features on graded
> judgments, reranks candidates, and measures nDCG and MAP against a BM25 baseline
> on held-out queries. The learned reranking wins because it uses a signal BM25
> cannot: a title-only match is highly relevant yet scores zero under body BM25.

[![ci](https://github.com/tahasiddiquii/ltr-reranker/actions/workflows/ci.yml/badge.svg)](https://github.com/tahasiddiquii/ltr-reranker/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![numpy only](https://img.shields.io/badge/deps-numpy%20only-013243)
![license](https://img.shields.io/badge/license-MIT-green)

Retrieval rarely ends at BM25. The last stage of a real search or RAG pipeline is a
reranker that reorders the top candidates using more signals than a single lexical
score. This repo implements that stage the canonical way, pairwise learning to
rank, with the ranking metrics and an honest held-out comparison. It pairs with my
retrieval work.

## What this demonstrates

| Concept | Where |
| --- | --- |
| Okapi BM25 as a feature over document bodies | [data.py](src/ltr_reranker/data.py) |
| Graded relevance judgments (title / body / none) | [data.py](src/ltr_reranker/data.py) |
| Pairwise RankNet scorer, trained by gradient descent | [model.py](src/ltr_reranker/model.py) |
| nDCG and MAP implemented from scratch | [metrics.py](src/ltr_reranker/metrics.py) |
| Held-out reranking measured against a BM25 baseline | [evals.py](src/ltr_reranker/evals.py) |

## Quickstart

```bash
make dev            # venv + install -e ".[dev]"

rerank demo         # BM25 vs learned reranker, with an example query
rerank weights      # the learned feature weights
rerank eval         # the gate
```

No keys, no downloads. The dataset is generated from fixed seeds and training is a
few hundred steps of gradient descent on CPU.

## Results

`rerank eval` trains on the training queries and scores held-out ones
([report](reports/reranker_report_example.md)):

| metric | BM25 baseline | learned reranker |
| --- | --- | --- |
| nDCG@10 | 0.763 | **1.000** |
| MAP | 0.939 | 1.000 |

nDCG gain: **+0.237** (gate: >= 0.03). The learned weights explain the win: the
reranker puts a large weight on `title_match`, the exact signal body BM25 ignores,
so it promotes the title-only documents that are highly relevant but score zero
under BM25. The reranker reaches the ceiling here because the synthetic grades are
fully determined by the features; on real data it would not, but the gap over BM25
is the point. CI fails if the reranker stops beating the baseline.

## Why the reranker wins

- **Relevance is multi-signal.** A term in the title is worth more than a term in
  the body. BM25 over the body cannot express that; a learned model over features
  can, and does.
- **The gap is measured, not asserted.** Both rankings are scored with the same
  nDCG and MAP on queries the model never trained on, so the improvement is a real
  held-out result.
- **The model is interpretable.** Because features are standardized, the learned
  weights read directly: `title_match` dominates, which is precisely the diagnosis
  of why BM25 alone underperforms here.

## Design decisions

- **Pairwise, not pointwise.** RankNet learns from ordered pairs, optimizing the
  relative order that ranking metrics actually reward, rather than regressing an
  absolute grade.
- **BM25 is a real feature, not a stand-in.** Okapi BM25 with idf over the corpus
  is computed for every candidate, so the baseline is a genuine one.
- **Held-out queries.** The split is by query, so the model is judged on ranking
  queries it has never seen, the honest test for a reranker.

## Layout

```
src/ltr_reranker/  data · metrics · model · rerank · evals · cli
reports/  reranker_report_example.md
```

## Related repositories

Part of a portfolio on production ML and LLM engineering:

- [hybrid-graph-rag](https://github.com/tahasiddiquii/hybrid-graph-rag): hybrid and graph retrieval benchmark
- [mcp-knowledge-server](https://github.com/tahasiddiquii/mcp-knowledge-server): permission-aware knowledge MCP server
- [tabular-ml](https://github.com/tahasiddiquii/tabular-ml): leakage-safe pipelines, calibration, model card
- [llm-eval-observability](https://github.com/tahasiddiquii/llm-eval-observability): RAG evaluation and observability
- **ltr-reranker**: this repo.

## License

MIT (c) 2026 Taha Siddiqui
