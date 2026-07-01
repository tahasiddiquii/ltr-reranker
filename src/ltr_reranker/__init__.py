"""A learning-to-rank reranker over query-document features.

BM25 ranks by lexical body match alone. Real relevance also depends on where a term
matches (a title hit is worth more than a body hit) and on other signals. This
package computes per-pair features, trains a pairwise RankNet scorer on graded
judgments, and reranks candidates, then measures nDCG and MAP against a BM25
baseline to show the learned reranking wins.
"""

from ltr_reranker.metrics import average_precision, ndcg_at_k
from ltr_reranker.model import RankNet

__all__ = ["RankNet", "average_precision", "ndcg_at_k"]
__version__ = "0.1.0"
