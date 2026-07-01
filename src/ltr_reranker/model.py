"""A pairwise RankNet scorer: a linear model trained on ordered pairs.

For every pair of candidates in a query where one is more relevant than the other,
the model learns to score the better one higher. The loss is the pairwise logistic
loss, optimized by gradient descent. Features are standardized so the learned
weights are comparable, which also makes the model interpretable: the weight on
`title_match` ends up large, which is exactly the signal BM25 ignores.
"""

from __future__ import annotations

import numpy as np

from ltr_reranker.data import FEATURE_NAMES, Candidate


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


class RankNet:
    def __init__(self, lr: float = 0.3, epochs: int = 400) -> None:
        self.lr = lr
        self.epochs = epochs
        self.w: np.ndarray | None = None
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def fit(self, queries: dict[int, list[Candidate]]) -> RankNet:
        x_all = np.vstack([c.features for cands in queries.values() for c in cands])
        self.mean = x_all.mean(axis=0)
        self.std = x_all.std(axis=0)
        self.std[self.std == 0] = 1.0
        self.w = np.zeros(x_all.shape[1])

        left, right = [], []
        for cands in queries.values():
            feats = self._standardize(np.vstack([c.features for c in cands]))
            grades = [c.grade for c in cands]
            for i in range(len(cands)):
                for j in range(len(cands)):
                    if grades[i] > grades[j]:
                        left.append(feats[i])
                        right.append(feats[j])
        xi = np.array(left)
        xj = np.array(right)
        diff_x = xi - xj

        for _ in range(self.epochs):
            diff = diff_x @ self.w
            grad = (diff_x * (-_sigmoid(-diff))[:, None]).mean(axis=0)
            self.w -= self.lr * grad
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        return self._standardize(features) @ self.w

    def weights(self) -> dict[str, float]:
        return {name: float(w) for name, w in zip(FEATURE_NAMES, self.w, strict=False)}

