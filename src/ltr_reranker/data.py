"""A small graded-relevance ranking dataset, generated deterministically.

Each query is a single topic term. Candidate documents place that term in the
title, the body, both, or neither, which fixes a graded relevance label: a title
hit is highly relevant (grade 2), a body-only hit is relevant (grade 1), no hit is
irrelevant (grade 0). BM25 scores the body only, so it cannot see a title-only hit,
which is exactly the gap a learned reranker closes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

FEATURE_NAMES = ["bm25", "title_match", "body_hits", "term_freq", "len_norm"]

TOPICS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
FILLER = ["report", "summary", "update", "notes", "review", "draft", "memo", "brief", "plan", "log"]

BM25_K1 = 1.5
BM25_B = 0.75


@dataclass
class Candidate:
    qid: int
    doc_id: int
    grade: int
    features: np.ndarray = field(repr=False)


@dataclass
class Dataset:
    train: dict[int, list[Candidate]]
    test: dict[int, list[Candidate]]
    feature_names: list[str]


def _templates() -> list[tuple[str, int]]:
    # (placement, grade): title-only and both are grade 2, body-only grade 1, none grade 0
    return (
        [("title", 2)] * 3
        + [("both", 2)] * 2
        + [("body", 1)] * 3
        + [("none", 0)] * 4
    )


def _make_doc(rng: np.random.Generator, topic: str, placement: str) -> tuple[list[str], list[str], int]:
    n_body = int(rng.integers(3, 7))
    title = list(rng.choice(FILLER, size=2))
    body = list(rng.choice(FILLER, size=n_body))
    if placement in {"title", "both"}:
        title[0] = topic
    if placement in {"body", "both"}:
        body[rng.integers(len(body))] = topic
    grade = {"title": 2, "both": 2, "body": 1, "none": 0}[placement]
    return title, body, grade


def _bm25(tf: int, doc_len: int, idf: float, avgdl: float) -> float:
    if tf == 0:
        return 0.0
    denom = tf + BM25_K1 * (1 - BM25_B + BM25_B * doc_len / avgdl)
    return idf * (tf * (BM25_K1 + 1)) / denom


def generate_dataset(seed: int = 0, n_queries: int = 16, train_fraction: float = 0.75) -> Dataset:
    rng = np.random.default_rng(seed)

    # 1. build raw docs for every query
    raw: dict[int, list[tuple[str, list[str], list[str], int]]] = {}
    for qid in range(n_queries):
        topic = TOPICS[qid % len(TOPICS)]
        docs = []
        for placement, _ in _templates():
            title, body, grade = _make_doc(rng, topic, placement)
            docs.append((topic, title, body, grade))
        perm = rng.permutation(len(docs))  # remove template order so ties do not flatter BM25
        raw[qid] = [docs[i] for i in perm]

    # 2. corpus statistics for BM25 over all bodies
    bodies = [body for docs in raw.values() for (_t, _title, body, _g) in docs]
    n_docs = len(bodies)
    avgdl = sum(len(b) for b in bodies) / n_docs
    max_len = max(len(b) for b in bodies)
    df: dict[str, int] = {}
    for body in bodies:
        for tok in set(body):
            df[tok] = df.get(tok, 0) + 1

    def idf(term: str) -> float:
        d = df.get(term, 0)
        return math.log((n_docs - d + 0.5) / (d + 0.5) + 1.0)

    # 3. features per candidate
    queries: dict[int, list[Candidate]] = {}
    for qid, docs in raw.items():
        cands = []
        for doc_id, (topic, title, body, grade) in enumerate(docs):
            tf = body.count(topic)
            feats = np.array([
                _bm25(tf, len(body), idf(topic), avgdl),
                1.0 if topic in title else 0.0,
                float(tf),
                tf / len(body),
                len(body) / max_len,
            ])
            cands.append(Candidate(qid=qid, doc_id=doc_id, grade=grade, features=feats))
        queries[qid] = cands

    cut = int(n_queries * train_fraction)
    train = {q: queries[q] for q in range(cut)}
    test = {q: queries[q] for q in range(cut, n_queries)}
    return Dataset(train=train, test=test, feature_names=FEATURE_NAMES)
