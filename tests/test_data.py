from ltr_reranker.data import FEATURE_NAMES, generate_dataset


def test_dataset_splits_and_shapes():
    ds = generate_dataset(seed=0)
    assert ds.train and ds.test
    assert ds.feature_names == FEATURE_NAMES
    for cands in ds.test.values():
        assert len(cands) == 12
        assert all(c.features.shape == (len(FEATURE_NAMES),) for c in cands)


def test_grades_present():
    ds = generate_dataset(seed=0)
    grades = {c.grade for cands in ds.train.values() for c in cands}
    assert grades == {0, 1, 2}


def test_title_only_docs_have_zero_bm25_but_are_relevant():
    ds = generate_dataset(seed=0)
    cands = next(iter(ds.train.values()))
    title_idx = FEATURE_NAMES.index("title_match")
    bm25_idx = FEATURE_NAMES.index("bm25")
    title_only = [c for c in cands if c.features[title_idx] == 1.0 and c.features[bm25_idx] == 0.0]
    assert title_only  # exist
    assert all(c.grade == 2 for c in title_only)  # and are highly relevant


def test_generation_is_deterministic():
    a = generate_dataset(seed=1)
    b = generate_dataset(seed=1)
    for q in a.train:
        for ca, cb in zip(a.train[q], b.train[q], strict=False):
            assert (ca.features == cb.features).all()
            assert ca.grade == cb.grade
