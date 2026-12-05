import numpy as np
import pytest

from src.data.fingerprint import corpus_fingerprint


def _sample():
    return {
        "X": np.arange(24, dtype=np.float32).reshape(2, 3, 4),
        "group": np.asarray(["well-a", "well-b"], dtype=object),
        "split": np.asarray([0, 2], dtype=np.int8),
    }, {"n_total": 2, "window": 3}


def test_fingerprint_is_stable_and_independent_of_mapping_order():
    corpus, meta = _sample()
    reordered = dict(reversed(list(corpus.items())))
    assert corpus_fingerprint(corpus, meta) == corpus_fingerprint(reordered, meta)


def test_fingerprint_changes_when_numeric_corpus_content_changes():
    corpus, meta = _sample()
    before = corpus_fingerprint(corpus, meta)
    corpus["X"][0, 0, 0] += 1
    assert corpus_fingerprint(corpus, meta) != before


def test_fingerprint_changes_when_object_group_content_changes():
    corpus, meta = _sample()
    before = corpus_fingerprint(corpus, meta)
    corpus["group"][0] = "well-c"
    assert corpus_fingerprint(corpus, meta) != before


def test_fingerprint_changes_when_metadata_changes():
    corpus, meta = _sample()
    before = corpus_fingerprint(corpus, meta)
    meta["window"] = 5
    assert corpus_fingerprint(corpus, meta) != before


def test_existing_fingerprint_field_does_not_self_reference():
    corpus, meta = _sample()
    expected = corpus_fingerprint(corpus, meta)
    meta["fingerprint"] = expected
    assert corpus_fingerprint(corpus, meta) == expected
