import numpy as np

from src.data import build_corpus
from src.data.schema import DATASET_ID


def test_requested_target_quotas_allow_multiple_augmented_views_per_source(
    cfg, raw_dir, tmp_path
):
    result = build_corpus(cfg, raw_dir, tmp_path / "target_oversampling")
    corpus, meta = result["corpus"], result["meta"]

    for name in ("cmapss", "w3"):
        counts = meta["datasets"][name]
        assert counts["n_target"] == counts["requested_target"]
        assert counts["n_target"] > counts["n_source"]
        assert counts["target_sampling_policy"] == "with_replacement"
        assert counts["target_views_per_source"] == counts["n_target"] / counts["n_source"]

        dataset_id = DATASET_ID[name]
        source = (corpus["dataset"] == dataset_id) & (corpus["domain"] == 0)
        target = (corpus["dataset"] == dataset_id) & (corpus["domain"] == 1)
        target_rows = np.flatnonzero(target)
        parents = corpus["base"][target_rows]

        assert len(parents) == counts["requested_target"]
        assert len(np.unique(parents)) < len(parents)
        assert np.all(source[parents])
        assert np.array_equal(corpus["group"][parents], corpus["group"][target_rows])
        assert np.array_equal(corpus["split"][parents], corpus["split"][target_rows])

        # The prevalence release gate is based on the source-only task-training set.
        source_train = source & (corpus["split"] == 0)
        expected_prevalence = float(corpus["fail"][source_train].mean())
        flagged = any(item.startswith(f"{name} (") for item in meta["prevalence_outside_8_20pct"])
        assert flagged == (not 0.08 <= expected_prevalence <= 0.20)
