import json

import pytest

from scripts.run_ten_seed_evaluation import (
    _load_existing,
    aggregate_seed_records,
)


def _record(variant, seed, auprc, f1, rul_rmse):
    return {
        "variant": variant,
        "seed": seed,
        "status": "ok",
        "test": {
            "overall": {"auprc": auprc, "f1": f1, "rul_rmse": rul_rmse},
            "by_domain": {
                "target": {"auprc": auprc, "f1": f1, "rul_rmse": rul_rmse}
            },
        },
    }


def test_aggregate_pairs_only_matching_completed_seeds_and_uses_correct_rmse_sign():
    full = [
        _record("full_nadip", 42, 0.60, 0.70, 20.0),
        _record("full_nadip", 43, 0.50, 0.60, 22.0),
        _record("full_nadip", 44, 0.55, 0.65, 19.0),
    ]
    source = [
        _record("source_only_transformer", 42, 0.50, 0.60, 25.0),
        _record("source_only_transformer", 43, 0.45, 0.55, 24.0),
        _record("source_only_transformer", 45, 0.90, 0.90, 10.0),
    ]

    result = aggregate_seed_records(
        {"full_nadip": full, "source_only_transformer": source},
        [42, 43, 44, 45],
    )

    assert result["completed_seeds"] == [42, 43]
    assert result["n_completed_paired"] == 2
    assert result["ten_seed_confirmatory_complete"] is False
    assert result["paired_effects_favouring_full_nadip"]["target"]["auprc"]["mean_diff"] == pytest.approx(0.075)
    assert result["paired_effects_favouring_full_nadip"]["target"]["f1"]["mean_diff"] == pytest.approx(0.075)
    assert result["paired_effects_favouring_full_nadip"]["target"]["rul_rmse"]["mean_diff"] == pytest.approx(3.5)


def test_ten_seed_completion_requires_ten_matched_seed_pairs():
    full = [_record("full_nadip", s, 0.5, 0.5, 20.0) for s in range(42, 52)]
    source = [_record("source_only_transformer", s, 0.4, 0.4, 25.0) for s in range(42, 52)]

    result = aggregate_seed_records(
        {"full_nadip": full, "source_only_transformer": source},
        list(range(42, 52)),
    )

    assert result["n_completed_paired"] == 10
    assert result["ten_seed_confirmatory_complete"] is True


def test_fingerprint_mismatch_is_never_reused_or_overwritten(tmp_path):
    path = tmp_path / "seed42.json"
    path.write_text(json.dumps({"status": "ok", "config_fingerprint": "old"}), encoding="utf-8")

    with pytest.raises(RuntimeError, match="fingerprint mismatch"):
        _load_existing(path, "new")
