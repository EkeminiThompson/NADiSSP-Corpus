import numpy as np

from src.data.preprocess import Normalizer, cap_rul, survival_event_from_rul
from src.data.sampling import assign_group_stratified_splits, assign_splits, sample_w3, stratified_sample
from src.data.schema import DATASET_ID, DATASETS, N_CHANNELS, STRESSORS


def test_normalizer_zscore_and_iqr_clip():
    rng = np.random.default_rng(0)
    X = rng.normal(5, 2, size=(200, 50, 3)).astype(np.float32)
    X[0, 0, 0] = 1000.0                                                  # outlier
    n = Normalizer(1.5).fit(X)
    Z = n.transform(n.clip(X))
    assert Z.max() < 20                                                  # clipped, not 1000/2
    inl = n.transform(n.clip(X))[1:]
    assert abs(inl.mean()) < 0.1 and abs(inl.std() - 1) < 0.15
    back = Normalizer.from_dict(n.to_dict()).transform(n.clip(X))
    assert np.allclose(back, Z)


def test_survival_event_marks_top_coded_rul_as_right_censored():
    rul = np.array([np.nan, 5.0, 130.0, 131.0, 250.0], dtype=np.float32)
    event = survival_event_from_rul(rul, cap=130.0)
    assert event.tolist() == [0, 1, 1, 0, 0]


def test_rul_cap():
    assert cap_rul(np.array([5, 130, 300.0]), 130).tolist() == [5, 130, 130]


def test_group_splits_never_share_a_group():
    rng = np.random.default_rng(0)
    groups = np.repeat([f"g{i}" for i in range(30)], 20).astype(object)
    split = assign_splits(groups, rng, 0.2, 0.1)
    for g in np.unique(groups):
        assert len(set(split[groups == g])) == 1
    assert {0, 1, 2} <= set(split)
    assert 0.1 < (split == 2).mean() < 0.35


def test_group_stratified_split_covers_rare_events_without_group_leakage():
    groups = np.repeat(np.array([f"g{i}" for i in range(30)], dtype=object), 5)
    events = np.zeros(len(groups), dtype=np.int16)
    provenance = np.where(np.repeat(np.arange(30) < 10, 5), "real", "simulated")
    for group_idx in range(6):
        events[groups == f"g{group_idx}"] = 7
    for group_idx in range(6, 13):
        events[groups == f"g{group_idx}"] = 4
    strata = np.column_stack([events.astype(str), provenance])
    split = assign_group_stratified_splits(
        groups, strata, np.random.default_rng(42), val_frac=0.10, test_frac=0.20
    )
    for group in np.unique(groups):
        assert len(np.unique(split[groups == group])) == 1
    for event in ("4", "7"):
        assert set(np.unique(split[strata[:, 0] == event])) == {0, 1, 2}
    assert set(np.unique(split[strata[:, 1] == "real"])) == {0, 1, 2}
    assert set(np.unique(split[strata[:, 1] == "simulated"])) == {0, 1, 2}


def test_too_few_groups_stay_in_train():
    s = assign_splits(np.array(["a"] * 10 + ["b"] * 10, dtype=object), np.random.default_rng(0), 0.2, 0.1)
    assert (s == 0).all()


def test_stratified_sample_respects_min_cell_and_size():
    rng = np.random.default_rng(0)
    strata = np.array(["a"] * 900 + ["b"] * 90 + ["c"] * 10)
    idx = stratified_sample(strata, 100, rng, min_cell=5)
    assert len(idx) == 100 and len(set(idx)) == 100
    picked = strata[idx]
    assert (picked == "c").sum() >= 5 and (picked == "b").sum() >= 5


def test_w3_real_fraction_at_least_70_percent():
    rng = np.random.default_rng(0)
    event = np.repeat([0, 1, 2, 3], 100)
    prov = np.where(np.arange(400) % 2 == 0, "real", "simulated")
    idx = sample_w3(event, prov, 120, rng, min_cell=5, min_real_fraction=0.7)
    for e in range(4):
        sel = idx[event[idx] == e]
        assert (prov[sel] == "real").mean() >= 0.7 - 1e-9


def test_corpus_invariants(bundle, meta, cfg):
    c = bundle.c
    assert not np.isnan(c["X"]).any() and c["X"].shape[-1] == N_CHANNELS
    assert "survival_event" in c
    assert not c["survival_event"][~c["has_rul"].astype(bool)].any()
    assert set(np.unique(c["survival_event"])) <= {0, 1}
    assert set(np.unique(c["split"])) == {0, 1, 2}
    # no group appears in two splits (within a domain pair)
    for g in np.unique(c["group"]):
        assert len(set(c["split"][c["group"] == g])) == 1, f"{g} leaks across splits"
    tgt = np.flatnonzero(c["domain"] == 1)
    base = c["base"][tgt]
    assert (base >= 0).all() and (c["domain"][base] == 0).all()
    assert (c["dataset"][base] == c["dataset"][tgt]).all()
    assert (c["split"][base] == c["split"][tgt]).all(), "target variant landed in a different split than its clean base"
    assert c["label_avail"][c["domain"] == 0].all()
    frac = c["label_avail"][tgt].mean()
    assert abs(frac - cfg["data"]["target_label_fraction"]) < 0.08
    # a dataset's windows only occupy its own channel slots
    from src.data.schema import CHANNELS, OFFSETS
    for d in DATASETS:
        rows = c["dataset"] == DATASET_ID[d]
        o, n = OFFSETS[d], len(CHANNELS[d])
        other = np.ones(N_CHANNELS, bool); other[o:o + n] = False
        assert (c["X"][rows][:, :, other] == 0).all()
    assert meta["n_total"] == len(c["X"])


def test_only_matrix_stressors_fired_per_dataset(meta):
    rates = {d: v["stressor_rates_target"] for d, v in meta["datasets"].items()}
    assert rates["cmapss"]["sabotage"] == 0 and rates["cmapss"]["wave"] == 0
    assert rates["w3"]["sabotage"] == 0 and rates["w3"]["corrosion"] == 0 and rates["w3"]["sampling"] == 0
    assert rates["espset"]["sabotage"] == 0 and rates["espset"]["wave"] == 0 and rates["espset"]["sampling"] == 0


def test_corpus_persists_stressor_flags_for_domain_diagnostics(bundle, meta):
    c = bundle.c
    flags = c["flags"]
    assert flags.shape == (len(c["X"]), len(STRESSORS))
    source = c["domain"] == 0
    target = c["domain"] == 1
    assert not flags[source].any()

    for name, counts in meta["datasets"].items():
        rows = target & (c["dataset"] == DATASET_ID[name])
        expected = np.array([counts["stressor_rates_target"][s] for s in STRESSORS])
        if rows.any():
            assert np.allclose(flags[rows].mean(axis=0), expected)
        else:
            assert np.all(expected == 0)


def test_loaders_skip_drawn_3w_and_keep_ai4i_out_of_temporal_corpus(raw_dir):
    import pytest
    from src.data.loaders import DatasetNotFound, load_ai4i, load_w3
    series = load_w3(raw_dir, 60, 50)
    assert {s.meta["provenance"] for s in series} == {"real", "simulated"}
    assert all("DRAWN" not in s.meta["source_file"].upper() for s in series)
    assert all(s.unit.startswith(("real:", "simulated:")) for s in series)
    with pytest.raises(DatasetNotFound, match="static product-instance"):
        load_ai4i(raw_dir)
    from src.ai4i_experiment import load_ai4i_table, stratified_ai4i_split
    X, y, meta = load_ai4i_table(raw_dir)
    assert X.shape[0] == len(y) == meta["n_rows"]
    assert "UDI" not in meta["feature_names"] and "Product ID" not in meta["feature_names"]
    assert not any(name in meta["feature_names"] for name in ("TWF", "HDF", "PWF", "OSF", "RNF"))
    split = stratified_ai4i_split(y, seed=17)
    assert sum(len(v) for v in split.values()) == len(y)
    assert not (set(split["train"]) & set(split["val"]) or set(split["train"]) & set(split["test"]) or set(split["val"]) & set(split["test"]))


def test_ai4i_tabular_experiment_runs_without_identifier_or_label_leakage(raw_dir, tmp_path):
    from src.ai4i_experiment import run_ai4i_experiment
    result = run_ai4i_experiment(
        raw_dir, tmp_path / "ai4i.json", seed=23, n_bootstrap=40, n_estimators=30
    )
    assert result["data"]["input_axis"] == "static_tabular_instance"
    assert result["data"]["has_rul"] is False
    assert result["test"]["n_test"] == 600
    assert np.isfinite(result["test"]["auprc"])
    assert result["test"]["bootstrap_ci"]["valid_resamples"] > 0
    assert (tmp_path / "ai4i.json").exists()


def test_normalizer_refuses_to_fit_on_heldout_rows(cfg, raw_dir, tmp_path, monkeypatch):
    import pytest
    import src.data.corpus as corpus_module
    from src.data import build_corpus

    def validation_only(groups, rng, val_frac=0.10, test_frac=0.20):
        return np.ones(len(groups), dtype=np.int8)

    monkeypatch.setattr(corpus_module, "assign_splits", validation_only)
    with pytest.raises(ValueError, match="refusing to fit statistics on validation/test data"):
        build_corpus(cfg, raw_dir, tmp_path / "no_train")


def test_corpus_audit_cli_checks_parent_mapping_and_group_splits(cfg, raw_dir, tmp_path):
    import json
    import subprocess
    import sys
    from src.data import build_corpus

    processed = tmp_path / "audited_corpus"
    build_corpus(cfg, raw_dir, processed)
    result = subprocess.run(
        [sys.executable, "scripts/audit_corpus.py", "--processed-dir", str(processed)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    report = json.loads((processed / "corpus_audit.json").read_text())
    assert report["status"] == "PASS"
    assert report["group_leakage_count"] == 0
    assert report["target_parent_mapping"]["n_valid_parent_indices"] == report["n_target"]


def test_missing_dataset_is_reported_not_fabricated(cfg, tmp_path):
    import pytest
    from src.data import build_corpus
    with pytest.raises(RuntimeError, match="No datasets could be loaded"):
        build_corpus(cfg, tmp_path / "empty", tmp_path / "out")


def test_w3_real_format_class9_and_unlabelled_rows(tmp_path):
    """Real 3W v2.0.0: classes run 0..9 (+100 transients) and class can be <NA> for unlabelled rows."""
    import numpy as np
    import pandas as pd
    from src.data.loaders import load_w3
    from src.data.schema import channel_names

    d = tmp_path / "3W" / "dataset" / "9"
    d.mkdir(parents=True)
    n = 600
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(n, 7)), columns=channel_names("w3"))
    cls = np.r_[np.zeros(250), np.full(30, 109), np.full(320, 9)].astype("float")
    cls[:40] = np.nan                                    # unlabelled head must not be treated as normal
    df["class"] = pd.array(cls, dtype="Int16")
    df["state"] = pd.array(np.zeros(n), dtype="Int16")
    df.to_parquet(d / "WELL-00001_20170101000000.parquet")
    ser = load_w3(tmp_path, 200, 50)
    assert len(ser) == 1
    s = ser[0]
    assert s.fail.max() == 1                              # class 9 counts as an undesirable event
    assert set(np.unique(s.event_class)) <= set(range(10))
    assert s.meta["provenance"] == "real"


def test_w3_sensor_gaps_are_forward_filled_without_future_backfill(tmp_path):
    import pandas as pd
    from src.data.loaders import load_w3, W3_SENSORS

    d = tmp_path / "3W" / "dataset" / "0"
    d.mkdir(parents=True)
    values = np.arange(10, dtype=np.float32)
    frame = pd.DataFrame({name: values + j for j, name in enumerate(W3_SENSORS)})
    frame[W3_SENSORS[0]] = [np.nan, np.nan, 10.0, np.nan, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0]
    frame[W3_SENSORS[1]] = np.nan
    frame["class"] = 0
    frame.to_parquet(d / "WELL-00001_20170101000000.parquet")

    series = load_w3(tmp_path, half_width=200, window=2)
    item = series[0]
    np.testing.assert_array_equal(item.X[:, 0], [0, 0, 10, 10, 20, 21, 22, 23, 24, 25])
    assert np.all(item.X[:, 1] == 0)
    assert item.meta["missing_fraction_by_channel"][W3_SENSORS[0]] == 0.3
    assert item.meta["missing_fraction_by_channel"][W3_SENSORS[1]] == 1.0
    assert W3_SENSORS[1] in item.meta["all_missing_channels"]


def test_w3_sensor_cast_treats_float32_overflow_as_missing():
    import pandas as pd
    from src.data.loaders import _safe_float32_column
    values = _safe_float32_column(pd.Series([1.0, 1e300, np.nan, -1e300]))
    assert values[0] == 1.0
    assert np.isnan(values[1:]).all()


def test_w3_interior_unlabelled_intervals_are_not_treated_as_normal(tmp_path):
    import pandas as pd
    from src.data.loaders import load_w3
    from src.data.schema import channel_names

    d = tmp_path / "3W" / "dataset" / "9"
    d.mkdir(parents=True)
    n = 300
    values = np.arange(n, dtype=np.float32)
    frame = pd.DataFrame({name: values for name in channel_names("w3")})
    cls = np.zeros(n, dtype=float)
    cls[220:] = 9
    cls[130:150] = np.nan
    frame["class"] = pd.array(cls, dtype="Int16")
    frame.to_parquet(d / "WELL-00002_20170101000000.parquet")

    series = load_w3(tmp_path, half_width=200, window=50)
    assert len(series) == 2
    assert series[0].unit == series[1].unit == "real:WELL-00002"
    assert series[0].X[:, 0].max() < 130
    assert series[1].X[:, 0].min() >= 150
    assert series[1].fail.max() == 1


def test_published_espset_spectra_are_rejected_with_explanation(tmp_path):
    import pytest
    from src.data.loaders import load_espset, DatasetNotFound
    d = tmp_path / "ESPset"; d.mkdir()
    (d / "spectrum.csv").write_text("0;1;2\n")
    (d / "features.csv").write_text("esp_id,label\n1,0\n")
    with pytest.raises(DatasetNotFound, match="frequency-domain"):
        load_espset(tmp_path)


def test_legacy_espset_fault_labels_do_not_create_rul(tmp_path):
    import pandas as pd
    from src.data.loaders import load_espset

    root = tmp_path / "ESPset"
    root.mkdir()
    pd.DataFrame({
        "pump_id": ["pump-1"] * 8,
        "vib_x": np.arange(8, dtype=float),
        "vib_y": np.arange(8, dtype=float) * 2,
        "vib_z": np.arange(8, dtype=float) * 3,
        "label": ["normal"] * 4 + ["rubbing"] * 4,
    }).to_csv(root / "legacy.csv", index=False)

    series = load_espset(tmp_path)
    assert len(series) == 1
    assert not series[0].has_rul
    assert np.isnan(series[0].rul_raw).all()
    assert series[0].meta["rul_source"] == "none"
    assert series[0].fail.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]

def test_memory_safe_domain_block_matches_original_sampling():
    import src.data.corpus as corpus_module
    from src.data.loaders import Series

    rng_data = np.random.default_rng(123)

    series_list = []
    for i in range(4):
        n = 80
        X = rng_data.normal(size=(n, 3)).astype(np.float32)
        rul = np.linspace(100, 1, n, dtype=np.float32)
        fail = (np.arange(n) % 7 == 0).astype(np.int8)
        health = (np.arange(n) % 3).astype(np.int8)
        event = (np.arange(n) + i) % 4

        series_list.append(
            Series(
                dataset="w3",
                unit=f"unit-{i}",
                X=X,
                rul_raw=rul,
                has_rul=(i == 0),
                fail=fail,
                health=health,
                event_class=event.astype(np.int16),
                meta={
                    "provenance": "real" if i < 2 else "simulated"
                },
            )
        )

    def original_reference(series, is_w3, rng):
        all_X, all_rul, all_fail = [], [], []
        all_event, all_has_rul, all_group, all_prov = (
            [], [], [], []
        )

        for ser in series:
            values = corpus_module._window_series(ser, 10, 2)
            Xs, ruls, fails, events, hrs, groups, provs = values

            all_X.extend(Xs)
            all_rul.extend(ruls)
            all_fail.extend(fails)
            all_event.extend(events)
            all_has_rul.extend(hrs)
            all_group.extend(groups)
            all_prov.extend(provs)

        X = np.stack(all_X).astype(np.float32)
        rul = np.asarray(all_rul, dtype=np.float32)
        fail = np.asarray(all_fail, dtype=np.int8)
        event = np.asarray(all_event, dtype=np.int16)
        has_rul = np.asarray(all_has_rul, dtype=np.int8)
        group = np.asarray(all_group, dtype=object)
        prov = np.asarray(all_prov, dtype=object)

        n_keep = min(24, len(X))

        if is_w3:
            idx = corpus_module.sample_w3(
                event, prov, n_keep, rng,
                min_cell=2, min_real_fraction=0.70,
            )
        else:
            idx = corpus_module.stratified_sample(
                event.astype(object), n_keep, rng, min_cell=2,
            )

        return {
            "X": X[idx],
            "rul": rul[idx],
            "fail": fail[idx],
            "event": event[idx],
            "has_rul": has_rul[idx],
            "group": group[idx],
            "provenance": prov[idx],
        }

    for is_w3 in (False, True):
        old_rng = np.random.default_rng(2026)
        new_rng = np.random.default_rng(2026)

        expected = original_reference(series_list, is_w3, old_rng)

        actual = corpus_module._build_domain_block(
            series_list=series_list,
            dataset="w3",
            window=10,
            stride=2,
            n_keep=24,
            rng=new_rng,
            min_cell=2,
            is_w3=is_w3,
            min_real_fraction=0.70,
        )

        assert set(actual) == set(expected)

        for key in expected:
            if key == "rul":
                np.testing.assert_allclose(
                    actual[key], expected[key], equal_nan=True
                )
            else:
                np.testing.assert_array_equal(actual[key], expected[key])

        np.testing.assert_array_equal(
            old_rng.integers(0, 2**31, size=20),
            new_rng.integers(0, 2**31, size=20),
        )



def test_w3_group_ids_prevent_well_and_simulation_split_leakage():
    from pathlib import Path
    from src.data.loaders import _w3_group_id

    # Multiple event files from one physical well must share a group.
    assert _w3_group_id(Path("WELL-00035_20190925061122.parquet")) == "real:WELL-00035"
    assert _w3_group_id(Path("WELL-00035_20191001090000.parquet")) == "real:WELL-00035"

    # Repeated simulation IDs across event-class folders must share a group.
    assert _w3_group_id(Path("SIMULATED_00001.parquet")) == "simulated:SIMULATED_00001"
    assert _w3_group_id(Path("SIMULATED_00001.csv")) == "simulated:SIMULATED_00001"

    # Different assets remain distinct, and namespaces cannot collide.
    assert _w3_group_id(Path("WELL-00036_20190925061122.parquet")) != "real:WELL-00035"
    assert _w3_group_id(Path("SIMULATED_00001.parquet")) != "real:SIMULATED_00001"
