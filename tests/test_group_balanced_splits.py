import numpy as np

from src.data.sampling import assign_group_balanced_splits


def _fixture():
    groups, events, failures, provenance = [], [], [], []
    # Deliberately unequal group sizes and event/failure composition.
    sizes = [120, 95, 80, 65, 50, 40, 30, 24, 18, 14, 10, 8, 6, 4, 3]
    for i, size in enumerate(sizes):
        event = i % 3
        failed = (i % 4 == 0) or (i % 5 == 0)
        groups.extend([f"well-{i:02d}"] * size)
        events.extend([event] * size)
        failures.extend([int(failed)] * size)
        provenance.extend(["real" if i < 8 else "simulated"] * size)
    return (
        np.asarray(groups),
        np.asarray(events),
        np.asarray(failures, dtype=np.int8),
        np.asarray(provenance),
    )


def test_group_balanced_split_is_deterministic_and_keeps_groups_intact():
    groups, events, failures, provenance = _fixture()
    strata = np.column_stack([events.astype(str), provenance])
    first = assign_group_balanced_splits(
        groups, strata, failures, provenance,
        np.random.default_rng(123), val_frac=0.10, test_frac=0.20,
    )
    second = assign_group_balanced_splits(
        groups, strata, failures, provenance,
        np.random.default_rng(123), val_frac=0.10, test_frac=0.20,
    )
    assert np.array_equal(first, second)
    assert set(np.unique(first)) == {0, 1, 2}
    for group in np.unique(groups):
        assert len(np.unique(first[groups == group])) == 1


def test_group_balanced_split_preserves_common_event_coverage():
    groups, events, failures, provenance = _fixture()
    strata = np.column_stack([events.astype(str), provenance])
    split = assign_group_balanced_splits(
        groups, strata, failures, provenance,
        np.random.default_rng(42), val_frac=0.10, test_frac=0.20,
    )
    for event in np.unique(events):
        represented_groups = np.unique(groups[events == event])
        if len(represented_groups) >= 3:
            for fold in (0, 1, 2):
                assert len(np.unique(groups[(events == event) & (split == fold)])) >= 1



def test_group_balanced_split_allocates_reasonable_window_volume():
    groups, events, failures, provenance = _fixture()
    strata = np.column_stack([events.astype(str), provenance])
    split = assign_group_balanced_splits(
        groups, strata, failures, provenance,
        np.random.default_rng(2026), val_frac=0.10, test_frac=0.20,
        n_restarts=24,
    )
    total = len(groups)
    fractions = {
        fold: float(np.sum(split == fold)) / total
        for fold in (0, 1, 2)
    }
    # Whole-group constraints prevent exact fractions, but no fold should
    # collapse to a tiny sliver of the available windows.
    assert fractions[0] >= 0.50
    assert 0.05 <= fractions[1] <= 0.25
    assert 0.10 <= fractions[2] <= 0.35
