"""Group-wise splits and stratified sampling (Tables 3.8, 3.13)."""

from __future__ import annotations

import numpy as np


def assign_splits(
    groups: np.ndarray,
    rng: np.random.Generator,
    val_frac: float = 0.1,
    test_frac: float = 0.2,
) -> np.ndarray:
    """Assign each *group* to train(0)/val(1)/test(2). Never splits a group across folds."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng.shuffle(uniq)
    n = len(uniq)
    if n < 3:
        return np.zeros(len(groups), dtype=np.int8)
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    if n_test / n <= test_frac and n_test + 1 + n_val < n:
        n_test += 1
    if n_test + n_val >= n:
        n_test = max(1, n // 5)
        n_val = max(1, n // 5)
        if n_test + n_val >= n:
            return np.zeros(len(groups), dtype=np.int8)
    test_g = set(uniq[:n_test])
    val_g = set(uniq[n_test:n_test + n_val])
    out = np.zeros(len(groups), dtype=np.int8)
    for i, g in enumerate(groups):
        if g in test_g:
            out[i] = 2
        elif g in val_g:
            out[i] = 1
    return out



def assign_group_stratified_splits(
    groups: np.ndarray,
    strata: np.ndarray,
    rng: np.random.Generator,
    val_frac: float = 0.10,
    test_frac: float = 0.20,
) -> np.ndarray:
    """Split whole groups while repairing missing coverage for sufficiently common strata.

    A stratum represented by at least three independent groups is kept in all
    three splits whenever a coverage-preserving group move is feasible. Rows
    are never split independently. The initial group allocation follows the
    requested fractions; repairs move whole groups only.
    """
    groups = np.asarray(groups)
    strata = np.asarray(strata)
    if groups.ndim != 1 or strata.ndim not in (1, 2) or len(groups) != len(strata):
        raise ValueError("groups must be 1-D and strata must be 1-D or 2-D with matching rows")
    if strata.ndim == 1:
        strata = strata[:, None]
    if not 0 <= val_frac < 1 or not 0 <= test_frac < 1 or val_frac + test_frac >= 1:
        raise ValueError("val_frac and test_frac must be non-negative and sum to less than one")
    if len(groups) == 0:
        return np.zeros(0, dtype=np.int8)

    unique_groups, inverse = np.unique(groups, return_inverse=True)
    if len(unique_groups) < 3:
        return np.zeros(len(groups), dtype=np.int8)

    label_columns = []
    for column in range(strata.shape[1]):
        _, class_inverse = np.unique(strata[:, column], return_inverse=True)
        label_columns.append((class_inverse, int(class_inverse.max()) + 1))
    n_labels = sum(width for _, width in label_columns)
    membership = np.zeros((len(unique_groups), n_labels), dtype=bool)
    offset = 0
    for class_inverse, width in label_columns:
        membership[inverse, offset + class_inverse] = True
        offset += width
    class_group_counts = membership.sum(axis=0)

    # Start with the same group-level random allocation as the ordinary splitter.
    group_split = assign_splits(unique_groups, rng, val_frac, test_frac)
    # Use the actual initial fold sizes from assign_splits as the balancing targets.
    target_counts = np.bincount(group_split, minlength=3)
    group_counts = target_counts.copy()

    required_classes = np.flatnonzero(class_group_counts >= 3)
    required_classes = required_classes[np.argsort(class_group_counts[required_classes])]

    for class_idx in required_classes:
        for target_split in (1, 2, 0):
            if np.any(membership[:, class_idx] & (group_split == target_split)):
                continue

            candidates = []
            for group_idx in np.flatnonzero(membership[:, class_idx]):
                donor_split = int(group_split[group_idx])
                if donor_split == target_split:
                    continue
                donor_class_count = int(
                    np.sum(membership[:, class_idx] & (group_split == donor_split))
                )
                if donor_class_count <= 1:
                    continue

                # Do not remove the last representative of another sufficiently
                # common class from its donor split.
                other_required = np.flatnonzero(
                    membership[group_idx] & (class_group_counts >= 3)
                )
                breaks_coverage = any(
                    np.sum(membership[:, other] & (group_split == donor_split)) <= 1
                    for other in other_required
                )
                if breaks_coverage:
                    continue

                target_pressure = group_counts[target_split] / max(target_counts[target_split], 1)
                donor_pressure = group_counts[donor_split] / max(target_counts[donor_split], 1)
                rarity_cost = float(np.sum(1.0 / class_group_counts[other_required]))
                candidates.append((target_pressure - donor_pressure + rarity_cost, int(group_idx)))

            if candidates:
                _, chosen = min(candidates)
                donor_split = int(group_split[chosen])
                group_split[chosen] = target_split
                group_counts[donor_split] -= 1
                group_counts[target_split] += 1

    return group_split[inverse].astype(np.int8)


def stratified_sample(
    strata: np.ndarray,
    size: int,
    rng: np.random.Generator,
    min_cell: int = 5,
) -> np.ndarray:
    """Sample `size` indices with at least min_cell per stratum when possible."""
    strata = np.asarray(strata)
    keys, inv, counts = np.unique(strata, return_inverse=True, return_counts=True)
    n = len(strata)
    size = min(size, n)
    alloc = np.minimum(counts, min_cell).astype(int)
    remaining = size - int(alloc.sum())
    if remaining < 0:
        order = np.argsort(-counts)
        alloc[:] = 0
        left = size
        for i in order:
            take = min(counts[i], max(1, left // max(1, len(keys) - list(order).index(i))))
            take = min(take, left, counts[i])
            alloc[i] = take
            left -= take
            if left <= 0:
                break
        remaining = 0
    if remaining > 0:
        capacity = counts - alloc
        while remaining > 0 and capacity.sum() > 0:
            weights = capacity / capacity.sum()
            pick = int(rng.choice(len(keys), p=weights))
            if capacity[pick] > 0:
                alloc[pick] += 1
                capacity[pick] -= 1
                remaining -= 1
            else:
                capacity[pick] = 0
    chosen = []
    for k_i, k in enumerate(keys):
        idx = np.flatnonzero(inv == k_i)
        rng.shuffle(idx)
        chosen.append(idx[: alloc[k_i]])
    out = np.concatenate(chosen) if chosen else np.array([], dtype=int)
    rng.shuffle(out)
    return out.astype(int)


def sample_w3(
    event: np.ndarray,
    provenance: np.ndarray,
    size: int,
    rng: np.random.Generator,
    min_cell: int = 5,
    min_real_fraction: float = 0.7,
) -> np.ndarray:
    """Stratify by event class while enforcing min_real_fraction of real wells per cell."""
    event = np.asarray(event)
    provenance = np.asarray(provenance)
    keys = np.unique(event)
    pools = []
    for e in keys:
        mask = event == e
        real = np.flatnonzero(mask & (provenance == "real"))
        sim = np.flatnonzero(mask & (provenance != "real"))
        rng.shuffle(real)
        rng.shuffle(sim)
        pools.append((e, real, sim))
    per = max(min_cell, size // max(1, len(keys)))
    chosen = []
    for e, real, sim in pools:
        n_real = int(np.ceil(per * min_real_fraction))
        n_real = min(n_real, len(real))
        n_sim = min(per - n_real, len(sim))
        take = list(real[:n_real]) + list(sim[:n_sim])
        chosen.extend(take)
    chosen = np.array(chosen, dtype=int)
    if len(chosen) < size:
        rest = np.setdiff1d(np.arange(len(event)), chosen, assume_unique=False)
        rest_real = rest[provenance[rest] == "real"]
        rest_other = rest[provenance[rest] != "real"]
        rng.shuffle(rest_real)
        rng.shuffle(rest_other)
        fill = np.concatenate([rest_real, rest_other])[: size - len(chosen)]
        chosen = np.concatenate([chosen, fill])
    if len(chosen) > size:
        sim_mask = provenance[chosen] != "real"
        sim_idx = np.flatnonzero(sim_mask)
        rng.shuffle(sim_idx)
        drop = len(chosen) - size
        keep = np.ones(len(chosen), dtype=bool)
        keep[sim_idx[:drop]] = False
        if keep.sum() > size:
            keep[np.flatnonzero(keep)[size:]] = False
        chosen = chosen[keep]
    rng.shuffle(chosen)
    return chosen[:size].astype(int)


def assign_group_balanced_splits(
    groups: np.ndarray,
    strata: np.ndarray,
    failures: np.ndarray,
    provenance: np.ndarray,
    rng: np.random.Generator,
    val_frac: float = 0.10,
    test_frac: float = 0.20,
    n_restarts: int = 64,
) -> np.ndarray:
    """Allocate indivisible groups while balancing window-level composition.

    The objective balances total windows, normal/failure windows, event-class
    counts, provenance counts, and independent-group counts. A deterministic
    multi-start greedy allocator is used; all rows from a group remain together.
    This is a stratified allocation procedure, not a claim of population
    representativeness. Rare classes represented by fewer than three groups
    cannot be guaranteed in every split.
    """
    groups = np.asarray(groups)
    strata = np.asarray(strata)
    failures = np.asarray(failures, dtype=np.int8)
    provenance = np.asarray(provenance).astype(str)
    if groups.ndim != 1 or len(groups) == 0:
        raise ValueError("groups must be a non-empty 1-D array")
    if strata.ndim == 1:
        strata = strata[:, None]
    if strata.ndim != 2 or len(strata) != len(groups):
        raise ValueError("strata must be 1-D or 2-D with one row per group row")
    if len(failures) != len(groups) or len(provenance) != len(groups):
        raise ValueError("failures and provenance must match groups")
    if not 0 <= val_frac < 1 or not 0 <= test_frac < 1 or val_frac + test_frac >= 1:
        raise ValueError("val_frac and test_frac must be non-negative and sum to less than one")
    if n_restarts < 1:
        raise ValueError("n_restarts must be positive")

    unique_groups, inverse = np.unique(groups, return_inverse=True)
    n_groups = len(unique_groups)
    if n_groups < 3:
        return np.zeros(len(groups), dtype=np.int8)

    fractions = np.asarray([1.0 - val_frac - test_frac, val_frac, test_frac], dtype=float)
    if np.any(fractions <= 0):
        raise ValueError("train, validation, and test fractions must all be positive")

    # Group-level feature counts. These are allocation descriptors only;
    # they are never supplied to model fitting or threshold calibration.
    feature_columns = [
        np.ones(len(groups), dtype=float),
        (failures > 0).astype(float),
        (failures == 0).astype(float),
    ]
    feature_names = ["windows", "failure_windows", "normal_windows"]
    for col in range(strata.shape[1]):
        values = strata[:, col].astype(str)
        for value in np.unique(values):
            feature_columns.append((values == value).astype(float))
            feature_names.append(f"stratum_{col}_{value}")
    for value in np.unique(provenance):
        feature_columns.append((provenance == value).astype(float))
        feature_names.append(f"provenance_{value}")
    row_features = np.column_stack(feature_columns)
    group_features = np.zeros((n_groups, row_features.shape[1]), dtype=float)
    np.add.at(group_features, inverse, row_features)

    totals = group_features.sum(axis=0)
    targets = fractions[:, None] * totals[None, :]
    # Normalise each dimension so large-count features do not swamp rare,
    # scientifically important event/provenance dimensions.
    scales = np.maximum(totals, 1.0)
    weights = np.ones(len(scales), dtype=float)
    weights[:3] = [2.0, 2.0, 1.5]
    for j, name in enumerate(feature_names):
        if name.startswith("stratum_0_"):
            weights[j] = 1.5
        elif name.startswith("stratum_1_"):
            weights[j] = 1.0
        elif name.startswith("provenance_"):
            weights[j] = 1.5
    group_target = fractions * n_groups

    # Prioritise large and compositionally distinctive groups. Multiple seeded
    # tie-breakings reduce dependence on any one greedy ordering.
    rarity = np.sum(
        (group_features / np.maximum(totals, 1.0)[None, :]) ** 2
        * weights[None, :],
        axis=1,
    )
    size_priority = group_features[:, 0] / max(1.0, totals[0])
    priority = rarity + size_priority

    best_assignment = None
    best_score = float("inf")
    for _ in range(int(n_restarts)):
        tie = rng.random(n_groups)
        order = np.lexsort((tie, -(priority)))
        current = np.zeros((3, group_features.shape[1]), dtype=float)
        group_counts = np.zeros(3, dtype=int)
        assignment = np.full(n_groups, -1, dtype=np.int8)

        for position, group_idx in enumerate(order):
            remaining = n_groups - position
            empty_splits = np.flatnonzero(group_counts == 0)
            candidates = empty_splits.tolist() if remaining <= len(empty_splits) else [0, 1, 2]

            # Hard-assign the remaining independent groups needed to guarantee
            # coverage for any stratum represented by >=3 groups.
            unassigned = order[position:]
            for feature_idx in range(3, group_features.shape[1]):
                supporting = unassigned[group_features[unassigned, feature_idx] > 0]
                if len(supporting) == 0:
                    continue
                represented = int(np.sum(group_features[:, feature_idx] > 0))
                if represented < 3:
                    continue
                covered = {
                    int(s) for s in range(3)
                    if np.any((assignment == s) & (group_features[:, feature_idx] > 0))
                }
                missing = [s for s in range(3) if s not in covered]
                if len(supporting) <= len(missing):
                    if group_idx in supporting:
                        candidates = [s for s in candidates if s in missing]
            if not candidates:
                candidates = [0, 1, 2]
            best_split = None
            best_local = float("inf")
            for split_id in candidates:
                proposed = current.copy()
                proposed[split_id] += group_features[group_idx]
                proposed_counts = group_counts.copy()
                proposed_counts[split_id] += 1
                feature_error = np.sum(
                    weights[None, :]
                    * ((proposed - targets) / scales[None, :]) ** 2
                )
                count_error = 1.5 * np.sum(
                    ((proposed_counts - group_target) / max(1, n_groups)) ** 2
                )
                local_score = float(feature_error + count_error)
                if local_score < best_local:
                    best_local = local_score
                    best_split = split_id
            assignment[group_idx] = int(best_split)
            current[best_split] += group_features[group_idx]
            group_counts[best_split] += 1

        # Penalise loss of coverage for a class that has at least three
        # independent groups, while never duplicating or splitting a group.
        coverage_penalty = 0.0
        for j in range(3, group_features.shape[1]):
            represented = int(np.sum(group_features[:, j] > 0))
            if represented >= 3:
                for split_id in range(3):
                    if not np.any((assignment == split_id) & (group_features[:, j] > 0)):
                        coverage_penalty += 10.0 / represented
        final_feature_error = np.sum(
            weights[None, :] * ((current - targets) / scales[None, :]) ** 2
        )
        final_count_error = 1.5 * np.sum(
            ((group_counts - group_target) / max(1, n_groups)) ** 2
        )
        score = float(final_feature_error + final_count_error + coverage_penalty)
        if score < best_score:
            best_score = score
            best_assignment = assignment.copy()

    return best_assignment[inverse].astype(np.int8)
