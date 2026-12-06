
"""Build and load the experimental corpus (windows, domains, splits, meta)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np

from .augmentation import NigerianAugmentor
from .loaders import Series, load_all
from .fingerprint import corpus_fingerprint
from .preprocess import Normalizer, cap_rul, survival_event_from_rul
from .representation import MISSING_POLICIES, REPRESENTATIONS, centred_scale, centred_transform
from .sampling import assign_group_balanced_splits, assign_splits, sample_w3, stratified_sample
from .schema import (
    CHANNELS,
    DATASET_ID,
    DATASETS,
    N_CHANNELS,
    OFFSETS,
    STRESSORS,
    to_unified,
)


def _window_series(ser: Series, window: int, stride: int):
    X, n = ser.X, len(ser.X)

    if n < window:
        return [], [], [], [], [], [], []

    Xs, ruls, fails, events, hrs, groups, provs = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )

    prov = str(ser.meta.get("provenance", "unknown"))

    for start in range(0, n - window + 1, stride):
        end = start + window

        Xs.append(X[start:end])
        ruls.append(
            float(ser.rul_raw[end - 1])
            if ser.has_rul
            else float("nan")
        )
        fails.append(int(ser.fail[end - 1]))
        events.append(int(ser.event_class[end - 1]))
        hrs.append(1 if ser.has_rul else 0)
        groups.append(ser.unit)
        provs.append(prov)

    return Xs, ruls, fails, events, hrs, groups, provs


def _build_domain_block(
    series_list,
    dataset,
    window,
    stride,
    n_keep,
    rng,
    min_cell,
    is_w3,
    min_real_fraction,
):
    # First pass: count candidate windows without materialising them.
    counts = []
    total = 0

    for ser in series_list:
        n = len(ser.X)
        count = max(0, (n - window) // stride + 1)
        counts.append(count)
        total += count

    if total == 0:
        return {}

    # Store compact metadata for every candidate window.
    owner = np.empty(total, dtype=np.int32)
    starts = np.empty(total, dtype=np.int32)
    rul = np.empty(total, dtype=np.float32)
    fail = np.empty(total, dtype=np.int8)
    event = np.empty(total, dtype=np.int16)
    has_rul = np.empty(total, dtype=np.int8)
    group = np.empty(total, dtype=object)
    prov = np.empty(total, dtype=object)

    # Preserve the original candidate ordering:
    # series_list order, followed by increasing window start.
    offset = 0

    for series_idx, ser in enumerate(series_list):
        count = counts[series_idx]
        if count == 0:
            continue

        stop = offset + count
        window_starts = np.arange(count, dtype=np.int32) * stride
        ends = window_starts + window

        owner[offset:stop] = series_idx
        starts[offset:stop] = window_starts

        if ser.has_rul:
            rul[offset:stop] = ser.rul_raw[ends - 1]
        else:
            rul[offset:stop] = np.nan

        fail[offset:stop] = ser.fail[ends - 1]
        event[offset:stop] = ser.event_class[ends - 1]
        has_rul[offset:stop] = 1 if ser.has_rul else 0
        group[offset:stop] = ser.unit
        prov[offset:stop] = str(ser.meta.get("provenance", "unknown"))

        offset = stop

    n_keep = min(n_keep, total)

    # Keep the existing sampling algorithms and their RNG call order.
    if is_w3:
        idx = sample_w3(
            event,
            prov,
            n_keep,
            rng,
            min_cell=min_cell,
            min_real_fraction=min_real_fraction,
        )
    else:
        idx = stratified_sample(
            event.astype(object),
            n_keep,
            rng,
            min_cell=min_cell,
        )

    # Materialise only the selected windows.
    n_channels = int(series_list[0].X.shape[1])
    X = np.empty((len(idx), window, n_channels), dtype=np.float32)
    has_mask = "missing_mask" in series_list[0].meta
    mask = np.zeros(X.shape, dtype=bool) if has_mask else None

    for output_idx, candidate_idx in enumerate(idx):
        series_idx = int(owner[candidate_idx])
        window_start = int(starts[candidate_idx])
        X[output_idx] = series_list[series_idx].X[
            window_start:window_start + window
        ]
        if has_mask:
            mask[output_idx] = series_list[series_idx].meta["missing_mask"][
                window_start:window_start + window
            ]

    return {
        "X": X,
        **({"mask": mask} if has_mask else {}),
        "rul": rul[idx],
        "fail": fail[idx],
        "event": event[idx],
        "has_rul": has_rul[idx],
        "group": group[idx],
        "provenance": prov[idx],
    }


def build_corpus(cfg: Dict, raw_dir: Path, out_dir: Path) -> Dict:
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dcfg = cfg["data"]

    window = int(dcfg.get("window", 50))
    stride = int(dcfg.get("stride", 1))
    min_cell = int(dcfg.get("min_cell", 30))
    seed = int(cfg.get("seed", 42))

    rng = np.random.default_rng(seed)

    found, missing = load_all(raw_dir, cfg)

    if not found:
        raise RuntimeError(
            f"No datasets could be loaded from {raw_dir}. Missing: {missing}"
        )

    source_counts = dcfg.get("source_counts", {})
    target_counts = dcfg.get("target_counts", {})

    min_real = float(dcfg.get("w3_min_real_fraction", 0.70))
    rul_cap = float(dcfg.get("rul_cap", 130))

    aug = NigerianAugmentor(cfg["augmentation"], seed=seed)

    missing_policy = str(dcfg.get("w3_missing_policy", "zero_raw"))
    representation = str(dcfg.get("w3_representation", "global"))
    if missing_policy not in MISSING_POLICIES or representation not in REPRESENTATIONS:
        raise ValueError(f"unknown w3_missing_policy={missing_policy!r} or w3_representation={representation!r}")
    if representation == "window_centred" and missing_policy != "train_mean":
        raise ValueError("w3_representation=window_centred requires w3_missing_policy=train_mean")
    masks = {}                       # dataset -> never-observed flags, in that dataset's row order

    blocks = []
    meta_ds = {}
    source_row_offset = 0

    for name, series_list in found.items():
        # Preserve the originally requested counts for metadata reporting.
        requested_source = int(source_counts.get(name, 1000))
        requested_target = int(
            target_counts.get(name, requested_source)
        )
        frequency_flags = [
            str(ser.meta.get("axis", "")).lower() == "frequency"
            for ser in series_list
        ]
        if any(frequency_flags) and not all(frequency_flags):
            raise ValueError(
                f"{name} mixes frequency-domain and non-frequency series; "
                "separate modalities before corpus construction."
            )
        frequency_domain = bool(frequency_flags) and all(frequency_flags)

        blk = _build_domain_block(
            series_list,
            name,
            window,
            stride,
            requested_source,
            rng,
            min_cell,
            is_w3=(name == "w3"),
            min_real_fraction=min_real,
        )

        # Record requested counts even when a dataset produces no windows.
        if not blk:
            meta_ds[name] = {
                "n_source": 0,
                "n_target": 0,
                "has_rul": False,
                "requested_source": requested_source,
                "requested_target": requested_target,
            }
            continue

        X_src = np.nan_to_num(
            to_unified(blk["X"], name),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).astype(np.float32)

        split_args = {
            "val_frac": float(dcfg.get("split", {}).get("val", 0.10)),
            "test_frac": float(dcfg.get("split", {}).get("test", 0.20)),
        }
        if name == "w3":
            group_strata = np.empty((len(blk["event"]), 2), dtype=object)
            group_strata[:, 0] = blk["event"].astype(str)
            group_strata[:, 1] = blk["provenance"].astype(str)
            split_src = assign_group_balanced_splits(
                blk["group"],
                group_strata,
                blk["fail"],
                blk["provenance"],
                rng,
                **split_args,
            )
        else:
            split_src = assign_splits(blk["group"], rng, **split_args)

        group_to_split = {}

        for g, s in zip(blk["group"], split_src):
            group_to_split[str(g)] = int(s)

        split_group_counts = {
            label: int(len({str(g) for g, split_id in zip(blk["group"], split_src) if int(split_id) == split_value}))
            for split_value, label in ((0, "train"), (1, "validation"), (2, "test"))
        }
        split_event_group_counts = {}
        if name == "w3":
            group_events = {}
            for g, event_id in zip(blk["group"], blk["event"]):
                group_events.setdefault(str(g), set()).add(int(event_id))
            for split_value, label in ((0, "train"), (1, "validation"), (2, "test")):
                selected_groups = [g for g, split_id in group_to_split.items() if split_id == split_value]
                split_event_group_counts[label] = {
                    str(event_id): int(sum(event_id in group_events[g] for g in selected_groups))
                    for event_id in sorted({e for events in group_events.values() for e in events})
                }

        n = len(X_src)

        has_rul0 = np.where(
            np.isnan(blk["rul"]),
            0,
            blk["has_rul"],
        ).astype(np.int8)

        # Source-domain block.
        blocks.append({
            "X": X_src,
            "rul": cap_rul(blk["rul"], rul_cap),
            "fail": blk["fail"].astype(np.float32),
            "event": blk["event"],
            "has_rul": has_rul0,
            "survival_event": survival_event_from_rul(blk["rul"], rul_cap),
            "domain": np.zeros(n, dtype=np.int8),
            "split": split_src,
            "dataset": np.full(
                n,
                DATASET_ID[name],
                dtype=np.int8,
            ),
            "label_avail": np.ones(n, dtype=np.int8),
            "n_gaps": np.zeros(n, dtype=np.int16),
            "flags": np.zeros((n, len(STRESSORS)), dtype=np.int8),
            "group": blk["group"],
            "base": np.full(n, -1, dtype=np.int64),
        })

        # Frequency bins are not time samples. Until frequency-domain views and
        # stressors are implemented and validated, do not fabricate a target domain.
        # Target-domain views are augmented observations and may outnumber
        # source parents. Sampling with replacement preserves the requested
        # Table 3.11 quota; every view still inherits its parent's group/split.
        n_tgt = 0 if frequency_domain else max(0, requested_target)

        tgt_idx = rng.choice(
            n,
            size=n_tgt,
            replace=(n_tgt > n),
        )

        if blk.get("mask") is not None and missing_policy != "zero_raw":
            masks[name] = np.concatenate([blk["mask"], blk["mask"][tgt_idx]], axis=0)

        X_t_list = []
        gaps = []
        stressor_flags = []

        applied_counts = {
            s: 0
            for s in STRESSORS
        }

        for i in tgt_idx:
            x_aug, info = aug.apply(
                blk["X"][i].copy(),
                name,
                stressors=None,
                force=False,
            )

            X_t_list.append(
                to_unified(
                    np.nan_to_num(
                        x_aug,
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    ).astype(np.float32),
                    name,
                )
            )

            gaps.append(int(info.get("n_gaps", 0)))
            applied = set(info.get("applied", []))
            stressor_flags.append([int(s in applied) for s in STRESSORS])

            for s in info.get("applied", []):
                if s in applied_counts:
                    applied_counts[s] += 1

        rates = {
            s: applied_counts[s] / max(1, n_tgt)
            for s in STRESSORS
        }

        label_frac = float(
            dcfg.get("target_label_fraction", 0.30)
        )

        label_avail1 = (
            rng.random(n_tgt) < label_frac
        ).astype(np.int8)

        split_tgt = np.array(
            [
                group_to_split[str(g)]
                for g in blk["group"][tgt_idx]
            ],
            dtype=np.int8,
        )

        # Target-domain block.
        blocks.append({
            # n_tgt == 0 is legal (e.g. frequency-domain ESPset has no valid time-domain augmentation)
            "X": (np.stack(X_t_list).astype(np.float32) if X_t_list
                  else np.zeros((0,) + X_src.shape[1:], dtype=np.float32)),
            "rul": cap_rul(
                blk["rul"][tgt_idx],
                rul_cap,
            ),
            "fail": blk["fail"][tgt_idx].astype(np.float32),
            "event": blk["event"][tgt_idx],
            "has_rul": np.where(
                np.isnan(blk["rul"][tgt_idx]),
                0,
                blk["has_rul"][tgt_idx],
            ).astype(np.int8),
            "survival_event": survival_event_from_rul(blk["rul"][tgt_idx], rul_cap),
            "domain": np.ones(n_tgt, dtype=np.int8),
            "split": split_tgt,
            "dataset": np.full(
                n_tgt,
                DATASET_ID[name],
                dtype=np.int8,
            ),
            "label_avail": label_avail1,
            "n_gaps": np.asarray(
                gaps,
                dtype=np.int16,
            ),
            "flags": np.asarray(
                stressor_flags,
                dtype=np.int8,
            ).reshape(n_tgt, len(STRESSORS)),
            "group": blk["group"][tgt_idx],
            "base": (
                source_row_offset + tgt_idx
            ).astype(np.int64),
        })

        source_row_offset += n + n_tgt

        real_frac = (
            float(
                (blk["provenance"] == "real").mean()
            )
            if name == "w3"
            else None
        )

        # Store both requested and actual counts.
        meta_ds[name] = {
            "n_source": int(n),
            "n_target": int(n_tgt),
            "has_rul": bool(has_rul0.any()),
            "requested_source": requested_source,
            "requested_target": requested_target,
            "target_views_per_source": float(n_tgt / n) if n else 0.0,
            "target_sampling_policy": (
                "disabled_no_time_axis" if frequency_domain else
                ("with_replacement" if n_tgt > n else "without_replacement")
            ),
            "input_axis": "frequency" if frequency_domain else "time_or_record",
            "split_strategy": "group_balanced_multilabel_v1" if name == "w3" else "random_group",
            "split_group_counts": split_group_counts,
            "split_event_group_counts": split_event_group_counts,
            "split_provenance_group_counts": (
                {
                    label: {
                        provenance: int(sum(
                            str(blk["provenance"][np.flatnonzero(blk["group"] == g)[0]]) == provenance
                            for g in np.unique(blk["group"])
                            if group_to_split[str(g)] == split_value
                        ))
                        for provenance in ("real", "simulated")
                    }
                    for split_value, label in ((0, "train"), (1, "validation"), (2, "test"))
                } if name == "w3" else {}
            ),
            "target_domain_policy": (
                "disabled_no_time_axis" if frequency_domain else "augmented"
            ),
            "stressor_rates_target": rates,
            "real_fraction_source": real_frac,
            "channels": [
                c
                for c, _ in CHANNELS[name]
            ],
            "raw_missing_fraction_by_channel": (
                {
                    channel: float(np.average(
                        [ser.meta.get("missing_fraction_by_channel", {}).get(channel, 0.0)
                         for ser in series_list],
                        weights=[len(ser.X) for ser in series_list],
                    ))
                    for channel, _ in CHANNELS[name]
                } if name == "w3" else {}
            ),
            "all_missing_series_count_by_channel": (
                {
                    channel: int(sum(
                        channel in ser.meta.get("all_missing_channels", [])
                        for ser in series_list
                    ))
                    for channel, _ in CHANNELS[name]
                } if name == "w3" else {}
            ),
        }

    if not blocks:
        raise RuntimeError("No datasets could be loaded")

    def cat(key):
        return np.concatenate(
            [b[key] for b in blocks],
            axis=0,
        )

    corpus = {
        k: cat(k)
        for k in [
            "X",
            "rul",
            "fail",
            "event",
            "has_rul",
            "survival_event",
            "domain",
            "split",
            "dataset",
            "label_avail",
            "n_gaps",
            "flags",
            "group",
            "base",
        ]
    }

    # Fit normalizers using source-domain training windows only.
    src_train = (
        (corpus["domain"] == 0)
        & (corpus["split"] == 0)
    )

    iqr_k = float(dcfg.get("iqr_k", 1.5))

    normalizers = {}
    X = corpus["X"].copy()

    for d in DATASETS:
        o = OFFSETS[d]
        nch = len(CHANNELS[d])
        rows_all = np.flatnonzero(corpus["dataset"] == DATASET_ID[d])
        if len(rows_all) == 0:
            continue

        rows_fit = np.flatnonzero(
            src_train
            & (corpus["dataset"] == DATASET_ID[d])
        )

        if len(rows_fit) == 0:
            raise ValueError(
                f"{d}: no source-domain training rows are available for normalisation; "
                "refusing to fit statistics on validation/test data."
            )

        sub = X[rows_fit][:, :, o:o + nch]

        mask = masks.get(d)
        if mask is not None:
            # Rows of this dataset appear in corpus order: source block, then target block.
            if len(mask) != len(rows_all):
                raise RuntimeError(f"{d}: missing-value mask is not aligned with the corpus rows")
            local_fit = np.searchsorted(rows_all, rows_fit)
            sub = np.where(mask[local_fit], np.nan, sub)

        centred = d == "w3" and representation == "window_centred"
        nrm = Normalizer(
            iqr_k=iqr_k
        ).fit(sub)

        record = nrm.to_dict()
        if mask is not None:
            record["missing_policy"] = missing_policy

        raw_block = X[rows_all][:, :, o:o + nch]

        if centred:
            fit_raw = X[rows_fit][:, :, o:o + nch]
            scale = centred_scale(fit_raw, mask[local_fit])
            record.update(representation="window_centred", std=scale.tolist(),
                          mean=[0.0] * nch, clip_z=10.0)
            transformed, level = centred_transform(raw_block, scale, mask)
            levels = np.zeros((len(X), nch), dtype=np.float64)
            levels[rows_all] = level
            corpus["w3_level"] = levels
        else:
            transformed = nrm.transform(nrm.clip(raw_block))
            if mask is not None:
                transformed = np.where(mask, 0.0, transformed).astype(np.float32)

        normalizers[d] = record

        X[
            np.ix_(
                rows_all,
                np.arange(X.shape[1]),
                np.arange(o, o + nch),
            )
        ] = transformed

        other = np.r_[
            np.arange(0, o),
            np.arange(o + nch, N_CHANNELS),
        ]

        if len(other):
            X[
                np.ix_(
                    rows_all,
                    np.arange(X.shape[1]),
                    other,
                )
            ] = 0.0

    corpus["X"] = X

    # ---------------------------------------------------------
    # Metadata expected by preparation and evaluation scripts.
    # ---------------------------------------------------------

    # Compare actual and requested source/target counts.
    shortfalls = []

    for name, counts in meta_ds.items():
        for domain, actual_key, requested_key in (
            (
                "source",
                "n_source",
                "requested_source",
            ),
            (
                "target",
                "n_target",
                "requested_target",
            ),
        ):
            actual = int(
                counts.get(actual_key, 0)
            )

            requested = int(
                counts.get(requested_key, actual)
            )

            if actual < requested:
                shortfalls.append(
                    f"{name} {domain}: "
                    f"{actual}/{requested} windows"
                )

    # Calculate the primary task-training prevalence on source-domain training rows only.
    prevalence_outside_8_20pct = []

    labelled_train = (
        (corpus["domain"] == 0)
        & (corpus["split"] == 0)
        & corpus["label_avail"].astype(bool)
    )

    for name in DATASETS:
        rows = (
            labelled_train
            & (corpus["dataset"] == DATASET_ID[name])
        )

        if not rows.any():
            continue

        prevalence = float(
            corpus["fail"][rows].mean()
        )

        if not 0.08 <= prevalence <= 0.20:
            prevalence_outside_8_20pct.append(
                f"{name} ({prevalence:.1%})"
            )

    # Keep both metadata names for backward compatibility.
    meta = {
        "n_total": int(len(corpus["X"])),
        "n_source": int(
            (corpus["domain"] == 0).sum()
        ),
        "n_target": int(
            (corpus["domain"] == 1).sum()
        ),
        "window": window,
        "stride": stride,
        "survival_event_policy": "1=known residual failure time at or below RUL cap; 0=right-censored at cap or no RUL",
        "n_channels": N_CHANNELS,
        "seed": seed,
        "target_label_fraction": float(dcfg.get("target_label_fraction", 0.0)),
        "datasets": meta_ds,
        "missing": missing,
        "missing_datasets": missing,
        "shortfalls": shortfalls,
        "prevalence_outside_8_20pct": (
            prevalence_outside_8_20pct
        ),
        "normalizers": normalizers,
        "split_counts": {
            str(s): int(
                (corpus["split"] == s).sum()
            )
            for s in (0, 1, 2)
        },
    }

    # Persist a content-addressed identity covering every array and metadata field.
    meta["fingerprint"] = corpus_fingerprint(corpus, meta)

    np.savez_compressed(
        out_dir / "corpus.npz",
        **corpus,
    )

    with open(
        out_dir / "corpus_meta.json",
        "w",
    ) as f:
        json.dump(
            meta,
            f,
            indent=2,
            default=str,
        )

    print(
        f"Corpus: n_total={meta['n_total']} "
        f"source={meta['n_source']} "
        f"target={meta['n_target']}"
    )

    if missing:
        print("MISSING:", missing)

    return {
        "corpus": corpus,
        "meta": meta,
    }


def load_corpus(processed_dir: Path) -> Dict:
    processed_dir = Path(processed_dir)

    data = np.load(
        processed_dir / "corpus.npz",
        allow_pickle=True,
    )

    corpus = {
        k: data[k]
        for k in data.files
    }

    with open(
        processed_dir / "corpus_meta.json"
    ) as f:
        meta = json.load(f)

    # Legacy corpora are fingerprinted on load. New corpora are verified against
    # their persisted digest so modified arrays cannot silently reuse checkpoints.
    expected_fingerprint = meta.get("fingerprint")
    actual_fingerprint = corpus_fingerprint(corpus, meta)
    if expected_fingerprint and expected_fingerprint != actual_fingerprint:
        raise ValueError(
            "Processed corpus fingerprint mismatch: corpus.npz or corpus_meta.json "
            "has changed since this corpus was prepared. Rebuild or restore the "
            "matching processed corpus before training."
        )
    meta["fingerprint"] = actual_fingerprint

    return {
        "corpus": corpus,
        "meta": meta,
    }
