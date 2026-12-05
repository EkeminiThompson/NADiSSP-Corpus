"""Deployment simulation (Objective 4; Tables 3.20, 4.10-4.12).

What is *measured* here and what is not
* Packet loss     : measured -- random time-step loss on held-out test windows, imputed, scored.
* Self-learning   : measured on a SIMULATED outage (parametric sensor drift grows with outage length);
                    the online update is a buffered fine-tune with an EWC penalty. Epochs-to-recovery are
                    epochs of that procedure on this data, not field observations.
* Latency         : measured on THIS machine only (ONNX Runtime, CPU). Jetson / Raspberry Pi / A100 figures of
                    Table 4.10 are not measured here; run `scripts/benchmark_latency.py` on those devices.
"""

from __future__ import annotations

import copy
import platform
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from ..data.schema import CHANNELS, DATASETS, OFFSETS, role_indices
from ..models.nadip import NADIP, masked_bce, masked_mse
from ..training.data import Bundle
from ..training.runner import DEVICE, predict
from .metrics import auprc, best_f1_threshold, f1_at, rul_rmse


def drop_and_impute(X: np.ndarray, rate: float, mode: str, rng: np.random.Generator) -> np.ndarray:
    n, T, C = X.shape
    lost = rng.random((n, T)) < rate
    out = X.copy()
    if mode == "zero_fill":
        out[lost] = 0.0
        return out
    if mode in {"window_backfill_ffill", "edge_cache"}:
        # Legacy "edge_cache" is accepted for compatibility, but this is not a
        # persistent prior-window cache: it backfills the leading part of the
        # current completed window from its first observed sample, then ffill.
        idx = np.where(~lost, np.arange(T)[None, :], -1)
        np.maximum.accumulate(idx, axis=1, out=idx)
        leading = idx < 0
        first = np.where(~lost, np.arange(T)[None, :], T).min(axis=1)
        all_lost = first == T
        idx = np.where(leading, np.minimum(first, T - 1)[:, None], idx)
        imputed = np.take_along_axis(out, idx[:, :, None], axis=1)
        imputed[all_lost] = 0.0
        return imputed
    if mode != "ffill":
        raise ValueError(f"Unknown imputation mode: {mode}")
    idx = np.where(~lost, np.arange(T)[None, :], -1)
    np.maximum.accumulate(idx, axis=1, out=idx)
    leading = idx < 0
    idx = np.maximum(idx, 0)
    imputed = np.take_along_axis(out, idx[:, :, None], axis=1)
    imputed[leading] = 0.0
    return imputed


def packet_loss_curve(trained, bundle: Bundle, rows: np.ndarray, thr: float, rates: List[float], seed: int = 42,
                      edge_cache_above: float = 0.30) -> List[Dict]:
    X = bundle.X[torch.from_numpy(rows)].numpy()
    y, has, rul = bundle.fail[rows].numpy(), bundle.has_rul[rows].numpy(), bundle.rul[rows].numpy()
    res, base = [], None
    for p in rates:
        rng = np.random.default_rng(seed)
        mode = "none" if p == 0 else ("window_backfill_ffill" if p > edge_cache_above else "ffill")
        Xp = X if p == 0 else drop_and_impute(X, p, mode, rng)
        out = trained.predict(torch.from_numpy(Xp), bundle.dataset[rows])
        a = auprc(y, out["fail_prob"])
        base = a if p == 0 else base
        res.append({"packet_loss": p, "imputation": mode, "auprc": a, "f1": f1_at(y, out["fail_prob"], thr),
                    "rul_rmse": rul_rmse(rul, out["rul"], has),
                    "auprc_drop_pct": float(100 * (base - a) / base) if base and not np.isnan(a) else float("nan")})
    return res


def apply_sensor_drift(X: np.ndarray, dataset_ids: np.ndarray, strength: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = X.copy()
    T = X.shape[1]
    ramp = (0.5 + 0.5 * np.linspace(0, 1, T))[None, :, None]
    for di, name in enumerate(DATASETS):
        rows = np.flatnonzero(dataset_ids == di)
        cols = OFFSETS[name] + role_indices(name, ["pressure", "temperature", "vibration"])
        if len(rows) == 0 or len(cols) == 0:
            continue
        sign = rng.choice([-1.0, 1.0], size=len(cols))
        out[np.ix_(rows, np.arange(T), cols)] += strength * sign[None, None, :] * ramp
    return out


def ewc_fisher(model: NADIP, bundle: Bundle, rows: np.ndarray, n: int = 256, seed: int = 0) -> Dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    rows = rng.choice(rows, size=min(n, len(rows)), replace=False)
    fisher = {k: torch.zeros_like(p) for k, p in model.named_parameters() if p.requires_grad}
    model.eval()
    for r in rows:
        model.zero_grad()
        t = torch.tensor([r])
        out = model(bundle.X[t].to(DEVICE))
        loss = masked_mse(out["rul"] / model.rul_scale, bundle.rul[t].to(DEVICE) / model.rul_scale,
                          bundle.has_rul[t].to(DEVICE)) + masked_bce(out["fail_logit"], bundle.fail[t].to(DEVICE),
                                                                      torch.ones(1, dtype=torch.bool, device=DEVICE))
        loss.backward()
        for k, p in model.named_parameters():
            if p.grad is not None and k in fisher:
                fisher[k] += p.grad.detach() ** 2 / len(rows)
    model.zero_grad()
    return fisher


def first_recovery_epoch(reconnection_auprc: float, recovery_curve: List[Dict], clean_validation_auprc: float, tol: float = 0.02):
    """Return 0 if recovered at reconnection, first qualifying epoch, or None.

    Recovery is defined against a separate, group-held-out validation subset.
    """
    if np.isfinite(reconnection_auprc) and np.isfinite(clean_validation_auprc) and reconnection_auprc >= clean_validation_auprc - tol:
        return 0
    if not np.isfinite(clean_validation_auprc):
        return None
    for point in recovery_curve:
        value = point.get("validation_auprc")
        if value is not None and np.isfinite(value) and value >= clean_validation_auprc - tol:
            return int(point["epoch"])
    return None


def simulate_outage(trained, bundle: Bundle, hours: float, cfg: Dict, seed: int = 42, tol: float = 0.02) -> Dict:
    """Simulate labelled-buffer adaptation with group-held-out model selection.

    Target-validation groups are partitioned before adaptation: one partition supplies
    labelled adaptation data and a disjoint partition selects the epoch. Held-out test
    labels are never used for checkpoint selection and are scored only after selection.
    This is supervised buffered adaptation, not inference-only or unsupervised learning.
    """
    dep = cfg["deployment"]
    if trained.model is None:
        return {"note": "needs a NADIP transformer"}
    rows_te = bundle.idx("test", 1)
    rows_target_val = bundle.idx("val", 1, labelled=True)
    rows_src = bundle.idx("train", 0)
    if min(len(rows_te), len(rows_target_val), len(rows_src)) == 0:
        return {"note": "needs target val/test rows and source train rows"}

    # Split by parent group to prevent windows from the same group entering both
    # the adaptation buffer and the validation-based checkpoint selector.
    groups = np.asarray(bundle.group[rows_target_val]).astype(str)
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        raise ValueError("Outage evaluation requires at least two target-validation groups for group-disjoint adaptation/selection.")
    rng_split = np.random.default_rng(seed + 1701)
    shuffled_groups = rng_split.permutation(unique_groups)
    n_select_groups = max(1, int(np.ceil(0.20 * len(shuffled_groups))))
    n_select_groups = min(n_select_groups, len(shuffled_groups) - 1)
    select_groups = shuffled_groups[:n_select_groups]
    adapt_groups = shuffled_groups[n_select_groups:]
    rows_adapt = rows_target_val[np.isin(groups, adapt_groups)]
    rows_select = rows_target_val[np.isin(groups, select_groups)]
    if len(rows_adapt) < 2 or len(rows_select) == 0:
        raise ValueError("Group-disjoint outage split produced insufficient adaptation or selection rows.")

    strength = dep["drift_max_std"] * min(1.0, np.log1p(hours) / np.log1p(dep["outage_windows"]["quarter"]))
    use_w = trained.variant.use_weibull
    y_test = bundle.fail[rows_te].numpy()
    X_test_clean = bundle.X[rows_te]
    X_test_drift = torch.from_numpy(apply_sensor_drift(X_test_clean.numpy(), bundle.dataset[rows_te], strength, seed))

    X_adapt = torch.from_numpy(apply_sensor_drift(bundle.X[rows_adapt].numpy(), bundle.dataset[rows_adapt], strength, seed + 1))
    X_select_clean = bundle.X[rows_select]
    X_select_drift = torch.from_numpy(apply_sensor_drift(X_select_clean.numpy(), bundle.dataset[rows_select], strength, seed + 2))
    y_select = bundle.fail[rows_select].numpy()

    # Respect the configured edge-cache horizon using adaptation groups only.
    cache_hours = dep.get("cache_limit_hours", 72)
    keep = len(rows_adapt) if hours <= cache_hours else max(4, int(0.1 * len(rows_adapt)))
    keep = min(keep, len(rows_adapt))
    rng = np.random.default_rng(seed)
    sel = rng.permutation(len(rows_adapt))[:keep]
    if len(sel) < 2:
        raise ValueError("Outage adaptation buffer contains fewer than two rows.")

    # Selection baseline and reconnection score are computed on the same held-out
    # validation groups. Test data is not involved in any training or selection.
    clean_validation = auprc(y_select, predict(trained.model, X_select_clean, use_w)["fail_prob"])
    reconnect_validation = auprc(y_select, predict(trained.model, X_select_drift, use_w)["fail_prob"])

    model = copy.deepcopy(trained.model)
    fisher = ewc_fisher(model, bundle, rows_src, seed=seed)
    anchor = {k: p.detach().clone() for k, p in model.named_parameters() if k in fisher}
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=dep.get("recovery_lr", 1e-4))
    bs = cfg["training"]["batch_size"]
    curve, best_epoch, best_validation, best_model = [], None, -float("inf"), None
    for ep in range(1, dep["recovery_max_epochs"] + 1):
        model.train()
        for i in range(0, len(sel), bs):
            b = sel[i:i + bs]
            if len(b) < 2:
                continue
            r = torch.from_numpy(rows_adapt[b])
            out = model(X_adapt[b].to(DEVICE))
            loss = masked_mse(out["rul"] / model.rul_scale, bundle.rul[r].to(DEVICE) / model.rul_scale, bundle.has_rul[r].to(DEVICE)) \
                + masked_bce(out["fail_logit"], bundle.fail[r].to(DEVICE), torch.ones(len(b), dtype=torch.bool, device=DEVICE))
            pen = sum((fisher[k] * (p - anchor[k]) ** 2).sum() for k, p in model.named_parameters() if k in fisher)
            loss = loss + 0.5 * dep["ewc_lambda"] * pen
            opt.zero_grad()
            loss.backward()
            opt.step()

        validation_score = auprc(y_select, predict(model, X_select_drift, use_w)["fail_prob"])
        curve.append({"epoch": ep, "validation_auprc": validation_score})
        if np.isfinite(validation_score) and validation_score > best_validation:
            best_validation = float(validation_score)
            best_epoch = ep
            best_model = copy.deepcopy(model).eval()

    if best_model is None:
        raise RuntimeError("No finite validation AUPRC was produced; no adapted checkpoint can be selected.")

    # Held-out test is evaluated only after validation has selected the checkpoint.
    clean_test = auprc(y_test, predict(trained.model, X_test_clean, use_w)["fail_prob"])
    reconnect_test = auprc(y_test, predict(trained.model, X_test_drift, use_w)["fail_prob"])
    selected_test = auprc(y_test, predict(best_model, X_test_drift, use_w)["fail_prob"])
    last_test = auprc(y_test, predict(model, X_test_drift, use_w)["fail_prob"])
    recovered_at = first_recovery_epoch(reconnect_validation, curve, clean_validation, tol)

    return {
        "outage_hours": hours,
        "drift_strength_std": float(strength),
        "adaptation_buffer_rows": int(len(sel)),
        "buffer_rows": int(len(sel)),  # backward-compatible alias used by deployment audit/tests
        "adaptation_groups": int(len(adapt_groups)),
        "selection_groups": int(len(select_groups)),
        "selection_protocol": "group-disjoint target-validation groups; maximize drifted-validation AUPRC",
        "adaptation_protocol": "labelled target-validation buffer; supervised fine-tuning with EWC",
        "test_labels_used_for_selection": False,
        "clean_validation_auprc": float(clean_validation),
        "reconnection_validation_auprc": float(reconnect_validation),
        "clean_test_auprc": float(clean_test),
        "reconnection_test_auprc": float(reconnect_test),
        "recovery_curve": curve,
        "epochs_to_recovery_validation": recovered_at,
        "best_epoch_selected_on_validation": int(best_epoch),
        "best_validation_auprc": float(best_validation),
        "selected_model_test_auprc": float(selected_test),
        "last_epoch_test_auprc": float(last_test),
        "last_epoch_minus_selected_test_auprc": float(last_test - selected_test),
        "recovery_tolerance": tol,
        "evaluated_with": "transformer only (XGBoost stage not updated online)",
        "note": "Simulated sensor drift and labelled-buffer adaptation; not field-observed outage recovery."
    }

class _Export(nn.Module):
    def __init__(self, model: NADIP, use_weibull: bool):
        super().__init__()
        self.m, self.use_weibull = model, use_weibull

    def forward(self, x):
        out = self.m(x)
        rul = self.m.weibull.rul_median(out["z"]) if self.use_weibull else out["rul"]
        return rul.clamp(0, self.m.rul_scale), torch.sigmoid(out["fail_logit"])


def export_onnx(trained, path: Path, window: int, n_channels: int, opset: int = 17) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    m = _Export(copy.deepcopy(trained.model).cpu().eval(), trained.variant.use_weibull).eval()
    x = torch.randn(2, window, n_channels)
    import inspect
    # torch >= 2.5 defaults to the dynamo exporter (needs onnxscript); torch 2.2 has no `dynamo` kwarg at all
    extra = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(m, (x,), str(path), input_names=["window"], output_names=["rul", "fail_prob"],
                      dynamic_axes={"window": {0: "batch"}, "rul": {0: "batch"}, "fail_prob": {0: "batch"}},
                      opset_version=opset, **extra)
    return path


def quantize_int8(src: Path, dst: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)
    return dst


def ort_session(path: Path):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def benchmark_onnx(path: Path, window: int, n_channels: int, repeats: int = 200, warmup: int = 10) -> Dict:
    sess = ort_session(path)
    x = np.random.randn(1, window, n_channels).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {"window": x})
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter(); sess.run(None, {"window": x}); ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    return {"model": Path(path).name, "mean_ms": float(ts.mean()), "p95_ms": float(np.percentile(ts, 95)),
            "throughput_seq_per_s": float(1000.0 / ts.mean()), "repeats": repeats, "batch": 1, "threads": 1,
            "host": {"machine": platform.machine(), "processor": platform.processor() or "unknown",
                     "cpu_count": __import__("os").cpu_count(), "system": platform.platform()},
            "target_ms": 120, "meets_120ms_on_this_host": bool(ts.mean() < 120),
            "note": "Measured on this host only. Not a measurement of Jetson / Raspberry Pi / A100."}


def onnx_parity(trained, path: Path, X: torch.Tensor) -> Dict:
    m = _Export(copy.deepcopy(trained.model).cpu().eval(), trained.variant.use_weibull).eval()
    with torch.no_grad():
        r, f = m(X)
    o = ort_session(path).run(None, {"window": X.numpy().astype(np.float32)})
    return {"max_abs_diff_rul": float(np.abs(r.numpy() - o[0]).max()), "max_abs_diff_fail": float(np.abs(f.numpy() - o[1]).max())}


def onnx_auprc(path: Path, bundle: Bundle, rows: np.ndarray) -> float:
    sess = ort_session(path)
    X = bundle.X[torch.from_numpy(rows)].numpy().astype(np.float32)
    p = np.concatenate([sess.run(None, {"window": X[i:i + 256]})[1] for i in range(0, len(X), 256)])
    return auprc(bundle.fail[rows].numpy(), p)
