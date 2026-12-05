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
    if mode == "edge_cache":
        # Backfill leading missing telemetry from the first available value,
        # then carry the most recent available value forward.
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
        mode = "none" if p == 0 else ("edge_cache" if p > edge_cache_above else "ffill")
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


def simulate_outage(trained, bundle: Bundle, hours: float, cfg: Dict, seed: int = 42, tol: float = 0.02) -> Dict:
    """Simulate labelled-buffer adaptation without using test labels for model selection.

    Target validation rows are split into disjoint adaptation and monitor subsets.
    The adaptation subset updates the Transformer; the monitor subset selects the
    best epoch. The held-out test set is evaluated only at clean baseline,
    reconnection, and once after checkpoint selection.
    """
    dep = cfg["deployment"]
    if trained.model is None:
        return {"note": "needs a NADIP transformer"}
    rows_te = bundle.idx("test", 1)
    rows_buf = bundle.idx("val", 1, labelled=True)
    rows_src = bundle.idx("train", 0)
    if min(len(rows_te), len(rows_buf), len(rows_src)) == 0:
        return {"note": "needs target validation/test rows and source train rows"}

    strength = dep["drift_max_std"] * min(
        1.0, np.log1p(hours) / np.log1p(dep["outage_windows"]["quarter"])
    )
    use_w = trained.variant.use_weibull
    y_test = bundle.fail[rows_te].numpy()
    X_test_clean = bundle.X[torch.from_numpy(rows_te)]
    X_test_drift = torch.from_numpy(
        apply_sensor_drift(X_test_clean.numpy(), bundle.dataset[rows_te], strength, seed)
    )

    # Select the available recovery buffer, then stratify it into disjoint
    # adaptation and checkpoint-monitor subsets.
    rng = np.random.default_rng(seed)
    cache_hours = dep.get("cache_limit_hours", 72)
    keep = len(rows_buf) if hours <= cache_hours else max(4, int(0.1 * len(rows_buf)))
    selected = rng.permutation(len(rows_buf))[:keep]
    labels = bundle.fail[rows_buf[selected]].numpy().astype(int)
    adapt_local, monitor_local = [], []
    for cls in (0, 1):
        cls_idx = selected[labels == cls]
        rng.shuffle(cls_idx)
        if len(cls_idx) < 2:
            adapt_local.extend(cls_idx.tolist())
            continue
        n_monitor = max(1, int(round(0.20 * len(cls_idx))))
        n_monitor = min(n_monitor, len(cls_idx) - 1)
        monitor_local.extend(cls_idx[:n_monitor].tolist())
        adapt_local.extend(cls_idx[n_monitor:].tolist())
    adapt_local = np.asarray(adapt_local, dtype=int)
    monitor_local = np.asarray(monitor_local, dtype=int)
    if len(adapt_local) < 2 or len(monitor_local) < 2:
        return {
            "outage_hours": hours, "drift_strength_std": float(strength),
            "buffer_rows": int(len(selected)),
            "note": "insufficient labelled rows for disjoint adaptation and monitor subsets",
            "adaptation_protocol": "labelled_target_validation_buffer_supervised",
        }

    adapt_rows = rows_buf[adapt_local]
    monitor_rows = rows_buf[monitor_local]
    X_buf_all = apply_sensor_drift(
        bundle.X[torch.from_numpy(rows_buf[selected])].numpy(),
        bundle.dataset[rows_buf[selected]], strength, seed + 1
    )
    # Map local indices within selected[] to the drifted buffer arrays.
    X_adapt = torch.from_numpy(X_buf_all[np.isin(selected, adapt_local)])
    X_monitor = torch.from_numpy(X_buf_all[np.isin(selected, monitor_local)])
    # Preserve the selected-order mapping explicitly; np.isin retains selected order.
    adapt_order = np.asarray([i for i, v in enumerate(selected) if v in set(adapt_local.tolist())])
    monitor_order = np.asarray([i for i, v in enumerate(selected) if v in set(monitor_local.tolist())])
    X_adapt = torch.from_numpy(X_buf_all[adapt_order])
    X_monitor = torch.from_numpy(X_buf_all[monitor_order])
    y_adapt = bundle.fail[adapt_rows]
    y_monitor = bundle.fail[monitor_rows].numpy()
    if len(np.unique(y_monitor)) < 2:
        return {
            "outage_hours": hours, "drift_strength_std": float(strength),
            "buffer_rows": int(len(selected)),
            "note": "monitor subset must contain both classes for AUPRC checkpoint selection",
            "adaptation_protocol": "labelled_target_validation_buffer_supervised",
        }

    # Validation-only metrics define the recovery threshold and select the checkpoint.
    original = copy.deepcopy(trained.model).eval()
    clean_monitor = auprc(
        y_monitor, predict(original, bundle.X[torch.from_numpy(monitor_rows)], use_w)["fail_prob"]
    )
    reconnect_monitor = auprc(
        y_monitor, predict(original, X_monitor, use_w)["fail_prob"]
    )
    clean_test = auprc(y_test, predict(original, X_test_clean, use_w)["fail_prob"])
    reconnect_test = auprc(y_test, predict(original, X_test_drift, use_w)["fail_prob"])

    model = copy.deepcopy(trained.model)
    fisher = ewc_fisher(model, bundle, rows_src, seed=seed)
    anchor = {k: p.detach().clone() for k, p in model.named_parameters() if k in fisher}
    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=dep.get("recovery_lr", 1e-4),
    )
    bs = cfg["training"]["batch_size"]
    curve, recovered_at = [], None
    best_score, best_epoch, best_state = -np.inf, None, None
    patience = int(dep.get("recovery_early_stop_patience", 3))
    stale = 0
    recovery_threshold = clean_monitor - tol
    if not np.isnan(reconnect_monitor) and reconnect_monitor >= recovery_threshold:
        recovered_at = 0

    for ep in range(1, dep["recovery_max_epochs"] + 1):
        model.train()
        order = rng.permutation(len(adapt_rows))
        for i in range(0, len(order), bs):
            b = order[i:i + bs]
            if len(b) < 2:
                continue
            r = torch.from_numpy(adapt_rows[b])
            out = model(X_adapt[b].to(DEVICE))
            loss = masked_mse(
                out["rul"] / model.rul_scale,
                bundle.rul[r].to(DEVICE) / model.rul_scale,
                bundle.has_rul[r].to(DEVICE),
            ) + masked_bce(
                out["fail_logit"], y_adapt[b].to(DEVICE),
                torch.ones(len(b), dtype=torch.bool, device=DEVICE),
            )
            penalty = sum(
                (fisher[k] * (p - anchor[k]) ** 2).sum()
                for k, p in model.named_parameters() if k in fisher
            )
            loss = loss + 0.5 * dep["ewc_lambda"] * penalty
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        monitor_score = auprc(
            y_monitor, predict(model, X_monitor, use_w)["fail_prob"]
        )
        curve.append({"epoch": ep, "monitor_auprc": monitor_score})
        if recovered_at is None and not np.isnan(monitor_score) and monitor_score >= recovery_threshold:
            recovered_at = ep
        if not np.isnan(monitor_score) and monitor_score > best_score:
            best_score, best_epoch = monitor_score, ep
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break

    if best_state is None:
        best_state = copy.deepcopy(original.state_dict())
        best_epoch = 0
        best_score = clean_monitor
    model.load_state_dict(best_state)
    model.eval()

    # Test labels are used only for these fixed, post-selection evaluations.
    adapted_test = auprc(y_test, predict(model, X_test_drift, use_w)["fail_prob"])
    return {
        "outage_hours": hours,
        "drift_strength_std": float(strength),
        "buffer_rows": int(len(selected)),
        "adaptation_rows": int(len(adapt_rows)),
        "monitor_rows": int(len(monitor_rows)),
        "auprc_before_outage": clean_test,
        "auprc_at_reconnection": reconnect_test,
        "auprc_after_selected_adaptation": adapted_test,
        "monitor_auprc_before_outage": clean_monitor,
        "monitor_auprc_at_reconnection": reconnect_monitor,
        "best_monitor_auprc": float(best_score),
        "best_epoch": int(best_epoch),
        "recovery_curve": curve,
        "recovery_curve_metric": "disjoint_target_validation_monitor_auprc",
        "epochs_to_recovery": recovered_at,
        "recovery_threshold": float(recovery_threshold),
        "recovery_tolerance": tol,
        "checkpoint_selection": "best_monitor_auprc; held-out test labels excluded",
        "adaptation_protocol": "labelled_target_validation_buffer_supervised",
        "early_stopping_patience": patience,
        "evaluated_with": "transformer only (XGBoost stage not updated online)",
        "test_evaluation": "clean baseline, reconnection, and selected checkpoint only",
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
