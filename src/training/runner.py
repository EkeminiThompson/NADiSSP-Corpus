"""Staged training (§3.10.3) for one (variant, seed).

  Stage 1  self-supervised pretraining on source-domain TRAIN windows    (use_pretrained)
  Stage 2  SimCLR on unlabelled target-domain TRAIN windows              (use_simclr)
  Stage 3  joint adversarial + supervised (+ contrastive + survival)     (always; GRL only if use_grl)
  Stage 4  Weibull-PH head fine-tuning, encoder frozen                    (use_weibull)
  Stage 5  XGBoost on frozen embeddings + interpretable features          (use_xgb)
  Stage 6  ONNX export (scripts/export_onnx.py / export_onnx())

Each stage checkpoints to <ckpt>/<variant>/seed<k>/ and is skipped when its file exists (resume).
Source rows carry the labels used by L_task; target rows are used unlabelled (L_domain, L_contrastive)
unless training.target_label_in_task_loss is set.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.schema import DATASETS, DATASET_ID
from ..protocol import PROTOCOL_VERSION
from ..evaluation.features import window_features
from ..models.nadip import NADIP, ganin_lambda, load_compatible, masked_bce, masked_mse, nt_xent_loss
from .data import Bundle
from .variants import Variant
from .views import ViewMaker, standard_augment

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(cfg: Dict, n_channels: int) -> NADIP:
    return NADIP(n_channels, cfg["model"], rul_scale=float(cfg["data"]["rul_cap"])).to(DEVICE)


# ------------------------------------------------------------------------------ resumable state
class CheckpointError(RuntimeError):
    """A checkpoint is corrupt or was produced by a different run; never silently reused."""


def _rng_state(rng: Optional[np.random.Generator] = None, vm: Optional[ViewMaker] = None) -> Dict:
    """Every random stream that influences training, so a resumed run equals an uninterrupted one."""
    state: Dict = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if rng is not None:
        state["numpy"] = rng.bit_generator.state
    if vm is not None:
        state["view"] = vm.aug.rng.bit_generator.state
    return state


def _restore_rng(state: Dict, rng: Optional[np.random.Generator] = None, vm: Optional[ViewMaker] = None) -> None:
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    if rng is not None and "numpy" in state:
        rng.bit_generator.state = state["numpy"]
    if vm is not None and "view" in state:
        vm.aug.rng.bit_generator.state = state["view"]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_torch_save(blob: Dict, path: Path) -> None:
    """Write checkpoint then checksum sidecar; a partial write never replaces a good file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(blob, tmp)
    digest = _sha256_file(tmp)
    tmp.replace(path)
    path.with_suffix(path.suffix + ".sha256").write_text(digest + "\n", encoding="utf-8")


def _load_checkpoint(path: Path, identity: Optional[Dict] = None) -> Dict:
    """Load after verifying checksum and run identity. Files written before sidecars existed still load."""
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if sidecar.exists() and sidecar.read_text(encoding="utf-8").strip() != _sha256_file(path):
        raise CheckpointError(f"checksum mismatch for {path}; delete it (and its .sha256) to retrain that stage")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    for key, expected in (identity or {}).items():
        found = blob.get("identity", {}).get(key, expected)
        if found != expected:
            raise CheckpointError(f"{path}: checkpoint {key}={found!r} does not match this run ({expected!r})")
    return blob


# ------------------------------------------------------------------------------ inference
@torch.no_grad()
def predict(model: NADIP, X: torch.Tensor, use_weibull: bool, batch: int = 256) -> Dict[str, np.ndarray]:
    model.eval()
    zs, rl, rw, fl = [], [], [], []
    # Inference follows the model's actual device. The global training DEVICE may
    # be CUDA even when a checkpoint is deliberately loaded on CPU.
    device = next(model.parameters()).device
    for i in range(0, len(X), batch):
        out = model(X[i:i + batch].to(device))
        zs.append(out["z"].cpu()); rl.append(out["rul"].cpu()); fl.append(torch.sigmoid(out["fail_logit"]).cpu())
        rw.append(model.weibull.rul_median(out["z"]).cpu())
    cap = model.rul_scale
    rul_lin = torch.cat(rl).clamp(0, cap).numpy()
    rul_wb = torch.cat(rw).clamp(0, cap).numpy()
    return {"z": torch.cat(zs).numpy(), "rul_linear": rul_lin, "rul_weibull": rul_wb,
            "rul": rul_wb if use_weibull else rul_lin, "fail_prob": torch.cat(fl).numpy()}


# -------------------------------------------------------------------------------- results
@dataclass
class Trained:
    variant: Variant
    seed: int
    model: Optional[NADIP] = None
    xgb: Optional[Dict] = None
    history: Dict[str, List] = field(default_factory=dict)
    info: Dict = field(default_factory=dict)
    kind: str = "nadip"
    baseline: Optional[object] = None                       # xgboost / lstm baselines

    def predict(self, X: torch.Tensor, dataset_ids: np.ndarray) -> Dict[str, np.ndarray]:
        return predict_trained(self, X, dataset_ids)


def predict_trained(t: Trained, X: torch.Tensor, dataset_ids: np.ndarray) -> Dict[str, np.ndarray]:
    if t.kind != "nadip":
        return t.baseline.predict(X, dataset_ids)
    out = predict(t.model, X, t.variant.use_weibull)
    out["transformer_rul"], out["transformer_fail_prob"] = out["rul"].copy(), out["fail_prob"].copy()
    if t.xgb is not None:
        feats, _ = window_features(X.detach().cpu().numpy(), dataset_ids)
        Z = np.concatenate([out["z"], feats, out["rul"][:, None]], axis=1)
        w = t.xgb["weight"]
        if t.xgb.get("reg") is not None:
            out["rul"] = (1 - w) * out["rul"] + w * np.clip(t.xgb["reg"].predict(Z), 0, t.model.rul_scale)
        if t.xgb.get("clf") is not None:
            out["fail_prob"] = (1 - w) * out["fail_prob"] + w * t.xgb["clf"].predict_proba(Z)[:, 1]
    return out


# ----------------------------------------------------------------------------- helpers
def _batches(idx: np.ndarray, bs: int, rng: np.random.Generator, drop_last: bool = True):
    idx = rng.permutation(idx)
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        if drop_last and len(b) < max(2, bs // 2):
            continue
        yield b


def _task_losses(model: NADIP, out: Dict, bundle: Bundle, rows: np.ndarray, use_weibull: bool, lam_surv: float):
    t = torch.from_numpy(rows)
    # Match labels/masks to the model outputs, not the process-wide training
    # DEVICE. This also keeps isolated CPU loss checks valid in CUDA notebooks.
    device = out["rul"].device
    scale = model.rul_scale
    m_rul = bundle.has_rul[t].to(device)
    rul = bundle.rul[t].to(device)
    fail = bundle.fail[t].to(device)
    ones = torch.ones(len(rows), dtype=torch.bool, device=device)
    l_rul = masked_mse(out["rul"] / scale, rul / scale, m_rul)
    l_cls = masked_bce(out["fail_logit"], fail, ones)
    l_surv = out["z"].sum() * 0.0
    if use_weibull and m_rul.any():
        ev = bundle.survival_event[t].to(device)[m_rul].float()
        l_surv = lam_surv * model.weibull.nll(rul[m_rul].clamp(min=1.0), ev, out["z"][m_rul])
    return l_rul, l_cls, l_surv


def _eval_source_val(model: NADIP, bundle: Bundle, rows: np.ndarray, use_weibull: bool) -> float:
    """Validation criterion: normalised RUL MSE + fault BCE on held-out *source* validation rows."""
    if len(rows) == 0:
        return float("nan")
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(rows), 256):
            b = rows[i:i + 256]
            out = model(bundle.X[torch.from_numpy(b)].to(DEVICE))
            l_rul, l_cls, _ = _task_losses(model, out, bundle, b, False, 0.0)
            tot += float((l_rul + l_cls).item()) * len(b); n += len(b)
    return tot / max(n, 1)


def _disc_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return float(((logits > 0).float() == labels).float().mean().item())


# ----------------------------------------------------------------------------- stage 1: industrial self-supervised pretraining
def stage1_industrial_pretrain(model: NADIP, bundle: Bundle, cfg: Dict,
                               rows_source: np.ndarray, seed: int,
                               progress_path: Optional[Path] = None, log=print) -> List[Dict]:
    """Source-train-only hybrid pretraining with epoch progress and resumable checkpoints."""
    c = cfg["training"].get("stage1_industrial_pretrain", {})
    if not c.get("enabled", False):
        return []
    if len(rows_source) < 4:
        raise ValueError("industrial pretraining requires at least four source-training windows")
    if not np.all(bundle.split[rows_source] == 0) or not np.all(bundle.domain[rows_source] == 0):
        raise ValueError("industrial pretraining accepts source-domain TRAIN rows only")
    rng = np.random.default_rng(seed)
    pretrain_params = (list(model.backbone.parameters()) + list(model.projector.parameters())
                       + list(model.reconstruction_head.parameters()))
    opt = torch.optim.Adam(pretrain_params, lr=float(c["lr"]))
    batch_size = int(cfg["training"]["batch_size"])
    rows_per_epoch = min(len(rows_source), int(c.get("rows_per_epoch", 4096)))
    dataset_ids = bundle.dataset[rows_source]
    group_keys = np.asarray([f"{int(d)}:{g}" for d, g in zip(dataset_ids, bundle.group[rows_source])])
    _, group_inverse, group_counts = np.unique(group_keys, return_inverse=True, return_counts=True)
    weights = 1.0 / group_counts[group_inverse].astype(np.float64)
    for name, weight in (c.get("sampling_weight") or {}).items():
        weights[dataset_ids == DATASET_ID[name]] *= float(weight)
    weights /= weights.sum()
    history: List[Dict] = []
    first_epoch = 0
    if progress_path is not None and progress_path.exists():
        saved = _load_checkpoint(progress_path, {"seed": int(seed)})
        model.load_state_dict(saved["model_state"])
        opt.load_state_dict(saved["optimizer_state"])
        history = list(saved.get("history", []))
        first_epoch = int(saved.get("next_epoch", 0))
        if "rng_state" in saved:
            rng.bit_generator.state = saved["rng_state"]
        _restore_rng(saved.get("rng", {}))
        log(f"[stage1] resuming at epoch {first_epoch + 1}/{int(c['epochs'])} from {progress_path.name}")
    log(f"[stage1] source-train windows={len(rows_source)}; sampled/epoch={rows_per_epoch}; "
        f"batch_size={batch_size}; epochs={int(c['epochs'])}; "
        f"batches/epoch={(rows_per_epoch + batch_size - 1)//batch_size}")
    for epoch in range(first_epoch, int(c["epochs"])):
        epoch_started = time.time()
        model.train()
        sampled = rng.choice(rows_source, size=rows_per_epoch,
                             replace=len(rows_source) < rows_per_epoch, p=weights)
        order = rng.permutation(len(sampled))
        losses = []
        for start_batch in range(0, len(order), batch_size):
            selected = order[start_batch:start_batch + batch_size]
            if len(selected) < 4:
                continue
            row_ids = sampled[selected]
            x = bundle.X[torch.from_numpy(row_ids)]
            batch_dataset_ids = bundle.dataset[row_ids]
            view_a = standard_augment(x, c, batch_dataset_ids).to(DEVICE)
            view_b = standard_augment(x, c, batch_dataset_ids).to(DEVICE)
            z_a = model(view_a)["proj"]
            z_b = model(view_b)["proj"]
            contrastive_loss = nt_xent_loss(z_a, z_b, float(c["temperature"]))
            mask_ratio = float(c.get("mask_ratio", 0.30))
            channel_ratio = float(c.get("mask_channel_ratio", 0.10))
            if not 0.0 < mask_ratio < 1.0 or not 0.0 <= channel_ratio < 1.0:
                raise ValueError("masked pretraining ratios must satisfy 0<mask_ratio<1 and 0<=mask_channel_ratio<1")
            time_mask = torch.rand(x.shape[0], x.shape[1], 1) < mask_ratio
            channel_mask = torch.rand(x.shape[0], 1, x.shape[2]) < channel_ratio
            mask = (time_mask | channel_mask).expand_as(x)
            if not mask.any(dim=(1, 2)).all():
                mask[:, 0, :] = True
            reconstruction_mask = mask & torch.isfinite(x)
            x_masked = x.masked_fill(mask, 0.0)
            reconstruction = model.reconstruct(x_masked.to(DEVICE))
            target = torch.nan_to_num(x.to(DEVICE), nan=0.0, posinf=0.0, neginf=0.0)
            valid_mask = reconstruction_mask.to(DEVICE)
            if valid_mask.any():
                reconstruction_loss = ((reconstruction - target).pow(2)[valid_mask]).mean()
            else:
                reconstruction_loss = reconstruction.sum() * 0.0
            loss = contrastive_loss + float(c.get("reconstruction_weight", 1.0)) * reconstruction_loss
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(pretrain_params, 5.0)
            opt.step()
            losses.append((float(loss.item()), float(contrastive_loss.item()),
                           float(reconstruction_loss.item())))
        if not losses:
            raise RuntimeError("industrial pretraining produced no valid contrastive batches; increase rows_per_epoch or reduce batch_size")
        record = {
            "epoch": epoch + 1,
            "total_loss": float(np.mean([v[0] for v in losses])),
            "nt_xent": float(np.mean([v[1] for v in losses])),
            "masked_reconstruction_mse": float(np.mean([v[2] for v in losses])),
            "n_source_train_windows": int(rows_per_epoch),
            "n_batches": len(losses),
            "epoch_seconds": float(time.time() - epoch_started),
        }
        history.append(record)
        if progress_path is not None:
            _atomic_torch_save({"model_state": model.state_dict(), "optimizer_state": opt.state_dict(),
                                "history": history, "next_epoch": epoch + 1, "seed": int(seed),
                                "identity": {"seed": int(seed)},
                                "rng_state": rng.bit_generator.state, "rng": _rng_state()}, progress_path)
        log(f"[stage1] epoch {epoch + 1}/{int(c['epochs'])} "
            f"loss={record['total_loss']:.5f} nt_xent={record['nt_xent']:.5f} "
            f"masked_mse={record['masked_reconstruction_mse']:.5f} "
            f"batches={record['n_batches']} time={record['epoch_seconds']:.1f}s")
    return history


# ---------------------------------------------------------------------------- stage 2
def stage2_simclr(model: NADIP, bundle: Bundle, vm: ViewMaker, cfg: Dict, rows_t: np.ndarray, seed: int, log=print,
                  progress_path: Optional[Path] = None) -> List[Dict]:
    c = cfg["training"]["stage2_simclr"]
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(list(model.backbone.parameters()) + list(model.projector.parameters()), lr=c["lr"])
    bs = cfg["training"]["batch_size"]
    weights = np.ones(len(rows_t))
    for name, w in (c.get("sampling_weight") or {}).items():
        weights[bundle.dataset[rows_t] == DATASET_ID[name]] = float(w)
    weights /= weights.sum()
    per_epoch = min(len(rows_t), int(c.get("rows_per_epoch", 4096)))
    hist, first_epoch = [], 0
    if progress_path is not None and progress_path.exists():
        saved = _load_checkpoint(progress_path, {"seed": int(seed)})
        model.load_state_dict(saved["model_state"])
        opt.load_state_dict(saved["optimizer_state"])
        hist, first_epoch = list(saved["history"]), int(saved["next_epoch"])
        _restore_rng(saved["rng"], rng, vm)
        log(f"[stage2] resuming at epoch {first_epoch + 1}/{int(c['epochs'])}")
    for ep in range(first_epoch, c["epochs"]):
        epoch_started = time.time()
        model.train()
        rows = rng.choice(rows_t, size=per_epoch, replace=len(rows_t) < per_epoch, p=weights)
        vb = vm.view_b(rows)                                                  # fresh physics views, refreshed every epoch
        order = rng.permutation(len(rows))
        losses = []
        for i in range(0, len(order), bs):
            sel = order[i:i + bs]
            if len(sel) < 4:
                continue
            xa = standard_augment(bundle.X[torch.from_numpy(rows[sel])], c, bundle.dataset[rows[sel]])
            xb = standard_augment(vb[sel], c, bundle.dataset[rows[sel]])
            za = model(xa.to(DEVICE))["proj"]; zb = model(xb.to(DEVICE))["proj"]
            loss = nt_xent_loss(za, zb, c["temperature"])
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        record = {"epoch": ep + 1, "nt_xent": float(np.mean(losses)) if losses else float("nan"),
                  "n_target_train_windows": int(per_epoch), "n_batches": len(losses),
                  "epoch_seconds": float(time.time() - epoch_started)}
        hist.append(record)
        if progress_path is not None:
            _atomic_torch_save({"model_state": model.state_dict(), "optimizer_state": opt.state_dict(),
                                "history": hist, "next_epoch": ep + 1, "identity": {"seed": int(seed)},
                                "rng": _rng_state(rng, vm)}, progress_path)
        log(f"[stage2] epoch {ep + 1}/{int(c['epochs'])} nt_xent={record['nt_xent']:.5f} "
            f"batches={record['n_batches']} time={record['epoch_seconds']:.1f}s")
    return hist


# ---------------------------------------------------------------------------- stage 3
def stage3_joint(model: NADIP, bundle: Bundle, vm: Optional[ViewMaker], cfg: Dict, variant: Variant,
                 rows_s: np.ndarray, rows_t: np.ndarray, rows_val: np.ndarray, seed: int, log=print,
                 progress_path: Optional[Path] = None) -> List[Dict]:
    c, tr = cfg["training"]["stage3_joint"], cfg["training"]
    rng = np.random.default_rng(seed + 1)
    main_p, disc_p = model.param_groups()
    opt = torch.optim.Adam([p for p in main_p if p.requires_grad], lr=c["lr_start"])
    opt_d = torch.optim.Adam(disc_p, lr=c["lr_start"])
    bs = tr["batch_size"]
    steps_per_epoch = max(1, len(rows_s) // bs)
    total = c["epochs"] * steps_per_epoch
    step, best, best_state, bad, hist = 0, float("inf"), None, 0, []
    use_target = variant.uses_target and len(rows_t) > 0
    pre = variant.use_pretrained and (
        bool(cfg["model"].get("pretrained_init"))
        or bool(cfg["training"].get("stage1_industrial_pretrain", {}).get("enabled", False))
    )
    first_epoch, stopped = 0, False
    if progress_path is not None and progress_path.exists():
        saved = _load_checkpoint(progress_path, {"seed": int(seed)})
        model.load_state_dict(saved["model_state"])
        # requires_grad is re-applied each epoch below; optimiser states do not depend on it
        opt.load_state_dict(saved["optimizer_state"])
        opt_d.load_state_dict(saved["disc_optimizer_state"])
        hist, first_epoch, step = list(saved["history"]), int(saved["next_epoch"]), int(saved["step"])
        best, best_state, bad = saved["best"], saved["best_state"], int(saved["bad"])
        stopped = bool(saved["stopped"])
        _restore_rng(saved["rng"], rng, vm)
        log(f"[stage3] resuming at epoch {first_epoch + 1}/{int(c['epochs'])}")
    for ep in range(first_epoch, c["epochs"]):
        if stopped:
            break
        epoch_started = time.time()
        lr = c["lr_end"] + 0.5 * (c["lr_start"] - c["lr_end"]) * (1 + math.cos(math.pi * ep / max(c["epochs"] - 1, 1)))
        for o in (opt, opt_d):
            for g in o.param_groups:
                g["lr"] = lr
        if pre:                                                               # §3.10.2: lower layers frozen early
            model.backbone.set_frozen_lower(cfg["model"]["freeze_lower_fraction"], ep < cfg["model"]["freeze_epochs"])
        model.train()
        vb_cache = None
        if variant.use_simclr and use_target:
            sub = rng.choice(rows_t, size=min(len(rows_t), steps_per_epoch * bs), replace=False)
            vb_cache = (sub, vm.view_b(sub))
        agg = {"task_rul": 0.0, "task_cls": 0.0, "domain": 0.0, "dataset_domain": 0.0, "contrastive": 0.0, "survival": 0.0, "disc_acc": 0.0}
        nb = 0
        for b_s in _batches(rows_s, bs, rng):
            lam = ganin_lambda(step / max(total, 1), c["lambda_d_max"]) if variant.use_grl else 0.0
            model.set_grl_lambda(lam)
            xs = bundle.X[torch.from_numpy(b_s)]
            if use_target:
                b_t = rng.choice(rows_t, size=len(b_s), replace=len(rows_t) < len(b_s))
                x = torch.cat([xs, bundle.X[torch.from_numpy(b_t)]]).to(DEVICE)
            else:
                x = xs.to(DEVICE)
            out = model(x)
            n_s = len(b_s)
            out_s = {k: v[:n_s] for k, v in out.items()}
            l_rul, l_cls, l_surv = _task_losses(model, out_s, bundle, b_s, variant.use_weibull, c["lambda_survival"])
            loss = c["rul_weight"] * l_rul + c["cls_weight"] * l_cls + l_surv
            l_dom = l_con = torch.zeros((), device=DEVICE)
            acc = 0.5
            if use_target and variant.use_grl:
                dl = torch.cat([torch.zeros(n_s), torch.ones(len(x) - n_s)]).to(DEVICE)
                l_dom = F.binary_cross_entropy_with_logits(out["domain_logit"], dl)
                dataset_ids = np.concatenate([bundle.dataset[b_s], bundle.dataset[b_t]])
                dataset_targets = torch.as_tensor(dataset_ids, dtype=torch.long, device=DEVICE)
                l_dataset = F.cross_entropy(out["dataset_domain_logit"], dataset_targets)
                loss = loss + l_dom + float(c.get("lambda_heterogeneous", 0.1)) * l_dataset
                acc = _disc_accuracy(out["domain_logit"].detach(), dl)
            else:
                l_dataset = torch.zeros((), device=DEVICE)
            if use_target and variant.use_simclr and vb_cache is not None:
                sel = rng.choice(len(vb_cache[0]), size=min(len(b_s), len(vb_cache[0])), replace=False)
                sc = cfg["training"]["stage2_simclr"]
                rows_con = vb_cache[0][sel]
                xa = standard_augment(bundle.X[torch.from_numpy(rows_con)], sc, bundle.dataset[rows_con]).to(DEVICE)
                xb = standard_augment(vb_cache[1][sel], sc, bundle.dataset[rows_con]).to(DEVICE)
                l_con = nt_xent_loss(model(xa)["proj"], model(xb)["proj"], sc["temperature"])
                loss = loss + c["lambda_c"] * l_con
            opt.zero_grad(); opt_d.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); opt_d.step()
            step += 1; nb += 1
            for k, v in (("task_rul", l_rul), ("task_cls", l_cls), ("domain", l_dom),
                         ("dataset_domain", l_dataset), ("contrastive", l_con),
                         ("survival", l_surv)):
                agg[k] += float(v.item())
            agg["disc_acc"] += acc
        rec = {"epoch": ep + 1, "lr": lr, "grl_lambda": lam if nb else 0.0, **{k: v / max(nb, 1) for k, v in agg.items()}}
        rec["val_source"] = _eval_source_val(model, bundle, rows_val, variant.use_weibull)
        rec["epoch_seconds"] = float(time.time() - epoch_started)
        hist.append(rec)
        log(f"[stage3] epoch {ep + 1}/{int(c['epochs'])} task_cls={rec['task_cls']:.5f} "
            f"task_rul={rec['task_rul']:.5f} domain={rec['domain']:.5f} "
            f"heterogeneous={rec['dataset_domain']:.5f} val_source={rec['val_source']:.5f} "
            f"batches={nb} time={rec['epoch_seconds']:.1f}s")
        v = rec["val_source"]
        if not math.isnan(v):
            if v < best - 1e-6:
                best, bad, best_state = v, 0, copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= c["early_stop_patience"]:
                    rec["stopped_early"] = True
                    stopped = True
        if progress_path is not None:
            _atomic_torch_save({"model_state": model.state_dict(), "optimizer_state": opt.state_dict(),
                                "disc_optimizer_state": opt_d.state_dict(), "history": hist, "next_epoch": ep + 1,
                                "step": step, "best": best, "best_state": best_state, "bad": bad,
                                "stopped": stopped, "identity": {"seed": int(seed)},
                                "rng": _rng_state(rng, vm)}, progress_path)
    if best_state is not None:
        model.load_state_dict(best_state)
    return hist


# ---------------------------------------------------------------------------- stage 4
def stage4_weibull(model: NADIP, bundle: Bundle, cfg: Dict, rows_s: np.ndarray, rows_val: np.ndarray, seed: int) -> List[Dict]:
    c = cfg["training"]["stage4_weibull"]
    sel = lambda rows: rows[bundle.has_rul[torch.from_numpy(rows)].numpy()]
    tr, va = sel(rows_s), sel(rows_val)
    if len(tr) == 0:
        return [{"skipped": "no labelled RUL rows in training data"}]
    model.eval()
    with torch.no_grad():
        z_tr = predict(model, bundle.X[torch.from_numpy(tr)], True)["z"]
        z_va = predict(model, bundle.X[torch.from_numpy(va)], True)["z"] if len(va) else None
    z_tr = torch.from_numpy(z_tr).to(DEVICE)
    t_tr = bundle.rul[torch.from_numpy(tr)].to(DEVICE)
    e_tr = bundle.survival_event[torch.from_numpy(tr)].to(DEVICE).float()
    params = list(model.weibull.parameters())
    opt = torch.optim.Adam(params, lr=c["lr"])
    loss_fn = model.weibull.nll if c["loss"] == "weibull" else (lambda t, e, z: model.weibull.cox_partial_nll(t, e, z))
    hist, rng, bs = [], np.random.default_rng(seed + 2), cfg["training"]["batch_size"]
    for ep in range(c["epochs"]):
        losses = []
        if c["loss"] == "cox":
            # Cox partial likelihood uses each observation's complete risk set;
            # it is not a valid objective when computed on arbitrary mini-batches.
            l = loss_fn(t_tr.clamp(min=1.0), e_tr, z_tr)
            opt.zero_grad(); l.backward(); opt.step()
            losses.append(float(l.item()))
        else:
            # The independent Weibull likelihood is additive and can be minibatched.
            for b in _batches(np.arange(len(tr)), bs, rng, drop_last=False):
                l = loss_fn(t_tr[b].clamp(min=1.0), e_tr[b], z_tr[b])
                opt.zero_grad(); l.backward(); opt.step(); losses.append(float(l.item()))
        mean_loss = float(np.mean(losses)) if losses else float("nan")
        rec = {"epoch": ep + 1, "loss_name": c["loss"], "train_loss": mean_loss}
        if c["loss"] == "weibull":
            rec.update({"nll": mean_loss, "beta": float(model.weibull.beta.item()),
                        "eta": float(model.weibull.eta.item())})
        else:
            rec["partial_nll"] = mean_loss
        if z_va is not None:
            with torch.no_grad():
                tv = bundle.rul[torch.from_numpy(va)].to(DEVICE).clamp(min=1.0)
                ev = bundle.survival_event[torch.from_numpy(va)].to(DEVICE).float()
                val_loss = float(loss_fn(tv, ev, torch.from_numpy(z_va).to(DEVICE)).item())
                rec["val_loss"] = val_loss
                if c["loss"] == "weibull":
                    rec["val_nll"] = val_loss
        hist.append(rec)
    return hist


# ---------------------------------------------------------------------------- stage 5
def stage5_xgboost(model: NADIP, bundle: Bundle, cfg: Dict, rows_s: np.ndarray, rows_val: np.ndarray,
                   variant: Variant, seed: int) -> Optional[Dict]:
    import xgboost as xgb
    c = cfg["training"]["stage5_xgboost"]

    def feats(rows):
        X = bundle.X[torch.from_numpy(rows)]
        p = predict(model, X, variant.use_weibull)
        f, _ = window_features(X.numpy(), bundle.dataset[rows])
        return np.concatenate([p["z"], f, p["rul"][:, None]], axis=1)

    Ztr, Zva = feats(rows_s), feats(rows_val) if len(rows_val) else None
    kw = dict(n_estimators=c["n_estimators"], max_depth=c["max_depth"], random_state=seed, n_jobs=2,
              tree_method="hist", learning_rate=0.1)
    es = c["early_stopping_rounds"]
    out: Dict = {"weight": float(c.get("ensemble_weight", 0.5)), "reg": None, "clf": None}
    m = bundle.has_rul[torch.from_numpy(rows_s)].numpy()
    if m.sum() > 10:
        y = bundle.rul[torch.from_numpy(rows_s)].numpy()
        reg = xgb.XGBRegressor(early_stopping_rounds=es if Zva is not None else None, **kw)
        ev = None
        if Zva is not None:
            mv = bundle.has_rul[torch.from_numpy(rows_val)].numpy()
            if mv.sum() > 5:
                ev = [(Zva[mv], bundle.rul[torch.from_numpy(rows_val)].numpy()[mv])]
        if ev is None:
            reg = xgb.XGBRegressor(**kw)
        reg.fit(Ztr[m], y[m], eval_set=ev, verbose=False)
        out["reg"] = reg
    yf = bundle.fail[torch.from_numpy(rows_s)].numpy()
    if 0 < yf.sum() < len(yf):
        yv = bundle.fail[torch.from_numpy(rows_val)].numpy() if Zva is not None else None
        ev = [(Zva, yv)] if (yv is not None and 0 < yv.sum() < len(yv)) else None
        clf = xgb.XGBClassifier(early_stopping_rounds=es if ev else None, **kw)
        clf.fit(Ztr, yf, eval_set=ev, verbose=False)
        out["clf"] = clf
    return out


# ----------------------------------------------------------------------------- driver
def _stage_path(root: Path, name: str) -> Path:
    return root / f"{name}.pt"


def _current_git_revision() -> Optional[str]:
    """Return the source checkout revision when Git metadata is available."""
    configured = (os.environ.get("NADIP_GIT_COMMIT")
                  or os.environ.get("GITHUB_SHA")
                  or os.environ.get("GIT_COMMIT"))
    if configured:
        return configured
    try:
        repo_root = Path(__file__).resolve().parents[2]
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root,
            check=True, capture_output=True, text=True,
        )
        revision = result.stdout.strip()
        return revision or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _write_run_metadata(root: Path, cfg: Dict, meta: Dict, seed: int,
                        variant: Variant, config_payload: str, config_id: str) -> None:
    """Write atomic provenance metadata shared by every checkpoint in this run directory."""
    metadata = {
        "schema_version": 1,
        "protocol_version": PROTOCOL_VERSION,
        "variant": variant.name,
        "seed": int(seed),
        "config_id": config_id,
        "corpus_fingerprint": meta.get("fingerprint"),
        "config_fingerprint_sha256": hashlib.sha256(config_payload.encode("utf-8")).hexdigest(),
        "config": cfg,
        "corpus_meta": meta,
        "git_commit": _current_git_revision(),
        "python_version": platform.python_version(),
        "pytorch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
    }
    path = root / "run_metadata.json"
    # Provenance is immutable once written. Never relabel resumed checkpoints as
    # having been produced by the current source revision.
    if path.exists():
        return
    existing_artifacts = sorted(
        p.name for p in root.iterdir()
        if p.is_file() and p.suffix in {".pt", ".joblib"}
    )
    metadata["provenance_status"] = (
        "added_after_existing_artifacts_detected"
        if existing_artifacts else "written_before_new_training"
    )
    metadata["existing_artifacts_at_metadata_creation"] = existing_artifacts
    if existing_artifacts:
        metadata["git_commit"] = None
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, indent=2, sort_keys=True, default=str) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def train_variant(cfg: Dict, bundle: Bundle, meta: Dict, variant: Variant, seed: int, ckpt_root: Optional[Path] = None,
                  force: bool = False, log=print) -> Trained:
    """Train one variant for one seed. Baselines are dispatched to src/training/baselines.py."""
    if variant.kind != "nadip":
        from .baselines import train_baseline
        return train_baseline(cfg, bundle, variant, seed, log=log)

    cpu_threads = int(cfg["training"].get("cpu_threads", 0))
    if cpu_threads > 0:
        torch.set_num_threads(cpu_threads)
        try:
            torch.set_num_interop_threads(max(1, min(cpu_threads, 2)))
        except RuntimeError:
            # PyTorch permits setting inter-op threads only before parallel work starts.
            pass
    seed_everything(seed)
    cfg_payload = json.dumps({"protocol_version": PROTOCOL_VERSION, "config": cfg, "corpus_meta": meta},
                             sort_keys=True, separators=(",", ":"), default=str)
    cfg_id = hashlib.sha256(cfg_payload.encode("utf-8")).hexdigest()[:16]
    root = (ckpt_root / variant.name / f"seed{seed}" / cfg_id) if ckpt_root else None
    if root:
        root.mkdir(parents=True, exist_ok=True)
        _write_run_metadata(root, cfg, meta, seed, variant, cfg_payload, cfg_id)
    model = build_model(cfg, bundle.C)
    t = Trained(variant, seed, model=model)
    ds = list(variant.datasets) if variant.datasets else None
    rows_pretrain = bundle.idx("train", 0, ds)
    rows_s = bundle.idx("train", 0, ds)
    rows_val = bundle.idx("val", 0, ds)
    rows_t = bundle.idx("train", 1, ds) if variant.uses_target else np.empty(0, dtype=int)
    n_source_only = int(len(rows_s))
    if cfg["data"].get("target_label_in_task_loss") and len(rows_t):
        # optional: the 30% of target windows whose labels were retained join the supervised loss (default: off, §3.10.1)
        rows_s = np.concatenate([rows_s, rows_t[bundle.label_avail[rows_t]]])
    t.info = {"n_source_train": n_source_only, "n_supervised_train": int(len(rows_s)), "n_target_train": int(len(rows_t)),
              "n_source_val": int(len(rows_val)), "n_pretrain_source_train": int(len(rows_pretrain)),
              "pretrained": False}
    if len(rows_s) == 0:
        raise RuntimeError(f"{variant.name}: no labelled source training rows")

    # Stage 1
    pre = cfg["model"].get("pretrained_init")
    if variant.use_pretrained and pre:
        state = torch.load(pre, map_location="cpu")
        state = state.get("model_state", state) if isinstance(state, dict) else state
        # Accept both full NADIP checkpoints and backbone-only checkpoints.
        if isinstance(state, dict):
            backbone_state = {
                k[len("backbone."):]: v
                for k, v in state.items()
                if k.startswith("backbone.")
            }
            if backbone_state:
                state = backbone_state
        rep = load_compatible(model.backbone, state)
        t.info["pretrained"] = rep["loaded"] > 0
        t.info["pretrained_report"] = rep
        log(f"[{variant.name}] stage 1: loaded {rep['loaded']} tensors from {pre} ({rep['shape_mismatch']} shape mismatches)")
    elif variant.use_pretrained:
        log(f"[{variant.name}] stage 1: no external checkpoint; "
            f"initialising randomly before configured self-supervised pretraining")
    vm = ViewMaker(bundle, meta, cfg["augmentation"], seed) if variant.use_simclr and len(rows_t) else None

    identity = {"variant": variant.name, "seed": int(seed), "config_id": cfg_id}

    def run(name, fn):
        p = _stage_path(root, name) if root else None
        if p is not None and p.exists() and not force:
            blob = _load_checkpoint(p, identity)
            model.load_state_dict(blob["model_state"]); t.history[name] = blob.get("history", [])
            _restore_rng(blob.get("rng", {}), vm=vm)
            log(f"[{variant.name}|seed {seed}] {name}: resumed from {p.name}")
            return
        t0 = time.time()
        t.history[name] = fn()
        log(f"[{variant.name}|seed {seed}] {name}: done in {time.time() - t0:.1f}s")
        if p is not None:
            _atomic_torch_save({"model_state": model.state_dict(), "history": t.history[name],
                                "identity": identity, "rng": _rng_state(vm=vm)}, p)

    def progress(name):
        if not root:
            return None
        p = root / f"{name}.progress.pt"
        if force and p.exists():
            p.unlink()
        return p

    pre_cfg = cfg["training"].get("stage1_industrial_pretrain", {})
    if variant.use_pretrained and pre_cfg.get("enabled", False):
        progress_path = progress("stage1_industrial_pretrain")
        run("stage1_industrial_pretrain",
            lambda: stage1_industrial_pretrain(
                model, bundle, cfg, rows_pretrain, seed, progress_path=progress_path, log=log
            ))
        t.info["pretrained"] = True
        t.info["pretraining"] = {
            "method": "source_domain_hybrid_masked_reconstruction_plus_nt_xent",
            "data_scope": "source_train_only",
            "n_windows": int(len(rows_pretrain)),
            "epochs": int(pre_cfg["epochs"]),
        }

    if variant.use_simclr and len(rows_t):
        run("stage2_simclr", lambda: stage2_simclr(model, bundle, vm, cfg, rows_t, seed, log=log,
                                                   progress_path=progress("stage2_simclr")))
    run("stage3_joint", lambda: stage3_joint(model, bundle, vm, cfg, variant, rows_s, rows_t, rows_val, seed, log=log,
                                             progress_path=progress("stage3_joint")))
    if variant.use_weibull:
        run("stage4_weibull", lambda: stage4_weibull(model, bundle, cfg, rows_s, rows_val, seed))
    if variant.use_xgb:
        import joblib
        xp = (root / "stage5_xgb.joblib") if root else None
        if xp is not None and xp.exists() and not force:
            t.xgb = joblib.load(xp)
            log(f"[{variant.name}|seed {seed}] stage5_xgboost: resumed")
        else:
            t.xgb = stage5_xgboost(model, bundle, cfg, rows_s, rows_val, variant, seed)
            if xp is not None and t.xgb is not None:
                joblib.dump(t.xgb, xp)
    return t
