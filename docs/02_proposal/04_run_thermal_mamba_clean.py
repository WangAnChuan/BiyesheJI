#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Clean, leak-free Thermal-Mamba experiment suite.

Fixes vs original Thermal-Mamba suites:
- Train-only feature standardization (per task/fold).
- Validation-only checkpoint selection and validation-only threshold calibration.
- No test-set threshold tuning; no TTA (single-view).
- Uses cleaned causal cache (Frame 44 negative size=0; IR not used by this model).
- Primary protocols: S3 (LOGO10 block CV), S4 (forward chaining), S3b/S4b (drop
  train positives sharing exact test diameter), plus S2/S1 random-frame reference.
- Canonical architecture: Thermal-Mamba V3 Optimized (2ch phase-aware, SE, 2x BiMamba,
  dual-pathway physical gate + projection, LayerNorm fusion, two-stage sizing head).
- Head variants: relu (original) vs bounded (sigmoid in [0.02, 1.20] mm).
"""
import os
import sys
import json
import time
import hashlib
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_score, recall_score,
    f1_score, confusion_matrix, precision_recall_curve, mean_absolute_error, r2_score
)

try:
    from mamba_ssm import Mamba
    MAMBA_AVAILABLE = True
except ImportError:
    MAMBA_AVAILABLE = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = Path(__file__).resolve().parent
CACHE_PT = "/root/autodl-tmp/hurdle_revision2_20261220/pilot_multimodal_cache_v2_causal.pt"
PART_NPZ = "/root/autodl-tmp/fresh_reproduction_20261128/forensic_benchmark_results/fixed_5seed_partitions.npz"


class SqueezeExcitation(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(x)


class BiMambaBlock(nn.Module):
    def __init__(self, dim, bidirectional=True):
        super().__init__()
        self.dim = dim
        self.bidirectional = bidirectional
        if MAMBA_AVAILABLE:
            self.mamba_fwd = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)
            if bidirectional:
                self.mamba_bwd = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)
        else:
            self.mamba_fwd = nn.GRU(dim, dim, batch_first=True)
            if bidirectional:
                self.mamba_bwd = nn.GRU(dim, dim, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        if bidirectional:
            self.proj = nn.Linear(dim * 2, dim)

    def forward(self, x):
        norm_x = self.norm(x)
        if MAMBA_AVAILABLE:
            out_f = self.mamba_fwd(norm_x)
            if self.bidirectional:
                out_b = self.mamba_bwd(torch.flip(norm_x, dims=[1]))
                out_b = torch.flip(out_b, dims=[1])
                fused = self.proj(torch.cat([out_f, out_b], dim=-1))
            else:
                fused = out_f
        else:
            out_f, _ = self.mamba_fwd(norm_x)
            if self.bidirectional:
                out_b, _ = self.mamba_bwd(torch.flip(norm_x, dims=[1]))
                out_b = torch.flip(out_b, dims=[1])
                fused = self.proj(torch.cat([out_f, out_b], dim=-1))
            else:
                fused = out_f
        return x + fused


class ThermalMambaClean(nn.Module):
    """Canonical Thermal-Mamba V3 Optimized with configurable head/ablations."""
    def __init__(self, in_channels=2, phys_dim=7, embed_dim=96,
                 use_se=True, use_gating=True, use_projection=True,
                 bidirectional=True, head_kind="relu"):
        super().__init__()
        self.phys_dim = phys_dim
        self.head_kind = head_kind
        self.use_gating = use_gating
        self.use_projection = use_projection
        self.bidirectional = bidirectional

        self.stem_local = nn.Conv2d(in_channels, embed_dim // 2, kernel_size=4, stride=4)
        self.stem_dilated = nn.Conv2d(in_channels, embed_dim // 2, kernel_size=3, stride=4, padding=1)
        self.stem_norm = nn.BatchNorm2d(embed_dim)
        self.use_se = use_se
        if use_se:
            self.stem_se = SqueezeExcitation(embed_dim, reduction=8)
            self.conv_stage = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(embed_dim), nn.GELU(), SqueezeExcitation(embed_dim, reduction=8)
            )
        else:
            self.conv_stage = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(embed_dim), nn.GELU()
            )

        self.mamba1 = BiMambaBlock(embed_dim, bidirectional=bidirectional)
        self.mamba2 = BiMambaBlock(embed_dim, bidirectional=bidirectional)

        if use_gating:
            self.phys_gate = nn.Sequential(
                nn.Linear(phys_dim, embed_dim // 2), nn.GELU(),
                nn.Linear(embed_dim // 2, embed_dim), nn.Sigmoid()
            )
        if use_projection:
            self.phys_proj = nn.Sequential(
                nn.Linear(phys_dim, embed_dim // 2), nn.GELU(),
                nn.Linear(embed_dim // 2, embed_dim), nn.GELU()
            )
        self.fusion_norm = nn.LayerNorm(embed_dim)
        self.cls_head = nn.Sequential(nn.Linear(embed_dim, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))
        if head_kind == "relu":
            self.reg_head = nn.Sequential(
                nn.Linear(embed_dim, 96), nn.GELU(), nn.Linear(96, 32), nn.GELU(),
                nn.Linear(32, 1), nn.ReLU()
            )
        else:  # bounded
            self.reg_head = nn.Sequential(
                nn.Linear(embed_dim, 96), nn.GELU(), nn.Linear(96, 32), nn.GELU(),
                nn.Linear(32, 1)
            )

    def forward(self, x, phys):
        x = F.interpolate(x, size=(200, 200), mode="bilinear", align_corners=False)
        x1 = self.stem_local(x)
        x2 = self.stem_dilated(x)
        x = self.stem_norm(torch.cat([x1, x2], dim=1))
        if self.use_se:
            x = self.stem_se(x)
        x = self.conv_stage(x)
        seq = x.flatten(2).transpose(1, 2)
        seq = self.mamba2(self.mamba1(seq))
        feat = seq.mean(dim=1)
        fused = feat
        if self.use_gating:
            fused = fused * self.phys_gate(phys)
        if self.use_projection:
            fused = fused + self.phys_proj(phys)
        fused = self.fusion_norm(fused + feat)
        logits = self.cls_head(fused).squeeze(-1)
        pred = self.reg_head(fused).squeeze(-1)
        if self.head_kind == "bounded":
            pred = 0.02 + 1.18 * torch.sigmoid(pred)
        return logits, pred


class ScaleAdaptiveMultiTaskLoss(nn.Module):
    def __init__(self, alpha=0.85, gamma=1.75, reg_weight=2.5):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reg_weight = reg_weight
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits, pred_sizes, labels, true_sizes):
        bce_loss = self.bce(logits, labels)
        probs = torch.sigmoid(logits)
        pt = torch.where(labels == 1, probs, 1.0 - probs)
        alpha_t = torch.where(labels == 1, self.alpha, 1.0 - self.alpha)
        focal_loss = (alpha_t * (1.0 - pt) ** self.gamma * bce_loss).mean()
        pos_mask = (labels == 1)
        if pos_mask.sum() > 0:
            diff = pred_sizes[pos_mask] - true_sizes[pos_mask]
            log_cosh = torch.mean(torch.log(torch.cosh(diff * 5.0) + 1e-6) / 5.0)
            rel_diff = torch.mean(torch.abs(diff) / (true_sizes[pos_mask] + 0.05))
            reg_loss = log_cosh + 0.4 * rel_diff
        else:
            reg_loss = torch.tensor(0.0, device=logits.device)
        return focal_loss + self.reg_weight * reg_loss


class SimpleDataset(Dataset):
    def __init__(self, imgs, phys, labels, sizes):
        self.imgs = imgs
        self.phys = phys
        self.labels = labels
        self.sizes = sizes

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {"img": self.imgs[idx], "phys": self.phys[idx],
                "label": self.labels[idx], "size": self.sizes[idx]}


def fit_apply_scaler(raw_mat, train_idx):
    tr = raw_mat[train_idx]
    mu = np.mean(tr, axis=0, keepdims=True)
    sd = np.std(tr, axis=0, keepdims=True) + 1e-6
    return ((raw_mat - mu) / sd).astype(np.float32)


def select_val_threshold(val_labels, val_probs):
    if np.sum(val_labels == 1) == 0:
        return 0.5
    prec, rec, th = precision_recall_curve(val_labels, val_probs)
    if len(th) == 0:
        return 0.5
    f1s = 2.0 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-8)
    best_i = int(np.nanargmax(f1s))
    return float(np.clip(th[best_i], 0.05, 0.95))


def compute_metrics(labels, true_sizes, probs, pred_sizes, threshold):
    ap = float(average_precision_score(labels, probs) * 100.0) if np.sum(labels == 1) > 0 else np.nan
    roc = float(roc_auc_score(labels, probs) * 100.0) if len(np.unique(labels)) > 1 else np.nan
    pred_bin = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels.astype(int), pred_bin, labels=[0, 1]).ravel()
    prec = float(precision_score(labels, pred_bin, zero_division=0) * 100.0)
    rec = float(recall_score(labels, pred_bin, zero_division=0) * 100.0)
    f1 = float(f1_score(labels, pred_bin, zero_division=0))
    far = float(fp / (tn + fp) * 100.0) if (tn + fp) > 0 else 0.0
    pos = (labels == 1)
    if np.sum(pos) > 0:
        pos_mae = float(mean_absolute_error(true_sizes[pos], pred_sizes[pos]))
        pos_r2 = float(r2_score(true_sizes[pos], pred_sizes[pos])) if np.sum(pos) >= 2 and np.std(true_sizes[pos]) > 1e-6 else np.nan
    else:
        pos_mae, pos_r2 = np.nan, np.nan
    true_all = labels * true_sizes
    soft_sev = float(mean_absolute_error(true_all, probs * np.maximum(pred_sizes, 0.0)))
    gated_sev = float(mean_absolute_error(true_all, pred_bin * np.maximum(pred_sizes, 0.0)))
    true_crit = ((labels == 1) & (true_sizes >= 0.50)).astype(int)
    pred_crit = ((pred_bin == 1) & (pred_sizes >= 0.50)).astype(int)
    crit_f1 = float(f1_score(true_crit, pred_crit, zero_division=0)) if np.sum(true_crit) > 0 else np.nan
    return {"pr_auc": ap, "roc_auc": roc, "f1": f1, "precision": prec, "recall": rec,
            "far": far, "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "pos_mae": pos_mae, "pos_r2": pos_r2, "soft_sev_mae": soft_sev,
            "gated_sev_mae": gated_sev, "crit_f1": crit_f1, "val_th": threshold}


@torch.no_grad()
def predict(model, imgs, phys, idx, batch_size=128):
    model.eval()
    n = len(idx)
    probs = np.zeros(n, dtype=np.float32)
    sizes = np.zeros(n, dtype=np.float32)
    idx_t = torch.from_numpy(np.asarray(idx, dtype=np.int64)).long().to(device)
    for s in range(0, n, batch_size):
        b = idx_t[s:s + batch_size]
        lg, ps = model(imgs[b], phys[b])
        probs[s:s + batch_size] = torch.sigmoid(lg).cpu().numpy()
        sizes[s:s + batch_size] = ps.cpu().numpy()
    return probs, sizes


def run_task(model_kwargs, imgs, phys_raw, labels, sizes, tr, va, te, epochs, seed, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    phys_scaled = fit_apply_scaler(phys_raw, tr)
    phys_g = torch.from_numpy(phys_scaled).to(device)
    labels_g = torch.from_numpy(labels).to(device)
    sizes_g = torch.from_numpy(sizes).to(device)

    tr_idx = np.asarray(tr, dtype=np.int64)
    va_idx = np.asarray(va, dtype=np.int64)
    te_idx = np.asarray(te, dtype=np.int64)

    model = ThermalMambaClean(**model_kwargs).to(device)
    criterion = ScaleAdaptiveMultiTaskLoss()
    opt = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    rng = np.random.RandomState(seed)

    vlb = labels[va_idx]; vsz = sizes[va_idx]
    vpos = (vlb == 1)
    best_obj = -1e9; best_state = None

    for ep in range(epochs):
        model.train()
        perm = tr_idx[rng.permutation(len(tr_idx))]
        for s in range(0, len(perm), 32):
            b = torch.from_numpy(perm[s:s + 32]).long().to(device)
            if len(b) < 2:
                continue
            opt.zero_grad()
            lg, ps = model(imgs[b], phys_g[b])
            loss = criterion(lg, ps, labels_g[b], sizes_g[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            vp, vs = predict(model, imgs, phys_g, va_idx)
            vap = average_precision_score(vlb, vp) * 100.0 if np.sum(vpos) > 0 else 0.0
            vmae = mean_absolute_error(vsz[vpos], vs[vpos]) if np.sum(vpos) > 0 else 0.1
            obj = vap - 25.0 * vmae
            if obj > best_obj:
                best_obj = obj
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)

    vp, vs = predict(model, imgs, phys_g, va_idx)
    val_th = select_val_threshold(vlb, vp)
    tp, ts = predict(model, imgs, phys_g, te_idx)
    m = compute_metrics(labels[te_idx], sizes[te_idx], tp, ts, val_th)
    m["params_m"] = sum(p.numel() for p in model.parameters()) / 1e6
    return m, tp, ts, vp


def select_val_block(block_ids, labels, test_block, protocol):
    pos_counts = {b: int(labels[block_ids == b].sum()) for b in range(10)}
    if protocol in ("S3", "S3b"):
        for i in range(1, 10):
            b = (test_block + i) % 10
            if b != test_block and pos_counts[b] > 0:
                return b
    elif protocol in ("S4", "S4b"):
        for b in range(test_block - 1, -1, -1):
            if pos_counts[b] > 0:
                return b
    raise RuntimeError(f"No valid val block for {protocol} test {test_block}: {pos_counts}")


def build_tasks(labels, sizes, layers, part_npz):
    blocks = (layers - 1) // 6
    tasks = []
    # S1: 5-seed random-frame with coordinates (7D)
    for sd in [42, 100, 200, 300, 400]:
        tasks.append(dict(protocol="S1", fold=sd, seed=sd,
                          tr=part_npz[f"train_{sd}"], va=part_npz[f"val_{sd}"], te=part_npz[f"test_{sd}"],
                          phys_key="7d", split_kind="random_frame", drop_size_overlap=False))
    # S2: 5-seed random-frame coordinate-free (3D)
    for sd in [42, 100, 200, 300, 400]:
        tasks.append(dict(protocol="S2", fold=sd, seed=sd,
                          tr=part_npz[f"train_{sd}"], va=part_npz[f"val_{sd}"], te=part_npz[f"test_{sd}"],
                          phys_key="3d", split_kind="random_frame", drop_size_overlap=False))
    # S3: 10-fold block CV, coordinate-free
    for b in range(10):
        va_b = select_val_block(blocks, labels, b, "S3")
        tasks.append(dict(protocol="S3", fold=b + 1, seed=100 + b,
                          tr=np.where((blocks != b) & (blocks != va_b))[0],
                          va=np.where(blocks == va_b)[0], te=np.where(blocks == b)[0],
                          phys_key="3d", split_kind="block", val_block=va_b + 1,
                          drop_size_overlap=False))
    # S4: 6 forward steps, coordinate-free
    for k in range(4, 10):
        va_b = select_val_block(blocks, labels, k, "S4")
        tasks.append(dict(protocol="S4", fold=k + 1, seed=200 + k,
                          tr=np.where((blocks < k) & (blocks != va_b))[0],
                          va=np.where(blocks == va_b)[0], te=np.where(blocks == k)[0],
                          phys_key="3d", split_kind="forward", val_block=va_b + 1,
                          drop_size_overlap=False))
    # S3b/S4b: drop train positives sharing exact test diameter
    for base in [t for t in tasks if t["protocol"] in ("S3", "S4")]:
        te_pos_sizes = set(np.round(sizes[base["te"]][labels[base["te"]] == 1], 4).tolist())
        tr = base["tr"]
        if te_pos_sizes:
            drop = (labels[tr] == 1) & np.isin(np.round(sizes[tr], 4), list(te_pos_sizes))
            tr2 = tr[~drop]
        else:
            tr2 = tr
        tasks.append(dict(protocol=base["protocol"] + "b", fold=base["fold"], seed=base["seed"],
                          tr=tr2, va=base["va"], te=base["te"], phys_key="3d",
                          split_kind=base["split_kind"], val_block=base["val_block"],
                          drop_size_overlap=True))
    # order: main generalization protocols first
    order = {"S3": 0, "S4": 1, "S3b": 2, "S4b": 3, "S2": 4, "S1": 5}
    tasks.sort(key=lambda t: (order.get(t["protocol"], 9), t["fold"]))
    return tasks


VARIANTS = {
    "tm_v3_relu": dict(head_kind="relu"),
    "tm_v3_bounded": dict(head_kind="bounded"),
    "tm_v3_nogate_bounded": dict(head_kind="bounded", use_gating=False),
    "tm_v3_nobiscan_bounded": dict(head_kind="bounded", bidirectional=False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--variants", default="all")
    args = ap.parse_args()
    assert MAMBA_AVAILABLE, "mamba_ssm required"

    c = torch.load(CACHE_PT, weights_only=False)
    part_npz = np.load(PART_NPZ)
    y = c["labels"].astype(np.float32)
    d = c["sizes"].astype(np.float32)
    layers = c["layers"].astype(int)
    frames = c["frames"].astype(int)
    imgs_2ch = torch.from_numpy(c["imgs_3ch"][:, :2].copy()).to(device)
    p7 = c["phys_7d_raw"].astype(np.float32)
    p3 = c["phys_3d_raw"].astype(np.float32)

    tasks = build_tasks(y, d, layers, part_npz)

    # split audit
    audit = []
    for t in tasks:
        tr, va, te = t["tr"], t["va"], t["te"]
        assert not (set(tr.tolist()) & set(va.tolist()) or set(tr.tolist()) & set(te.tolist()) or set(va.tolist()) & set(te.tolist()))
        assert len(set(tr.tolist()) | set(va.tolist()) | set(te.tolist())) == len(tr) + len(va) + len(te)
        if t["split_kind"] == "forward":
            assert layers[tr].max() < layers[te].min()
        te_pos = y[te] == 1
        audit.append(dict(protocol=t["protocol"], fold=t["fold"], val_block=t.get("val_block", ""),
                          ntrain=len(tr), nval=len(va), ntest=len(te),
                          train_positive=int(y[tr].sum()), val_positive=int(y[va].sum()),
                          test_positive=int(te_pos.sum()),
                          test_unique_positive_sizes=int(len(np.unique(np.round(d[te][te_pos], 4)))) if te_pos.sum() > 0 else 0,
                          split_kind=t["split_kind"], drop_size_overlap=bool(t["drop_size_overlap"]),
                          phys=t["phys_key"]))
    target = ROOT / ("smoke" if args.smoke else "results")
    target.mkdir(exist_ok=True)
    pd.DataFrame(audit).to_csv(ROOT / "split_audit_tm_clean.csv", index=False)

    meta = dict(
        model="Thermal-Mamba V3 Optimized (clean protocol)",
        nframes=len(y), positive_frames=int(y.sum()),
        unique_positive_diameters=int(len(np.unique(d))),
        epochs=args.epochs, tta=False,
        torch=torch.__version__, gpu=torch.cuda.get_device_name(),
        cache=CACHE_PT,
        protocol_note="S1/S2 random-frame reference; S3/S4 primary; S3b/S4b drop train positives sharing test diameter",
        variants={k: v for k, v in VARIANTS.items()},
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob("*.py")},
    )
    (ROOT / "manifest_tm_clean.json").write_text(json.dumps(meta, indent=2))

    names = list(VARIANTS.keys()) if args.variants == "all" else args.variants.split(",")
    run_tasks = tasks[:1] if args.smoke else tasks

    for name in names:
        kw = VARIANTS[name]
        for t in run_tasks:
            tag = f"{name}_{t['protocol']}_{t['fold']}"
            dest = target / (tag + ".json")
            if dest.exists():
                continue
            t0 = time.time()
            phys_raw = p7 if t["phys_key"] == "7d" else p3
            model_kwargs = dict(in_channels=2, phys_dim=phys_raw.shape[1], **kw)
            m, tp, ts, vp = run_task(
                model_kwargs, imgs_2ch, phys_raw, y, d,
                t["tr"], t["va"], t["te"],
                epochs=2 if args.smoke else args.epochs, seed=t["seed"])
            assert np.isfinite(tp).all() and np.isfinite(ts).all()
            if kw.get("head_kind") == "bounded":
                assert (ts >= 0.02).all() and (ts <= 1.20).all()
            m.update(variant=name, protocol=t["protocol"], fold=t["fold"], seed=t["seed"],
                     seconds=time.time() - t0,
                     test_positive=int((y[t["te"]] == 1).sum()),
                     val_positive=int((y[t["va"]] == 1).sum()),
                     split_kind=t["split_kind"],
                     drop_size_overlap=bool(t["drop_size_overlap"]),
                     phys_key=t["phys_key"])
            pd.DataFrame(dict(frame=frames[t["te"]], layer=layers[t["te"]],
                              label=y[t["te"]], size_mm=d[t["te"]],
                              probability=tp, pred_size_mm=ts,
                              threshold=m["val_th"])).to_csv(target / (tag + "_predictions.csv"), index=False)
            dest.write_text(json.dumps(m, indent=2))
            print(tag, json.dumps(m), flush=True)
    (target / "DONE").write_text(str(time.time()))


if __name__ == "__main__":
    main()
