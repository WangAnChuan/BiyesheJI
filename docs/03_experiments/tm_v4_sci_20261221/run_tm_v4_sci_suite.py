#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Thermal-Mamba V4 SCI Journal Experiment Suite
Directory on server: /root/autodl-tmp/tm_v4_sci_20261221/

Reuses the exact verified cache & splits from baselines_clean_20261220:
- Cache: /root/autodl-tmp/hurdle_revision2_20261220/pilot_multimodal_cache_v2_causal.pt
- Splits: Identical S3 (10), S4 (6), S3b (10, tr+va overlap-free), S4b (6, tr+va overlap-free), S2 (5)
- Zero leakage: train-only scaling (clamped [-6,6]), val-only checkpoint selection (every epoch),
  val-only Margin-Midpoint threshold calibration, single-view evaluation (tta=False), full determinism.

Stages:
  --stage ablation   : 4-step additive ablation ladder (v4a -> v4b -> v4c -> v4d), 37 folds each = 148 runs
  --stage multiseed  : 2 extra seeds (+1000, +2000) on S3/S4/S4b for v4c + CNN-BiLSTM + PyroNet-2D = 132 runs
  --stage profile    : Hardware profiling (Params, Latency B=1, FPS B=32) for all 7 Phase 2 baselines + V4
  --stage all        : Run ablation -> multiseed -> profile -> auto summary
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "42")
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import sys
import json
import time
import math
import random
import hashlib
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit, expit

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_score, recall_score,
    f1_score, confusion_matrix, precision_recall_curve, mean_absolute_error, r2_score
)

# Import verified split builder, scaler, and Phase 2 baselines directly for 100% parity
sys.path.insert(0, "/root/autodl-tmp/baselines_clean_20261220")
from run_clean_baselines import (
    CACHE_PT, PART_NPZ, MAMBA_AVAILABLE, device,
    set_all_seeds, fit_apply_scaler, build_tasks, audit_tasks, compute_metrics,
    SqueezeExcitation, BiMambaBlock,
    PyroNet2D_Clean, AnalyserPyroPP_Clean, ResRCNN_Clean,
    ResNet18_Clean, CNNBiLSTM_Clean, MFNMamba_Clean, ThermalMambaV3_Clean,
    StableFocalMultiTaskLoss,
)

warnings.filterwarnings("ignore", category=UserWarning)
torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parent


# =============================================================================
# 1. Validation-Only Margin-Midpoint Threshold & Calibration
# =============================================================================
def select_val_threshold_midpoint(val_labels: np.ndarray, val_probs: np.ndarray) -> tuple:
    """
    Strictly validation-only threshold selection fixing the PR-curve upper-edge cliff:
    1. Find F1-optimal threshold th_hi on val PR curve.
    2. Find highest score strictly below th_hi (the negative side of the separating margin).
    3. Place decision threshold at the logit-space midpoint of [neg_below, th_hi],
       preventing perfect-separation val blocks from snapping to th=0.87.
    Returns (th_mid, th_raw).
    """
    if np.sum(val_labels == 1) == 0:
        return 0.5, 0.5
    prec, rec, th = precision_recall_curve(val_labels, val_probs)
    if len(th) == 0:
        return 0.5, 0.5
    f1s = 2.0 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    best_i = int(np.nanargmax(f1s))
    th_raw = float(np.clip(th[best_i], 0.05, 0.95))

    below = val_probs[val_probs < th[best_i]]
    if len(below) > 0:
        neg_edge = float(np.clip(np.max(below), 1e-4, 1.0 - 1e-4))
        pos_edge = float(np.clip(th[best_i], 1e-4, 1.0 - 1e-4))
        th_mid = float(expit(0.5 * (logit(pos_edge) + logit(neg_edge))))
        th_mid = float(np.clip(th_mid, 0.05, 0.95))
    else:
        th_mid = th_raw
    return th_mid, th_raw


# =============================================================================
# 2. Thermal-Mamba V4 Architecture (Progressive Ablation Flags)
# =============================================================================
class ThermalMambaV4(nn.Module):
    """
    Thermal-Mamba V4 with clean additive ablation flags:
      - use_meanmax  : [mean, max] spatial pooling vs mean-only
      - asym_route   : Detection shielded to 19D coaxial-only (LayerNormed);
                       Regression uses unnormalized amplitude-preserving 27D Pyro+IR
      - bimodal_head : Physical bimodal mixture sizing (d_micro in [0.03,0.48], d_bulk in [0.45,1.15])
                       vs single bounded sigmoid in [0.02, 1.20]
    """
    def __init__(self, in_channels=3, coax_dim=19, total_phys_dim=27, embed_dim=96,
                 sub_dim=64, use_meanmax=True, asym_route=True, bimodal_head=True):
        super().__init__()
        self.coax_dim = coax_dim
        self.total_phys_dim = total_phys_dim
        self.use_meanmax = use_meanmax
        self.asym_route = asym_route
        self.bimodal_head = bimodal_head

        # Multi-scale stem + SE (identical capacity footprint to V3)
        self.stem_local = nn.Conv2d(in_channels, embed_dim // 2, 4, stride=4)
        self.stem_dilated = nn.Conv2d(in_channels, embed_dim // 2, 3, stride=4, padding=1)
        self.stem_norm = nn.BatchNorm2d(embed_dim)
        self.stem_se = SqueezeExcitation(embed_dim, 8)
        self.conv_stage = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim), nn.GELU(), SqueezeExcitation(embed_dim, 8)
        )
        self.mamba1 = BiMambaBlock(embed_dim, bidirectional=True)
        self.mamba2 = BiMambaBlock(embed_dim, bidirectional=True)

        vis_dim = embed_dim * 2 if use_meanmax else embed_dim
        det_phys_dim = coax_dim if asym_route else total_phys_dim

        # Detection subspace (scale-invariant, LayerNorm-stabilized)
        self.proj_inv = nn.Linear(vis_dim, sub_dim, bias=False)
        self.det_gate = nn.Sequential(
            nn.Linear(det_phys_dim, sub_dim), nn.GELU(), nn.Linear(sub_dim, sub_dim), nn.Sigmoid()
        )
        self.det_proj = nn.Sequential(
            nn.Linear(det_phys_dim, sub_dim), nn.GELU(), nn.Linear(sub_dim, sub_dim), nn.GELU()
        )
        self.det_norm = nn.LayerNorm(sub_dim)
        self.cls_head = nn.Sequential(nn.Linear(sub_dim, 48), nn.GELU(), nn.Dropout(0.2), nn.Linear(48, 1))

        # Metrology subspace (scale-equivariant, NO LayerNorm -> preserves thermal amplitude!)
        if asym_route:
            self.proj_eq = nn.Linear(vis_dim, sub_dim, bias=False)
            self.reg_cond_mlp = nn.Sequential(
                nn.Linear(total_phys_dim, sub_dim), nn.GELU(), nn.Linear(sub_dim, sub_dim)
            )
            reg_in_dim = sub_dim + total_phys_dim
        else:
            reg_in_dim = sub_dim

        self.reg_mlp = nn.Sequential(nn.Linear(reg_in_dim, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU())
        if bimodal_head:
            self.head_micro = nn.Linear(32, 1)
            self.head_bulk = nn.Linear(32, 1)
            self.head_regime = nn.Linear(32, 1)
            nn.init.constant_(self.head_micro.bias, 0.0)
            nn.init.constant_(self.head_bulk.bias, 0.5)
        else:
            self.head_single = nn.Linear(32, 1)

    def forward(self, x, phys, return_diag=False):
        x = F.interpolate(x, size=(200, 200), mode="bilinear", align_corners=False)
        x = self.stem_se(self.stem_norm(torch.cat([self.stem_local(x), self.stem_dilated(x)], dim=1)))
        seq = self.conv_stage(x).flatten(2).transpose(1, 2)
        seq = self.mamba2(self.mamba1(seq))

        if self.use_meanmax:
            h_vis = torch.cat([seq.mean(dim=1), seq.amax(dim=1)], dim=1)
        else:
            h_vis = seq.mean(dim=1)

        det_phys = phys[:, :self.coax_dim] if self.asym_route else phys
        v_inv = self.proj_inv(h_vis)
        g_det = self.det_gate(det_phys)
        z_inv = self.det_norm(v_inv * g_det + self.det_proj(det_phys) + v_inv)
        logits = self.cls_head(z_inv).squeeze(-1)

        if self.asym_route:
            v_eq = self.proj_eq(h_vis)
            cos_vec = F.cosine_similarity(v_inv, v_eq, dim=-1)
            cos_orth = cos_vec.pow(2).mean()
            z_eq = v_eq + self.reg_cond_mlp(phys)
            reg_in = torch.cat([z_eq, phys], dim=1)
        else:
            cos_orth = torch.tensor(0.0, device=x.device)
            cos_vec = torch.zeros(x.shape[0], device=x.device)
            reg_in = z_inv

        r_h = self.reg_mlp(reg_in)
        if self.bimodal_head:
            d_micro = 0.03 + 0.45 * torch.sigmoid(self.head_micro(r_h))
            d_bulk = 0.45 + 0.70 * torch.sigmoid(self.head_bulk(r_h))
            pi_bulk = torch.sigmoid(self.head_regime(r_h))
            pred_size = (pi_bulk * d_bulk + (1.0 - pi_bulk) * d_micro).squeeze(-1)
            pi_out = pi_bulk.squeeze(-1)
        else:
            pred_size = (0.02 + 1.18 * torch.sigmoid(self.head_single(r_h))).squeeze(-1)
            pi_out = torch.full_like(pred_size, -1.0)

        if return_diag:
            return logits, pred_size, cos_orth, {
                "pi_bulk": pi_out,
                "gate_mean": g_det.mean(dim=-1),
                "subspace_abs_cos": cos_vec.abs(),
            }
        return logits, pred_size, cos_orth


class CalibratedMultiTaskLoss(nn.Module):
    """
    Calibration-friendly multi-task loss:
    - Mild label smoothing (eps=0.02) + gentler Focal (gamma=1.5) + tiny logit L2 (5e-4)
      to prevent cross-fold logit explosion & overconfidence.
    - Physical + log-space Huber conditional sizing loss + light stopgrad expected-severity term.
    - Optional subspace orthogonality penalty.
    """
    def __init__(self, alpha=0.80, gamma=1.5, label_smooth=0.02, logit_l2=5e-4,
                 reg_weight=2.5, hurdle_weight=0.20, orth_weight=0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smooth = label_smooth
        self.logit_l2 = logit_l2
        self.reg_weight = reg_weight
        self.hurdle_weight = hurdle_weight
        self.orth_weight = orth_weight
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.huber = nn.HuberLoss(reduction="mean", delta=0.05)

    def forward(self, logits, pred_sizes, cos_orth, labels, true_sizes):
        y_smooth = labels * (1.0 - self.label_smooth) + 0.5 * self.label_smooth
        bce_loss = self.bce(logits, y_smooth)
        probs = torch.sigmoid(logits)
        pt = torch.where(labels == 1, probs, 1.0 - probs)
        alpha_t = torch.where(labels == 1, self.alpha, 1.0 - self.alpha)
        focal = (alpha_t * (1.0 - pt) ** self.gamma * bce_loss).mean()
        cal_reg = self.logit_l2 * (logits ** 2).mean()

        pos = (labels == 1)
        if pos.sum() > 0:
            p_pos = pred_sizes[pos]
            t_pos = true_sizes[pos]
            reg_loss = self.huber(p_pos, t_pos) + 0.4 * self.huber(torch.log(p_pos + 0.05), torch.log(t_pos + 0.05))
        else:
            reg_loss = torch.tensor(0.0, device=logits.device)

        exp_sev = probs.detach() * pred_sizes
        true_all = labels * true_sizes
        hurdle_loss = F.smooth_l1_loss(exp_sev, true_all, beta=0.05)

        return focal + cal_reg + self.reg_weight * reg_loss + self.hurdle_weight * hurdle_loss + self.orth_weight * cos_orth


# =============================================================================
# 3. Training & Prediction Engine
# =============================================================================
@torch.no_grad()
def predict_v4(model, imgs_g, phys_g, idx_arr, is_v4=True, batch_size=128):
    model.eval()
    n = len(idx_arr)
    probs = np.zeros(n, dtype=np.float32)
    sizes = np.zeros(n, dtype=np.float32)
    pi_arr = np.full(n, np.nan, dtype=np.float32)
    gate_arr = np.full(n, np.nan, dtype=np.float32)
    cos_arr = np.full(n, np.nan, dtype=np.float32)

    idx_t = torch.from_numpy(np.asarray(idx_arr, dtype=np.int64)).long().to(device)
    for s in range(0, n, batch_size):
        b = idx_t[s:s + batch_size]
        if is_v4:
            lg, ps, _, diag = model(imgs_g[b], phys_g[b], return_diag=True)
            pi_arr[s:s + batch_size] = diag["pi_bulk"].cpu().numpy()
            gate_arr[s:s + batch_size] = diag["gate_mean"].cpu().numpy()
            cos_arr[s:s + batch_size] = diag["subspace_abs_cos"].cpu().numpy()
        else:
            lg, ps = model(imgs_g[b], phys_g[b])
        probs[s:s + batch_size] = torch.sigmoid(lg).cpu().numpy()
        sizes[s:s + batch_size] = ps.cpu().numpy()
    return probs, sizes, pi_arr, gate_arr, cos_arr


def run_v4_or_baseline(model_fn, loss_fn, is_v4, imgs_g, phys_raw, labels, sizes,
                       tr, va, te, epochs, seed, lr=1e-3):
    set_all_seeds(seed)
    phys_scaled = fit_apply_scaler(phys_raw, tr, clip_val=6.0)
    phys_g = torch.from_numpy(phys_scaled).to(device)
    labels_g = torch.from_numpy(labels).to(device)
    sizes_g = torch.from_numpy(sizes).to(device)

    tr_idx = np.asarray(tr, dtype=np.int64)
    va_idx = np.asarray(va, dtype=np.int64)
    te_idx = np.asarray(te, dtype=np.int64)

    model = model_fn().to(device)
    criterion = loss_fn()
    opt = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    rng = np.random.RandomState(seed)

    vlb, vsz = labels[va_idx], sizes[va_idx]
    vpos = (vlb == 1)
    best_obj = -1e12
    best_state = None
    best_epoch = 0

    for ep in range(epochs):
        model.train()
        perm = tr_idx[rng.permutation(len(tr_idx))]
        for s in range(0, len(perm), 32):
            b = torch.from_numpy(perm[s:s + 32]).long().to(device)
            if len(b) < 2:
                continue
            opt.zero_grad()
            if is_v4:
                lg, ps, orth = model(imgs_g[b], phys_g[b])
                loss = criterion(lg, ps, orth, labels_g[b], sizes_g[b])
            else:
                lg, ps = model(imgs_g[b], phys_g[b])
                loss = criterion(lg, ps, labels_g[b], sizes_g[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        vp, vs, _, _, _ = predict_v4(model, imgs_g, phys_g, va_idx, is_v4=is_v4)
        vap = float(average_precision_score(vlb.astype(int), vp) * 100.0) if np.sum(vpos) > 0 else 0.0
        vmae = float(mean_absolute_error(vsz[vpos], vs[vpos])) if np.sum(vpos) > 0 else 0.5
        obj = vap - 25.0 * vmae
        if obj > best_obj:
            best_obj = obj
            best_epoch = ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    vp, _, _, _, _ = predict_v4(model, imgs_g, phys_g, va_idx, is_v4=is_v4)
    th_mid, th_raw = select_val_threshold_midpoint(vlb.astype(int), vp)
    tp, ts, pi_arr, gate_arr, cos_arr = predict_v4(model, imgs_g, phys_g, te_idx, is_v4=is_v4)

    # Record BOTH Margin-Midpoint metrics AND raw PR-curve threshold metrics for 100% transparency
    m = compute_metrics(labels[te_idx], sizes[te_idx], tp, ts, th_mid)
    m_raw = compute_metrics(labels[te_idx], sizes[te_idx], tp, ts, th_raw)
    m["val_th_raw"] = float(th_raw)
    m["f1_raw_th"] = float(m_raw["f1"])
    m["params_m"] = float(sum(p.numel() for p in model.parameters()) / 1e6)
    m["best_epoch"] = int(best_epoch)
    return m, tp, ts, pi_arr, gate_arr, cos_arr


# =============================================================================
# 4. Hardware Efficiency Profiling (Params, Latency B=1, FPS B=32)
# =============================================================================
def run_hardware_profiling(out_dir: Path):
    models_to_profile = [
        ("PyroNet-2D (3ch+27D)", lambda: PyroNet2D_Clean(3, 27, "bounded"), False),
        ("AnalyserPyro++ (3ch+27D)", lambda: AnalyserPyroPP_Clean(3, 27, "bounded"), False),
        ("Res-RCNN (3ch img-only)", lambda: ResRCNN_Clean(3, 0, "bounded"), False),
        ("CNN-BiLSTM (3ch+27D)", lambda: CNNBiLSTM_Clean(3, 27, 64, "bounded"), False),
        ("ResNet-18 (3ch+27D)", lambda: ResNet18_Clean(3, 27, "bounded"), False),
        ("MFN-Mamba (3ch+27D)", lambda: MFNMamba_Clean(3, 27, 96, "bounded"), False),
        ("Thermal-Mamba V3 (3ch+27D)", lambda: ThermalMambaV3_Clean(3, 27, head_kind="bounded"), False),
        ("Thermal-Mamba V4c (Proposed)", lambda: ThermalMambaV4(3, 19, 27, use_meanmax=True, asym_route=True, bimodal_head=True), True),
    ]
    rows = []
    for name, fn, is_v4 in models_to_profile:
        m = fn().to(device).eval()
        params_m = sum(p.numel() for p in m.parameters()) / 1e6
        x1 = torch.zeros((1, 3, 200, 201), device=device)
        p1 = torch.zeros((1, 27), device=device)
        x32 = torch.zeros((32, 3, 200, 201), device=device)
        p32 = torch.zeros((32, 27), device=device)

        with torch.no_grad():
            for _ in range(20):
                _ = m(x1, p1)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(200):
                _ = m(x1, p1)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            lat_ms = (time.perf_counter() - t0) / 200.0 * 1000.0

            for _ in range(10):
                _ = m(x32, p32)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            for _ in range(50):
                _ = m(x32, p32)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            fps32 = (50 * 32) / (time.perf_counter() - t1)

        rows.append(dict(
            model=name, params_m=round(params_m, 4),
            latency_b1_ms=round(lat_ms, 3), fps_b32=round(fps32, 1),
            lens_realtime_margin_x=round(150.0 / lat_ms, 1),
        ))
        print(f"[PROFILE] {name:30s} | Params={params_m:.3f}M | Lat(B=1)={lat_ms:.2f}ms | FPS(B=32)={fps32:.1f} | Margin={150.0/lat_ms:.1f}x", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "hardware_efficiency_profile.csv", index=False)


# =============================================================================
# 5. Main Runner
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["ablation", "multiseed", "profile", "all"], default="all")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=35)
    args = ap.parse_args()

    assert MAMBA_AVAILABLE, "mamba_ssm required"
    ROOT.mkdir(parents=True, exist_ok=True)
    out_dir = ROOT / ("smoke" if args.smoke else "results")
    out_dir.mkdir(exist_ok=True)

    c = torch.load(CACHE_PT, weights_only=False)
    part_npz = np.load(PART_NPZ)
    y = c["labels"].astype(np.float32)
    d = c["sizes"].astype(np.float32)
    layers = c["layers"].astype(int)
    frames = c["frames"].astype(int)
    imgs_3ch = torch.from_numpy(c["imgs_3ch"]).to(device)
    phys_27d = c["phys_pyro_ir_cf_raw"].astype(np.float32)

    tasks = build_tasks(y, d, layers, part_npz)
    audit_df = audit_tasks(tasks, y, d, layers)
    audit_df.to_csv(ROOT / "split_audit_v4.csv", index=False)

    # Save manifest
    manifest = dict(
        suite="tm_v4_sci_20261221",
        nframes=int(len(y)), positive_frames=int(y.sum()),
        unique_positive_diameters=int(len(np.unique(np.round(d[y == 1], 4)))),
        epochs=int(args.epochs), tta=False,
        thresholding="validation-only logit Margin-Midpoint (also logs raw PR threshold)",
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob("*.py"))},
    )
    (ROOT / "manifest_v4.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Build run jobs
    jobs = []
    ablation_variants = [
        ("tm_v4a_meanmax_calib", True, lambda: ThermalMambaV4(3, 19, 27, use_meanmax=True, asym_route=False, bimodal_head=False),
         lambda: CalibratedMultiTaskLoss(orth_weight=0.0)),
        ("tm_v4b_asym_route", True, lambda: ThermalMambaV4(3, 19, 27, use_meanmax=True, asym_route=True, bimodal_head=False),
         lambda: CalibratedMultiTaskLoss(orth_weight=0.0)),
        ("tm_v4c_asym_bimodal", True, lambda: ThermalMambaV4(3, 19, 27, use_meanmax=True, asym_route=True, bimodal_head=True),
         lambda: CalibratedMultiTaskLoss(orth_weight=0.0)),
        ("tm_v4d_asym_bimodal_orth", True, lambda: ThermalMambaV4(3, 19, 27, use_meanmax=True, asym_route=True, bimodal_head=True),
         lambda: CalibratedMultiTaskLoss(orth_weight=0.05)),
    ]

    if args.stage in ("ablation", "all"):
        for name, is_v4, mfn, lfn in ablation_variants:
            for t in tasks:
                if t["protocol"] in ("S3", "S4", "S3b", "S4b", "S2"):
                    jobs.append((name, 0, is_v4, mfn, lfn, t))

    if args.stage in ("multiseed", "all"):
        ms_models = [
            ("tm_v4c_asym_bimodal", True, lambda: ThermalMambaV4(3, 19, 27, use_meanmax=True, asym_route=True, bimodal_head=True),
             lambda: CalibratedMultiTaskLoss(orth_weight=0.0)),
            ("dl_cnn_bilstm_3ch_27d", False, lambda: CNNBiLSTM_Clean(3, 27, 64, "bounded"),
             lambda: StableFocalMultiTaskLoss()),
            ("dl_pyronet2d_3ch_27d", False, lambda: PyroNet2D_Clean(3, 27, "bounded"),
             lambda: StableFocalMultiTaskLoss()),
        ]
        for seed_off in (1000, 2000):
            for name, is_v4, mfn, lfn in ms_models:
                for t in tasks:
                    if t["protocol"] in ("S3", "S4", "S4b"):
                        jobs.append((name, seed_off, is_v4, mfn, lfn, t))

    if args.smoke:
        # 1 fold per ablation variant + profile
        seen = set()
        smoke_jobs = []
        for j in jobs:
            if j[0] not in seen and j[1] == 0:
                smoke_jobs.append(j)
                seen.add(j[0])
        jobs = smoke_jobs

    t_all = time.time()
    print(f"[START] stage={args.stage} | jobs={len(jobs)} | smoke={args.smoke}", flush=True)
    for idx_j, (name, seed_off, is_v4, mfn, lfn, t) in enumerate(jobs, 1):
        sfx = "" if seed_off == 0 else f"_s{seed_off}"
        tag = f"{name}{sfx}_{t['protocol']}_{t['fold']}"
        dest = out_dir / (tag + ".json")
        if dest.exists():
            continue
        t0 = time.time()
        m, tp, ts, pi_arr, gate_arr, cos_arr = run_v4_or_baseline(
            mfn, lfn, is_v4, imgs_3ch, phys_27d, y, d,
            t["tr"], t["va"], t["te"],
            epochs=2 if args.smoke else args.epochs,
            seed=t["seed"] + seed_off
        )
        assert np.isfinite(tp).all() and np.isfinite(ts).all(), f"Non-finite in {tag}"
        m.update(
            model=name, seed_offset=seed_off, protocol=t["protocol"], fold=t["fold"],
            seed=t["seed"] + seed_off, val_block=t["val_block"], split_kind=t["split_kind"],
            drop_size_overlap=bool(t["drop_size_overlap"]),
            test_positive=int((y[t["te"]] == 1).sum()),
            val_positive=int((y[t["va"]] == 1).sum()),
            seconds=round(time.time() - t0, 3),
        )
        pd.DataFrame(dict(
            frame=frames[t["te"]], layer=layers[t["te"]], label=y[t["te"]], size_mm=d[t["te"]],
            probability=tp, pred_size_mm=ts, threshold=m["val_th"], threshold_raw=m["val_th_raw"],
            pi_bulk=pi_arr, gate_mean=gate_arr, subspace_abs_cos=cos_arr
        )).to_csv(out_dir / (tag + "_predictions.csv"), index=False)
        dest.write_text(json.dumps(m, indent=2), encoding="utf-8")
        print(f"[{idx_j}/{len(jobs)}] {tag} | AP={m['pr_auc']} F1(mid)={m['f1']:.4f} F1(raw)={m['f1_raw_th']:.4f} MAE={m['pos_mae']} ({m['seconds']:.1f}s)", flush=True)

    if args.stage in ("profile", "all") or args.smoke:
        run_hardware_profiling(out_dir)

    (out_dir / "DONE").write_text(f"{time.time():.3f}\nelapsed={time.time()-t_all:.1f}s\n", encoding="utf-8")
    print(f"[COMPLETE] Finished in {time.time() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
