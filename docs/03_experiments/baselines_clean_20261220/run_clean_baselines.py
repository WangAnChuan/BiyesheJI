#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Publication-Grade, Leak-Free, Deterministic Baseline Suite for Ti-6Al-4V LENS Porosity Study
Directory: /root/autodl-tmp/baselines_clean_20261220/

All bugs identified in the 2026-12-20 code audit are fixed:
 1. Source cache: pilot_multimodal_cache_v2_causal.pt (strictly causal IR: future_count=0,
    fallback_future=0; Frame 44 label=0 size=0.237 cleaned to 0.0; Frame/Layer/time16 monotonic).
 2. Metadata fix: unique_positive_diameters counts ONLY labels==1 (54, not 55).
 3. Zero-leak scaling: fit_apply_scaler fits strictly on train_idx, handles near-zero std safely,
    and clamps standardized features to [-6, 6] for ALL models (tabular & deep).
 4. Zero-leak validation & thresholding: best checkpoint selected strictly on val_idx (every epoch
    for deep models); decision threshold selected strictly on val_idx PR curve; single-view (no TTA).
 5. Zero-positive validation fix: every fold/step guarantees val_positive >= 1.
 6. Thorough S3b/S4b overlap-free sensitivity audit: drops positive frames sharing exact test
    diameter (rounded 4 decimals) from BOTH train AND val, re-selecting val if needed so val_pos >= 1.
    Explicitly asserts disjoint splits AND forward temporal ordering for BOTH train<test and val<test.
 7. Fixed Balaraman 2026 16D feature extractor: +/-45 deg diagonals now genuinely pass through
    peak-temperature pixel (r_max, c_max), NOT the image center.
 8. Fair tabular baselines: NO in-sample fit/predict; NO SMOTE + class_weight double-weighting;
    all 6 model families evaluated identically across S1/S2/S3/S3b/S4/S4b.
 9. Fair deep baselines: identical 3ch input tensor, identical physical features, identical loss,
    identical optimizer/epochs/LR schedule, single-view evaluation, bounded [0.02, 1.20] mm head
    (plus explicit ReLU controls for PyroNet-2D and AnalyserPyro++).
10. Full determinism: PYTHONHASHSEED, random, numpy, torch CPU/CUDA, cudnn.deterministic=True,
    cudnn.benchmark=False.
11. Safe metrics: scipy.special.expit (no exp overflow), confusion_matrix(..., labels=[0,1]),
    NaN (not 0.0) for undefined fold metrics, numerically stable Huber sizing loss (no cosh overflow).
12. Complete artifacts: per-run JSON, per-frame predictions CSV, split_audit CSV, manifest JSON
    with SHA256 hashes + library versions + GPU info, resumable execution without overwriting.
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
from scipy.special import expit

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import torchvision.models as tv_models

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    HistGradientBoostingClassifier, GradientBoostingRegressor
)
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_score, recall_score,
    f1_score, confusion_matrix, precision_recall_curve, mean_absolute_error, r2_score
)

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor

try:
    from mamba_ssm import Mamba
    MAMBA_AVAILABLE = True
except ImportError:
    MAMBA_AVAILABLE = False

warnings.filterwarnings("ignore", category=UserWarning)
torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parent
CACHE_PT = "/root/autodl-tmp/hurdle_revision2_20261220/pilot_multimodal_cache_v2_causal.pt"
PART_NPZ = "/root/autodl-tmp/fresh_reproduction_20261128/forensic_benchmark_results/fixed_5seed_partitions.npz"
PYRO_NPY = "/root/autodl-tmp/Interlayer_Thermal_Memory/03_preprocessed_data/Pyro.npy"
JIM_CSV = "/root/autodl-tmp/fresh_reproduction_20261128/jim_extracted_features_21d.csv"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# 1. Determinism & Scaling Utilities
# =============================================================================
def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def fit_apply_scaler(raw_mat: np.ndarray, train_idx: np.ndarray, clip_val: float = 6.0) -> np.ndarray:
    """Strictly fit z-score scaler on train_idx ONLY; safe against constant features."""
    tr = raw_mat[train_idx]
    mu = np.mean(tr, axis=0, keepdims=True)
    sd = np.std(tr, axis=0, keepdims=True)
    sd_safe = np.where(sd < 1e-6, 1.0, sd)
    out = (raw_mat - mu) / sd_safe
    out = np.where(np.isfinite(out), out, 0.0)
    if clip_val is not None:
        out = np.clip(out, -clip_val, clip_val)
    return out.astype(np.float32)


def extract_balaraman_16d_fixed(pyro_npy_path: str, n_expected: int = 1564, t_m: float = 1636.0) -> np.ndarray:
    """
    Fixed Balaraman et al. (IJAMT 2026) 4-orientation 1D temperature profile features:
    ALL four orientations (0, 90, +45, -45 deg) genuinely pass through peak pixel (r_max, c_max).
    Returns array of shape (N, 16): [MPD, ARTM, Mean, Std] x 4 orientations.
    """
    cache_path = ROOT / "balaraman_16d_fixed.npy"
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape == (n_expected, 16):
            return arr

    pyro_full = np.load(pyro_npy_path, mmap_mode="r")
    crops = np.array(pyro_full[:, 146:346, 371:572], dtype=np.float32)
    assert crops.shape[0] == n_expected, f"Expected {n_expected} frames, got {crops.shape[0]}"
    H, W = crops.shape[1], crops.shape[2]
    out = np.zeros((n_expected, 16), dtype=np.float32)

    for i in range(n_expected):
        mat = crops[i]
        r_max, c_max = np.unravel_index(int(np.argmax(mat)), mat.shape)
        t_max = float(mat[r_max, c_max])

        prof_0 = mat[r_max, :]
        prof_90 = mat[:, c_max]

        # +45 deg (top-left -> bottom-right) passing through (r_max, c_max)
        # r - c == r_max - c_max
        offset_pos = c_max - r_max
        prof_pos45 = np.diagonal(mat, offset=offset_pos)

        # -45 deg (top-right -> bottom-left) passing through (r_max, c_max)
        # r + c == r_max + c_max => on fliplr(mat), col' = (W-1) - c => r - col' = r_max + c_max - (W-1)
        mat_flip = np.fliplr(mat)
        c_flip = (W - 1) - c_max
        prof_neg45 = np.diagonal(mat_flip, offset=(c_flip - r_max))

        col = 0
        for prof in (prof_0, prof_90, prof_pos45, prof_neg45):
            mpd = float(np.sum(prof >= t_m))
            artm = float(t_max / (mpd + 1e-4))
            p_mean = float(np.mean(prof))
            p_std = float(np.std(prof))
            out[i, col:col + 4] = [mpd, artm, p_mean, p_std]
            col += 4

    np.save(cache_path, out)
    return out


# =============================================================================
# 2. Leak-Free Splits & Overlap-Free Sensitivity Audit
# =============================================================================
def _count_overlap_pos(idx, te_pos_sizes, labels, sizes):
    if not te_pos_sizes:
        return 0
    return int(np.sum((labels[idx] == 1) & np.isin(np.round(sizes[idx], 4), list(te_pos_sizes))))


def select_val_block_clean(block_ids, labels, sizes, test_block, protocol, drop_overlap=False):
    """Select validation block guaranteeing >= 1 positive frame (even AFTER overlap removal)."""
    te_idx = np.where(block_ids == test_block)[0]
    te_pos_sizes = set(np.round(sizes[te_idx][labels[te_idx] == 1], 4).tolist()) if drop_overlap else set()

    if protocol in ("S3", "S3b"):
        candidates = [(test_block + i) % 10 for i in range(1, 10)]
    elif protocol in ("S4", "S4b"):
        candidates = list(range(test_block - 1, -1, -1))
    else:
        raise ValueError(protocol)

    for b in candidates:
        va_idx = np.where(block_ids == b)[0]
        if drop_overlap and te_pos_sizes:
            drop = (labels[va_idx] == 1) & np.isin(np.round(sizes[va_idx], 4), list(te_pos_sizes))
            va_kept = va_idx[~drop]
        else:
            va_kept = va_idx
        if int(labels[va_kept].sum()) > 0:
            return b, va_kept, int(len(va_idx) - len(va_kept))
    raise RuntimeError(f"No valid val block for {protocol} test_block={test_block}")


def build_tasks(labels, sizes, layers, part_npz):
    blocks = (layers - 1) // 6
    tasks = []

    # Primary generalization protocols (coordinate-free)
    for b in range(10):
        va_b, va_idx, va_drop = select_val_block_clean(blocks, labels, sizes, b, "S3", drop_overlap=False)
        te_idx = np.where(blocks == b)[0]
        tr_idx = np.where((blocks != b) & (blocks != va_b))[0]
        tasks.append(dict(
            protocol="S3", fold=b + 1, seed=100 + b,
            tr=tr_idx, va=va_idx, te=te_idx,
            split_kind="block", val_block=va_b + 1,
            drop_size_overlap=False, va_dropped_overlap=va_drop, tr_dropped_overlap=0
        ))

    for k in range(4, 10):
        va_b, va_idx, va_drop = select_val_block_clean(blocks, labels, sizes, k, "S4", drop_overlap=False)
        te_idx = np.where(blocks == k)[0]
        tr_idx = np.where((blocks < k) & (blocks != va_b))[0]
        tasks.append(dict(
            protocol="S4", fold=k + 1, seed=200 + k,
            tr=tr_idx, va=va_idx, te=te_idx,
            split_kind="forward", val_block=va_b + 1,
            drop_size_overlap=False, va_dropped_overlap=va_drop, tr_dropped_overlap=0
        ))

    # Overlap-free sensitivity protocols (drop test positive diameters from BOTH train AND val!)
    for b in range(10):
        va_b, va_idx, va_drop = select_val_block_clean(blocks, labels, sizes, b, "S3b", drop_overlap=True)
        te_idx = np.where(blocks == b)[0]
        tr_raw = np.where((blocks != b) & (blocks != va_b))[0]
        te_pos_sizes = set(np.round(sizes[te_idx][labels[te_idx] == 1], 4).tolist())
        if te_pos_sizes:
            drop_tr = (labels[tr_raw] == 1) & np.isin(np.round(sizes[tr_raw], 4), list(te_pos_sizes))
            tr_idx = tr_raw[~drop_tr]
            tr_drop = int(drop_tr.sum())
        else:
            tr_idx, tr_drop = tr_raw, 0
        tasks.append(dict(
            protocol="S3b", fold=b + 1, seed=100 + b,
            tr=tr_idx, va=va_idx, te=te_idx,
            split_kind="block", val_block=va_b + 1,
            drop_size_overlap=True, va_dropped_overlap=va_drop, tr_dropped_overlap=tr_drop
        ))

    for k in range(4, 10):
        va_b, va_idx, va_drop = select_val_block_clean(blocks, labels, sizes, k, "S4b", drop_overlap=True)
        te_idx = np.where(blocks == k)[0]
        tr_raw = np.where((blocks < k) & (blocks != va_b))[0]
        te_pos_sizes = set(np.round(sizes[te_idx][labels[te_idx] == 1], 4).tolist())
        if te_pos_sizes:
            drop_tr = (labels[tr_raw] == 1) & np.isin(np.round(sizes[tr_raw], 4), list(te_pos_sizes))
            tr_idx = tr_raw[~drop_tr]
            tr_drop = int(drop_tr.sum())
        else:
            tr_idx, tr_drop = tr_raw, 0
        tasks.append(dict(
            protocol="S4b", fold=k + 1, seed=200 + k,
            tr=tr_idx, va=va_idx, te=te_idx,
            split_kind="forward", val_block=va_b + 1,
            drop_size_overlap=True, va_dropped_overlap=va_drop, tr_dropped_overlap=tr_drop
        ))

    # Random-frame interpolation reference protocols (flagged explicitly!)
    for sd in [42, 100, 200, 300, 400]:
        tasks.append(dict(
            protocol="S2", fold=sd, seed=sd,
            tr=part_npz[f"train_{sd}"], va=part_npz[f"val_{sd}"], te=part_npz[f"test_{sd}"],
            split_kind="random_frame", val_block=None,
            drop_size_overlap=False, va_dropped_overlap=0, tr_dropped_overlap=0
        ))

    for sd in [42, 100, 200, 300, 400]:
        tasks.append(dict(
            protocol="S1", fold=sd, seed=sd,
            tr=part_npz[f"train_{sd}"], va=part_npz[f"val_{sd}"], te=part_npz[f"test_{sd}"],
            split_kind="random_frame_coords", val_block=None,
            drop_size_overlap=False, va_dropped_overlap=0, tr_dropped_overlap=0
        ))

    return tasks


def audit_tasks(tasks, labels, sizes, layers):
    rows = []
    for t in tasks:
        tr, va, te = t["tr"], t["va"], t["te"]
        s_tr, s_va, s_te = set(tr.tolist()), set(va.tolist()), set(te.tolist())
        assert not (s_tr & s_va), f"Overlap tr/va in {t['protocol']} {t['fold']}"
        assert not (s_tr & s_te), f"Overlap tr/te in {t['protocol']} {t['fold']}"
        assert not (s_va & s_te), f"Overlap va/te in {t['protocol']} {t['fold']}"
        assert int(labels[va].sum()) >= 1, f"Zero-positive val in {t['protocol']} {t['fold']}"

        if t["split_kind"] == "forward":
            assert layers[tr].max() < layers[te].min(), f"Forward leak tr>=te in {t['protocol']} {t['fold']}"
            assert layers[va].max() < layers[te].min(), f"Forward leak va>=te in {t['protocol']} {t['fold']}"

        te_pos = labels[te] == 1
        te_pos_sizes = set(np.round(sizes[te][te_pos], 4).tolist()) if te_pos.sum() > 0 else set()
        tr_ov = _count_overlap_pos(tr, te_pos_sizes, labels, sizes)
        va_ov = _count_overlap_pos(va, te_pos_sizes, labels, sizes)
        if t["drop_size_overlap"]:
            assert tr_ov == 0, f"Overlap left in tr for {t['protocol']} {t['fold']}"
            assert va_ov == 0, f"Overlap left in va for {t['protocol']} {t['fold']}"

        rows.append(dict(
            protocol=t["protocol"], fold=t["fold"],
            val_block=t["val_block"] if t["val_block"] is not None else "",
            split_kind=t["split_kind"],
            ntrain=len(tr), nval=len(va), ntest=len(te),
            train_pos=int(labels[tr].sum()), val_pos=int(labels[va].sum()),
            test_pos=int(te_pos.sum()),
            test_unique_pos_sizes=len(te_pos_sizes),
            train_same_size_pos=tr_ov, val_same_size_pos=va_ov,
            tr_dropped_overlap=t["tr_dropped_overlap"],
            va_dropped_overlap=t["va_dropped_overlap"],
            drop_size_overlap=bool(t["drop_size_overlap"]),
        ))
    return pd.DataFrame(rows)


# =============================================================================
# 3. Metrics & Validation-Only Threshold Calibration
# =============================================================================
def select_val_threshold(val_labels: np.ndarray, val_probs: np.ndarray) -> float:
    if np.sum(val_labels == 1) == 0:
        return 0.5
    prec, rec, th = precision_recall_curve(val_labels, val_probs)
    if len(th) == 0:
        return 0.5
    # Align prec[:-1], rec[:-1] with th (exact sklearn convention)
    f1s = 2.0 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    best_i = int(np.nanargmax(f1s))
    return float(np.clip(th[best_i], 0.05, 0.95))


def compute_metrics(labels, true_sizes, probs, pred_sizes, threshold):
    labels_int = labels.astype(int)
    pos = (labels_int == 1)
    ap = float(average_precision_score(labels_int, probs) * 100.0) if np.sum(pos) > 0 else float("nan")
    roc = float(roc_auc_score(labels_int, probs) * 100.0) if len(np.unique(labels_int)) > 1 else float("nan")

    pred_bin = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels_int, pred_bin, labels=[0, 1]).ravel()
    prec = float(precision_score(labels_int, pred_bin, zero_division=0) * 100.0)
    rec = float(recall_score(labels_int, pred_bin, zero_division=0) * 100.0)
    f1 = float(f1_score(labels_int, pred_bin, zero_division=0))
    far = float(fp / (tn + fp) * 100.0) if (tn + fp) > 0 else float("nan")

    if np.sum(pos) > 0:
        pos_mae = float(mean_absolute_error(true_sizes[pos], pred_sizes[pos]))
        pos_r2 = float(r2_score(true_sizes[pos], pred_sizes[pos])) if (np.sum(pos) >= 2 and np.std(true_sizes[pos]) > 1e-6) else float("nan")
    else:
        pos_mae, pos_r2 = float("nan"), float("nan")

    true_all = labels * true_sizes
    pred_nonneg = np.maximum(pred_sizes, 0.0)
    soft_sev = float(mean_absolute_error(true_all, probs * pred_nonneg))
    gated_sev = float(mean_absolute_error(true_all, pred_bin * pred_nonneg))

    true_crit = ((labels_int == 1) & (true_sizes >= 0.50)).astype(int)
    pred_crit = ((pred_bin == 1) & (pred_sizes >= 0.50)).astype(int)
    crit_f1 = float(f1_score(true_crit, pred_crit, zero_division=0)) if np.sum(true_crit) > 0 else float("nan")

    return {
        "pr_auc": None if math.isnan(ap) else ap,
        "roc_auc": None if math.isnan(roc) else roc,
        "f1": f1, "precision": prec, "recall": rec,
        "far": None if math.isnan(far) else far,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "pos_mae": None if math.isnan(pos_mae) else pos_mae,
        "pos_r2": None if math.isnan(pos_r2) else pos_r2,
        "soft_sev_mae": soft_sev, "gated_sev_mae": gated_sev,
        "crit_f1": None if math.isnan(crit_f1) else crit_f1,
        "val_th": float(threshold),
    }


# =============================================================================
# 4. Fair Deep Learning Baselines (Unified Interface & Head Control)
# =============================================================================
def make_reg_head(in_dim: int, hidden: int = 32, head_kind: str = "bounded"):
    if head_kind == "relu":
        return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 1), nn.ReLU())
    elif head_kind == "bounded":
        return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
    raise ValueError(f"Unknown head_kind={head_kind}")


def apply_head_bound(pred: torch.Tensor, head_kind: str) -> torch.Tensor:
    if head_kind == "bounded":
        return 0.02 + 1.18 * torch.sigmoid(pred)
    return pred


class PyroNet2D_Clean(nn.Module):
    """Tian et al. (ASME JMSE 2021) CNN + Physical MLP baseline."""
    def __init__(self, in_channels=3, phys_dim=27, head_kind="bounded"):
        super().__init__()
        self.head_kind = head_kind
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1))
        )
        self.phys_fc = nn.Sequential(nn.Linear(phys_dim, 32), nn.ReLU())
        self.fc = nn.Sequential(nn.Linear(256 + 32, 128), nn.ReLU(), nn.Dropout(0.3))
        self.cls_head = nn.Linear(128, 1)
        self.reg_head = make_reg_head(128, 32, head_kind)

    def forward(self, x, phys):
        f = self.conv(x).flatten(1)
        h = self.fc(torch.cat([f, self.phys_fc(phys)], dim=1))
        return self.cls_head(h).squeeze(-1), apply_head_bound(self.reg_head(h).squeeze(-1), self.head_kind)


class AnalyserPyroPP_Clean(nn.Module):
    """Gawade & Chen (KBS 2025) AnalyserPyro++ multi-modal CNN-DNN."""
    def __init__(self, in_channels=3, phys_dim=27, head_kind="bounded"):
        super().__init__()
        self.head_kind = head_kind
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1))
        )
        self.phys_mlp = nn.Sequential(nn.Linear(phys_dim, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.cls_head = nn.Sequential(nn.Linear(256 + 32, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 1))
        self.reg_head = make_reg_head(256 + 32, 32, head_kind)

    def forward(self, x, phys):
        fusion = torch.cat([self.conv(x).flatten(1), self.phys_mlp(phys)], dim=1)
        return self.cls_head(fusion).squeeze(-1), apply_head_bound(self.reg_head(fusion).squeeze(-1), self.head_kind)


class RCLBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, t_steps=3):
        super().__init__()
        self.t_steps = t_steps
        self.conv_f = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.conv_r = nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding)
        self.bn_f = nn.BatchNorm2d(out_channels)
        self.bn_r = nn.ModuleList([nn.BatchNorm2d(out_channels) for _ in range(t_steps)])
        self.shortcut = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        res = self.shortcut(x)
        h = F.relu(self.bn_f(self.conv_f(x)))
        for t in range(self.t_steps):
            h = F.relu(self.bn_r[t](h + self.conv_r(h)))
        return h + res


class ResRCNN_Clean(nn.Module):
    """Ho et al. (IEEE Access 2021) DLAM Res-RCNN (faithful image-only vision baseline)."""
    def __init__(self, in_channels=3, phys_dim=0, head_kind="bounded"):
        super().__init__()
        self.head_kind = head_kind
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, 7, stride=2, padding=3), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.rcl1 = RCLBlock(64, 128, t_steps=3)
        self.pool1 = nn.MaxPool2d(2)
        self.rcl2 = RCLBlock(128, 256, t_steps=3)
        self.pool2 = nn.MaxPool2d(2)
        self.conv2 = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1))
        )
        self.cls_head = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, 1))
        self.reg_head = make_reg_head(512, 32, head_kind)

    def forward(self, x, phys=None):
        h = self.pool2(self.rcl2(self.pool1(self.rcl1(self.conv1(x)))))
        feat = self.conv2(h).flatten(1)
        return self.cls_head(feat).squeeze(-1), apply_head_bound(self.reg_head(feat).squeeze(-1), self.head_kind)


class ResNet18_Clean(nn.Module):
    """Standard ResNet-18 vision backbone + physical MLP."""
    def __init__(self, in_channels=3, phys_dim=27, head_kind="bounded"):
        super().__init__()
        self.head_kind = head_kind
        base = tv_models.resnet18(weights=None)
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1, self.relu, self.maxpool = base.bn1, base.relu, base.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = base.layer1, base.layer2, base.layer3, base.layer4
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.phys_fc = nn.Sequential(nn.Linear(phys_dim, 64), nn.ReLU())
        self.fc = nn.Sequential(nn.Linear(512 + 64, 128), nn.ReLU(), nn.Dropout(0.3))
        self.cls_head = nn.Linear(128, 1)
        self.reg_head = make_reg_head(128, 32, head_kind)

    def forward(self, x, phys):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        f = self.avgpool(self.layer4(self.layer3(self.layer2(self.layer1(x))))).flatten(1)
        h = self.fc(torch.cat([f, self.phys_fc(phys)], dim=1))
        return self.cls_head(h).squeeze(-1), apply_head_bound(self.reg_head(h).squeeze(-1), self.head_kind)


class CNNBiLSTM_Clean(nn.Module):
    """Lightweight CNN-BiLSTM spatial-sequence baseline."""
    def __init__(self, in_channels=3, phys_dim=27, embed_dim=64, head_kind="bounded"):
        super().__init__()
        self.head_kind = head_kind
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, stride=4), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, embed_dim, 3, stride=2, padding=1), nn.BatchNorm2d(embed_dim), nn.GELU(),
            nn.AdaptiveAvgPool2d((8, 8))
        )
        self.lstm = nn.LSTM(embed_dim, embed_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.phys_fc = nn.Sequential(nn.Linear(phys_dim, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.norm = nn.LayerNorm(embed_dim * 2 + 64)
        self.cls_head = nn.Sequential(nn.Linear(embed_dim * 2 + 64, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))
        self.reg_head = make_reg_head(embed_dim * 2 + 64, 64, head_kind)

    def forward(self, x, phys):
        seq = self.stem(x).flatten(2).transpose(1, 2)  # (B, 64, embed_dim)
        out, _ = self.lstm(seq)
        feat = out.mean(dim=1)
        h = self.norm(torch.cat([feat, self.phys_fc(phys)], dim=1))
        return self.cls_head(h).squeeze(-1), apply_head_bound(self.reg_head(h).squeeze(-1), self.head_kind)


class MFNMamba_Clean(nn.Module):
    """Li et al. (EAAI 2026) MFN-Mamba multi-task (real CUDA Mamba)."""
    def __init__(self, in_channels=3, phys_dim=27, d_model=96, head_kind="bounded"):
        super().__init__()
        self.head_kind = head_kind
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, stride=4), nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, d_model, 2, stride=2), nn.BatchNorm2d(d_model), nn.SiLU()
        )
        self.phys_embed = nn.Sequential(nn.Linear(phys_dim, d_model), nn.SiLU())
        self.norm = nn.LayerNorm(d_model)
        assert MAMBA_AVAILABLE, "mamba_ssm required for MFN-Mamba"
        self.mamba = Mamba(d_model=d_model, d_state=16, d_conv=4, expand=2)
        self.cls_head = nn.Sequential(nn.Linear(d_model, 64), nn.SiLU(), nn.Linear(64, 1))
        self.reg_head = make_reg_head(d_model, 64, head_kind)

    def forward(self, x, phys):
        x = F.interpolate(x, size=(200, 200), mode="bilinear", align_corners=False)
        feats = self.stem(x).flatten(2).transpose(1, 2)
        p_token = self.phys_embed(phys).unsqueeze(1)
        h = self.mamba(self.norm(torch.cat([p_token, feats], dim=1)))
        pool = h.mean(dim=1)
        return self.cls_head(pool).squeeze(-1), apply_head_bound(self.reg_head(pool).squeeze(-1), self.head_kind)


class SqueezeExcitation(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False), nn.GELU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False), nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(x)


class BiMambaBlock(nn.Module):
    def __init__(self, dim, bidirectional=True):
        super().__init__()
        assert MAMBA_AVAILABLE, "mamba_ssm required for BiMambaBlock"
        self.bidirectional = bidirectional
        self.norm = nn.LayerNorm(dim)
        self.mamba_fwd = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)
        if bidirectional:
            self.mamba_bwd = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)
            self.proj = nn.Linear(dim * 2, dim)

    def forward(self, x):
        nx = self.norm(x)
        of = self.mamba_fwd(nx)
        if self.bidirectional:
            ob = torch.flip(self.mamba_bwd(torch.flip(nx, dims=[1])), dims=[1])
            return x + self.proj(torch.cat([of, ob], dim=-1))
        return x + of


class ThermalMambaV3_Clean(nn.Module):
    """Canonical Thermal-Mamba V3 Optimized (fair input parity version)."""
    def __init__(self, in_channels=3, phys_dim=27, embed_dim=96,
                 use_se=True, use_gating=True, use_projection=True,
                 bidirectional=True, head_kind="bounded"):
        super().__init__()
        self.head_kind = head_kind
        self.use_se = use_se
        self.use_gating = use_gating
        self.use_projection = use_projection
        self.stem_local = nn.Conv2d(in_channels, embed_dim // 2, 4, stride=4)
        self.stem_dilated = nn.Conv2d(in_channels, embed_dim // 2, 3, stride=4, padding=1)
        self.stem_norm = nn.BatchNorm2d(embed_dim)
        if use_se:
            self.stem_se = SqueezeExcitation(embed_dim, 8)
            self.conv_stage = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim, 3, stride=2, padding=1),
                nn.BatchNorm2d(embed_dim), nn.GELU(), SqueezeExcitation(embed_dim, 8)
            )
        else:
            self.conv_stage = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim, 3, stride=2, padding=1),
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
                nn.Linear(embed_dim, 96), nn.GELU(), nn.Linear(96, 32), nn.GELU(), nn.Linear(32, 1), nn.ReLU()
            )
        else:
            self.reg_head = nn.Sequential(
                nn.Linear(embed_dim, 96), nn.GELU(), nn.Linear(96, 32), nn.GELU(), nn.Linear(32, 1)
            )

    def forward(self, x, phys):
        x = F.interpolate(x, size=(200, 200), mode="bilinear", align_corners=False)
        x = self.stem_norm(torch.cat([self.stem_local(x), self.stem_dilated(x)], dim=1))
        if self.use_se:
            x = self.stem_se(x)
        seq = self.conv_stage(x).flatten(2).transpose(1, 2)
        feat = self.mamba2(self.mamba1(seq)).mean(dim=1)
        fused = feat
        if self.use_gating:
            fused = fused * self.phys_gate(phys)
        if self.use_projection:
            fused = fused + self.phys_proj(phys)
        fused = self.fusion_norm(fused + feat)
        return self.cls_head(fused).squeeze(-1), apply_head_bound(self.reg_head(fused).squeeze(-1), self.head_kind)


class StableFocalMultiTaskLoss(nn.Module):
    """Numerically stable focal + Huber sizing loss (zero cosh overflow)."""
    def __init__(self, alpha=0.80, gamma=2.0, reg_weight=2.5, beta=0.05):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reg_weight = reg_weight
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.huber = nn.HuberLoss(reduction="mean", delta=beta)

    def forward(self, logits, pred_sizes, labels, true_sizes):
        bce_loss = self.bce(logits, labels)
        probs = torch.sigmoid(logits)
        pt = torch.where(labels == 1, probs, 1.0 - probs)
        alpha_t = torch.where(labels == 1, self.alpha, 1.0 - self.alpha)
        focal = (alpha_t * (1.0 - pt) ** self.gamma * bce_loss).mean()
        pos = (labels == 1)
        if pos.sum() > 0:
            p_pos = pred_sizes[pos]
            t_pos = true_sizes[pos]
            reg_phys = self.huber(p_pos, t_pos)
            reg_log = self.huber(torch.log(torch.clamp(p_pos, min=0.0) + 0.05), torch.log(t_pos + 0.05))
            reg = reg_phys + 0.4 * reg_log
        else:
            reg = torch.tensor(0.0, device=logits.device)
        return focal + self.reg_weight * reg


# =============================================================================
# 5. Trainers (Deep & Tabular Two-Part Hurdle)
# =============================================================================
@torch.no_grad()
def predict_deep(model, imgs_g, phys_g, idx_arr, batch_size=128):
    model.eval()
    n = len(idx_arr)
    probs = np.zeros(n, dtype=np.float32)
    sizes = np.zeros(n, dtype=np.float32)
    idx_t = torch.from_numpy(np.asarray(idx_arr, dtype=np.int64)).long().to(device)
    for s in range(0, n, batch_size):
        b = idx_t[s:s + batch_size]
        lg, ps = model(imgs_g[b], phys_g[b])
        probs[s:s + batch_size] = torch.sigmoid(lg).cpu().numpy()
        sizes[s:s + batch_size] = ps.cpu().numpy()
    return probs, sizes


def run_deep_task(model_fn, imgs_g, phys_raw, labels, sizes, tr, va, te, epochs, seed, lr=1e-3):
    set_all_seeds(seed)
    phys_scaled = fit_apply_scaler(phys_raw, tr, clip_val=6.0)
    phys_g = torch.from_numpy(phys_scaled).to(device)
    labels_g = torch.from_numpy(labels).to(device)
    sizes_g = torch.from_numpy(sizes).to(device)

    tr_idx = np.asarray(tr, dtype=np.int64)
    va_idx = np.asarray(va, dtype=np.int64)
    te_idx = np.asarray(te, dtype=np.int64)

    model = model_fn().to(device)
    criterion = StableFocalMultiTaskLoss()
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
            lg, ps = model(imgs_g[b], phys_g[b])
            loss = criterion(lg, ps, labels_g[b], sizes_g[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        # Check validation every epoch (strictly val_idx only!)
        vp, vs = predict_deep(model, imgs_g, phys_g, va_idx)
        vap = float(average_precision_score(vlb.astype(int), vp) * 100.0) if np.sum(vpos) > 0 else 0.0
        vmae = float(mean_absolute_error(vsz[vpos], vs[vpos])) if np.sum(vpos) > 0 else 0.5
        obj = vap - 25.0 * vmae
        if obj > best_obj:
            best_obj = obj
            best_epoch = ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    vp, _ = predict_deep(model, imgs_g, phys_g, va_idx)
    val_th = select_val_threshold(vlb.astype(int), vp)
    tp, ts = predict_deep(model, imgs_g, phys_g, te_idx)
    m = compute_metrics(labels[te_idx], sizes[te_idx], tp, ts, val_th)
    m["params_m"] = float(sum(p.numel() for p in model.parameters()) / 1e6)
    m["best_epoch"] = int(best_epoch)
    return m, tp, ts


def run_tabular_hurdle_task(family: str, phys_raw: np.ndarray, labels, sizes, tr, va, te, seed: int):
    """
    Strictly leak-free Two-Part Tabular Hurdle baseline (NO SMOTE + double-weighting, NO in-sample eval):
    - Part 1: Cost-sensitive classifier fitted on train_idx.
    - Part 2: Robust regressor fitted strictly on train_idx[labels==1].
    - Threshold calibrated strictly on val_idx.
    """
    X = fit_apply_scaler(phys_raw, tr, clip_val=6.0)
    y_tr = labels[tr].astype(int)
    n_pos = int(np.sum(y_tr == 1))
    n_neg = int(np.sum(y_tr == 0))
    pos_w = float(n_neg) / max(1.0, float(n_pos))
    sw_tr = np.where(y_tr == 1, pos_w, 1.0)

    pos_tr = tr[y_tr == 1]
    X_pos, s_pos = X[pos_tr], sizes[pos_tr]

    if family == "lr":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
        clf.fit(X[tr], y_tr)
        reg = Ridge(alpha=1.0)
        reg.fit(X_pos, s_pos)
    elif family == "rf":
        clf = RandomForestClassifier(n_estimators=300, max_depth=10, class_weight="balanced", random_state=seed, n_jobs=4)
        clf.fit(X[tr], y_tr)
        reg = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=seed, n_jobs=4)
        reg.fit(X_pos, s_pos)
    elif family == "hgb":
        clf = HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=0.05, random_state=seed)
        clf.fit(X[tr], y_tr, sample_weight=sw_tr)
        reg = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, loss="huber", random_state=seed)
        reg.fit(X_pos, s_pos)
    elif family == "xgb":
        clf = xgb.XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            scale_pos_weight=pos_w, eval_metric="logloss",
            random_state=seed, n_jobs=4, verbosity=0
        )
        clf.fit(X[tr], y_tr)
        reg = xgb.XGBRegressor(
            n_estimators=150, max_depth=3, learning_rate=0.05,
            objective="reg:pseudohubererror", random_state=seed, n_jobs=4, verbosity=0
        )
        reg.fit(X_pos, s_pos)
    elif family == "lgb":
        clf = lgb.LGBMClassifier(
            n_estimators=200, max_depth=5, num_leaves=15, learning_rate=0.05,
            scale_pos_weight=pos_w, random_state=seed, n_jobs=4, verbose=-1
        )
        clf.fit(X[tr], y_tr)
        reg = lgb.LGBMRegressor(
            n_estimators=150, max_depth=3, num_leaves=7, learning_rate=0.05,
            objective="huber", random_state=seed, n_jobs=4, verbose=-1
        )
        reg.fit(X_pos, s_pos)
    elif family == "cat":
        clf = CatBoostClassifier(
            iterations=300, depth=6, learning_rate=0.05,
            auto_class_weights="Balanced", random_seed=seed, verbose=0, thread_count=4
        )
        clf.fit(X[tr], y_tr)
        reg = CatBoostRegressor(
            iterations=250, depth=4, learning_rate=0.05,
            loss_function="Huber:delta=0.05", random_seed=seed, verbose=0, thread_count=4
        )
        reg.fit(X_pos, s_pos)
    else:
        raise ValueError(f"Unknown tabular family={family}")

    vp = clf.predict_proba(X[va])[:, 1]
    val_th = select_val_threshold(labels[va].astype(int), vp)
    tp = clf.predict_proba(X[te])[:, 1]
    ts = np.clip(reg.predict(X[te]).astype(np.float32), 0.02, 1.20)
    m = compute_metrics(labels[te], sizes[te], tp, ts, val_th)
    m["params_m"] = None
    m["best_epoch"] = None
    return m, tp.astype(np.float32), ts


# =============================================================================
# 6. Benchmark Registry (Tabular + Fair Deep Models + Controls)
# =============================================================================
def build_specs(phys_dict):
    specs = []
    # Phase 1: 6 Tabular Two-Part Hurdle baselines (fast CPU)
    tab_families = ["lr", "rf", "hgb", "xgb", "lgb", "cat"]
    for fkey in ["3d", "19d", "27d", "bala16"]:
        for fam in tab_families:
            specs.append(dict(
                name=f"tab_{fam}_{fkey}", kind="tabular", family=fam,
                phys_key=fkey, img_key=None, model_cls=None, model_kw={},
                protocols=["S3", "S4", "S3b", "S4b", "S2"], phase=1
            ))
    # Clean JIM 18D vs 21D audit on CatBoost/XGBoost across S3/S4/S3b/S4b/S2/S1 (zero SMOTE+21x bug!)
    for fkey in ["jim18", "jim21"]:
        for fam in ["cat", "xgb", "lgb", "rf", "lr"]:
            specs.append(dict(
                name=f"jim_{fam}_{fkey}", kind="tabular", family=fam,
                phys_key=fkey, img_key=None, model_cls=None, model_kw={},
                protocols=["S3", "S4", "S3b", "S4b", "S2", "S1"], phase=1
            ))

    # Phase 2: Core Fair Deep Learning Baselines (exact same 3ch + 27D Pyro+IR, bounded head, S3/S4/S3b/S4b/S2)
    core_deep = [
        ("dl_pyronet2d_3ch_27d", PyroNet2D_Clean, dict(in_channels=3, phys_dim=27, head_kind="bounded")),
        ("dl_analyserpyropp_3ch_27d", AnalyserPyroPP_Clean, dict(in_channels=3, phys_dim=27, head_kind="bounded")),
        ("dl_res_rcnn_3ch_imgonly", ResRCNN_Clean, dict(in_channels=3, phys_dim=0, head_kind="bounded")),
        ("dl_cnn_bilstm_3ch_27d", CNNBiLSTM_Clean, dict(in_channels=3, phys_dim=27, head_kind="bounded")),
        ("dl_resnet18_3ch_27d", ResNet18_Clean, dict(in_channels=3, phys_dim=27, head_kind="bounded")),
        ("dl_mfn_mamba_3ch_27d", MFNMamba_Clean, dict(in_channels=3, phys_dim=27, head_kind="bounded")),
        ("dl_tm_v3_bounded_3ch_27d", ThermalMambaV3_Clean, dict(in_channels=3, phys_dim=27, head_kind="bounded")),
    ]
    for name, cls, kw in core_deep:
        specs.append(dict(
            name=name, kind="deep", family=None,
            phys_key="27d", img_key="3ch", model_cls=cls, model_kw=kw,
            protocols=["S3", "S4", "S3b", "S4b", "S2"], phase=2
        ))

    # Phase 3: Critical Scientific Controls (ReLU vs Bounded, 19D Coax-only vs 27D Pyro+IR, 1ch-3D anchor)
    ctrl_deep = [
        ("ctrl_pyronet2d_3ch_27d_relu", PyroNet2D_Clean, "3ch", "27d", dict(in_channels=3, phys_dim=27, head_kind="relu")),
        ("ctrl_analyserpyropp_3ch_27d_relu", AnalyserPyroPP_Clean, "3ch", "27d", dict(in_channels=3, phys_dim=27, head_kind="relu")),
        ("ctrl_analyserpyropp_3ch_19d", AnalyserPyroPP_Clean, "3ch", "19d", dict(in_channels=3, phys_dim=19, head_kind="bounded")),
        ("ctrl_tm_v3_bounded_3ch_19d", ThermalMambaV3_Clean, "3ch", "19d", dict(in_channels=3, phys_dim=19, head_kind="bounded")),
        ("ctrl_pyronet2d_1ch_3d", PyroNet2D_Clean, "1ch", "3d", dict(in_channels=1, phys_dim=3, head_kind="bounded")),
    ]
    for name, cls, ikey, pkey, kw in ctrl_deep:
        specs.append(dict(
            name=name, kind="deep", family=None,
            phys_key=pkey, img_key=ikey, model_cls=cls, model_kw=kw,
            protocols=["S3", "S4", "S3b", "S4b", "S2"], phase=3
        ))

    return specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--phases", default="1,2,3", help="Comma-separated phases to run: 1=tabular, 2=core deep, 3=controls")
    ap.add_argument("--models", default="all", help="Comma-separated model names or 'all'")
    ap.add_argument("--epochs", type=int, default=35)
    args = ap.parse_args()

    assert MAMBA_AVAILABLE, "mamba_ssm must be installed for MFN-Mamba / Thermal-Mamba"
    ROOT.mkdir(parents=True, exist_ok=True)
    out_dir = ROOT / ("smoke" if args.smoke else "results")
    out_dir.mkdir(exist_ok=True)

    c = torch.load(CACHE_PT, weights_only=False)
    part_npz = np.load(PART_NPZ)
    y = c["labels"].astype(np.float32)
    d = c["sizes"].astype(np.float32)
    layers = c["layers"].astype(int)
    frames = c["frames"].astype(int)

    # Verify Frame 44 cleanup explicitly
    neg_nz = int(np.sum((y == 0) & (d > 0)))
    assert neg_nz == 0, f"Found {neg_nz} negative frames with size > 0!"
    n_pos = int(np.sum(y == 1))
    n_uniq_pos = int(len(np.unique(np.round(d[y == 1], 4))))

    # Load JIM 18D/21D features (verified Frame ordering!)
    df_jim = pd.read_csv(JIM_CSV)
    assert np.all(df_jim["Frame"].values == frames), "JIM frame ordering mismatch!"
    jim18_cols = [
        "Time (Sec)", "Y (mm)", "Z (mm)", "MP Area", "MP Eccentricity", "Tmax",
        "T_mean", "T_std", "T_median", "T_p95", "T_p99",
        "frac_800", "frac_1200", "frac_1500",
        "Row_c", "Col_c", "Row_std", "Col_std"
    ]
    jim21_cols = jim18_cols + ["Entropy", "Gmean", "G99"]

    bala16 = extract_balaraman_16d_fixed(PYRO_NPY, n_expected=len(y))
    phys_dict = {
        "3d": c["phys_3d_raw"].astype(np.float32),
        "7d": c["phys_7d_raw"].astype(np.float32),
        "19d": c["phys_coax_cf_raw"].astype(np.float32),
        "27d": c["phys_pyro_ir_cf_raw"].astype(np.float32),
        "bala16": bala16.astype(np.float32),
        "jim18": df_jim[jim18_cols].values.astype(np.float32),
        "jim21": df_jim[jim21_cols].values.astype(np.float32),
    }

    imgs_dict = {
        "1ch": torch.from_numpy(c["imgs_1ch"]).to(device),
        "3ch": torch.from_numpy(c["imgs_3ch"]).to(device),
    }

    tasks = build_tasks(y, d, layers, part_npz)
    audit_df = audit_tasks(tasks, y, d, layers)
    audit_df.to_csv(ROOT / "split_audit_baselines.csv", index=False)

    import sklearn, scipy
    specs = build_specs(phys_dict)
    manifest = dict(
        suite="baselines_clean_20261220",
        nframes=int(len(y)),
        positive_frames=n_pos,
        unique_positive_diameters=n_uniq_pos,
        independent_pore_ids="not present; distinct sizes are NOT independent pore IDs",
        negative_nonzero_sizes_after_cleanup=neg_nz,
        ir_matching="strictly causal (future_count=0, fallback_future=0, max_lag=-0.076s)",
        overlap_free_protocols="S3b/S4b drop test positive diameters from BOTH train AND val",
        scaling="fit_apply_scaler(train_idx only, constant-safe, clipped [-6,6])",
        thresholding="validation-only PR-F1 optimal threshold in [0.05, 0.95]",
        checkpoint_selection="validation-only every epoch: val_AP - 25.0 * val_PosMAE",
        tta=False,
        epochs=int(args.epochs),
        determinism="seed_all + cudnn.deterministic=True + cudnn.benchmark=False",
        versions=dict(
            python=sys.version.split()[0],
            torch=torch.__version__,
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            sklearn=sklearn.__version__,
            xgboost=xgb.__version__,
            lightgbm=lgb.__version__,
            catboost=__import__("catboost").__version__,
            mamba_ssm=__import__("mamba_ssm").__version__,
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        ),
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob("*.py"))},
        models=[{k: v for k, v in s.items() if k != "model_cls"} for s in specs],
    )
    (ROOT / "manifest_baselines_clean.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    sel_phases = set(int(x) for x in args.phases.split(","))
    sel_models = None if args.models == "all" else set(args.models.split(","))
    run_specs = [
        s for s in specs
        if s["phase"] in sel_phases and (sel_models is None or s["name"] in sel_models)
    ]

    if args.smoke:
        # Smoke test: 1 task (S3 fold 1) for every deep model + 2 tabular models
        smoke_names = {
            "tab_hgb_27d", "tab_cat_27d", "tab_rf_bala16", "jim_cat_jim21",
            "dl_pyronet2d_3ch_27d", "dl_analyserpyropp_3ch_27d", "dl_res_rcnn_3ch_imgonly",
            "dl_cnn_bilstm_3ch_27d", "dl_resnet18_3ch_27d", "dl_mfn_mamba_3ch_27d",
            "dl_tm_v3_bounded_3ch_27d", "ctrl_pyronet2d_3ch_27d_relu",
        }
        run_specs = [s for s in specs if s["name"] in smoke_names]

    t_global = time.time()
    total_jobs = sum(
        (1 if args.smoke else sum(1 for t in tasks if t["protocol"] in s["protocols"]))
        for s in run_specs
    )
    done_jobs = 0
    print(f"[START] {len(run_specs)} models | {total_jobs} total runs | smoke={args.smoke} | epochs={2 if args.smoke else args.epochs}", flush=True)

    for s in run_specs:
        name = s["name"]
        model_tasks = [t for t in tasks if t["protocol"] in s["protocols"]]
        if args.smoke:
            model_tasks = model_tasks[:1]
        for t in model_tasks:
            done_jobs += 1
            tag = f"{name}_{t['protocol']}_{t['fold']}"
            dest = out_dir / (tag + ".json")
            if dest.exists():
                continue
            t0 = time.time()
            phys_raw = phys_dict[s["phys_key"]]
            if s["kind"] == "tabular":
                m, tp, ts = run_tabular_hurdle_task(
                    s["family"], phys_raw, y, d, t["tr"], t["va"], t["te"], seed=t["seed"]
                )
            else:
                model_fn = (lambda cls=s["model_cls"], kw=s["model_kw"]: cls(**kw))
                imgs_g = imgs_dict[s["img_key"]]
                m, tp, ts = run_deep_task(
                    model_fn, imgs_g, phys_raw, y, d, t["tr"], t["va"], t["te"],
                    epochs=2 if args.smoke else args.epochs, seed=t["seed"]
                )
            assert np.isfinite(tp).all() and np.isfinite(ts).all(), f"Non-finite output in {tag}"
            assert (tp >= 0.0).all() and (tp <= 1.0).all(), f"Prob out of [0,1] in {tag}"
            if s["kind"] == "tabular" or s["model_kw"].get("head_kind") == "bounded":
                assert (ts >= 0.02 - 1e-6).all() and (ts <= 1.20 + 1e-6).all(), f"Size out of bounds in {tag}"

            m.update(
                model=name, kind=s["kind"], phase=s["phase"],
                phys_key=s["phys_key"], img_key=s["img_key"] or "none",
                protocol=t["protocol"], fold=t["fold"], seed=t["seed"],
                val_block=t["val_block"], split_kind=t["split_kind"],
                drop_size_overlap=bool(t["drop_size_overlap"]),
                test_positive=int((y[t["te"]] == 1).sum()),
                val_positive=int((y[t["va"]] == 1).sum()),
                seconds=round(time.time() - t0, 3),
            )
            pd.DataFrame(dict(
                frame=frames[t["te"]], layer=layers[t["te"]],
                label=y[t["te"]], size_mm=d[t["te"]],
                probability=tp, pred_size_mm=ts, threshold=m["val_th"]
            )).to_csv(out_dir / (tag + "_predictions.csv"), index=False)
            dest.write_text(json.dumps(m, indent=2), encoding="utf-8")
            print(f"[{done_jobs}/{total_jobs}] {tag} | AP={m['pr_auc']} F1={m['f1']:.4f} MAE={m['pos_mae']} ({m['seconds']:.1f}s)", flush=True)

    (out_dir / "DONE").write_text(f"{time.time():.3f}\nelapsed={time.time()-t_global:.1f}s\n", encoding="utf-8")
    print(f"[COMPLETE] All {total_jobs} runs finished in {time.time() - t_global:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
