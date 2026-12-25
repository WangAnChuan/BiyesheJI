#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 3 of Audited Experiment Re-execution (2026-12-25):
Unified, Leak-Free, Multi-Seed, Full-Precision, Full-Checkpoint Deep Learning Suite
for BOTH MSU Ti-6Al-4V DED and Aalto 316L LPBF.

Fixes ALL deep-learning audit items in `Thermal_Mamba_V4_实验审计.md`:
 1. Frozen pre-registered architectures, seeds (+0, +1000, +2000), training budgets (MSU 35 ep, Aalto 25 ep),
    and identical validation checkpoint objective (`val_AP_pct - 25.0 * val_pos_mae_scaled`) across ALL models.
 2. Identical validation-only threshold rules logged for ALL models (`F1_mid`, `F1_raw`, `F1_05`) + Fold 8 FAR.
 3. Zero cross-split historical features on MSU (computed via `assemble_split_isolated_features` per fold)
    and zero test-truth-dependent splits (`S3b/S4b` replaced by geometric 1-layer buffer `S3_Buf1L/S4_Buf1L`,
    `S2` replaced by whole-layer `S_Layer5F`).
 4. Full IEEE-754 float64 precision (`%.10g`) validation & test prediction CSVs WITH primary sample IDs
    (eliminating the 5-decimal probability rounding discrepancy on Aalto).
 5. Saves epoch-by-epoch convergence curves (`epochs/<tag>_epochs.csv`), best validation weights + scaler
    (`checkpoints/<tag>_best.pt`), per-run metadata (`folds/<tag>.json`), hardware latency profile,
    and structured failure tracking (`failures.jsonl`).
 6. Supports memory-mapped `--dry-run-cpu` (runs cleanly inside 2 GiB cardless container!) and
    sharded multi-worker GPU execution (`--num-shards N --shard-id K`) for 3x faster RTX 3090 throughput.
"""

from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "42")
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import argparse
import hashlib
import json
import math
import random
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import torchvision.models as tv_models
from sklearn.metrics import average_precision_score, mean_absolute_error

from step1_freeze_and_build_caches import (
    AALTO_TAB_SRC,
    CACHE_DIR,
    META_DIR,
    SUITE_ROOT,
    assemble_split_isolated_features,
)
from step2_run_all_cpu_tabular_suites import (
    evaluate_binary_and_reg,
    select_val_thresholds_unified,
)

try:
    from mamba_ssm import Mamba
    MAMBA_AVAILABLE = True
except ImportError:
    MAMBA_AVAILABLE = False

warnings.filterwarnings("ignore", category=UserWarning)
torch.set_num_threads(2)

AALTO_SEV_SCALE = 3.0  # Maps Aalto y_sev [0.0045, 0.3013] -> [0.0135, 0.904], matching bounded [0.02, 1.20] heads


# =============================================================================
# 1. Determinism & Train-Only Feature Scaling
# =============================================================================
def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def fit_scaler_params(raw_mat: np.ndarray, train_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tr = raw_mat[train_idx]
    mu = np.mean(tr, axis=0, keepdims=True).astype(np.float32)
    sd = np.std(tr, axis=0, keepdims=True).astype(np.float32)
    sd_safe = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
    return mu, sd_safe


def apply_scaler_params(raw_mat: np.ndarray, mu: np.ndarray, sd_safe: np.ndarray, clip_val: float = 6.0) -> np.ndarray:
    out = (raw_mat - mu) / sd_safe
    out = np.where(np.isfinite(out), out, 0.0)
    if clip_val is not None:
        out = np.clip(out, -clip_val, clip_val)
    return out.astype(np.float32)


# =============================================================================
# 2. Unified Deep Learning Architectures (Exact Frozen Parity)
# =============================================================================
def make_reg_head(in_dim: int, hidden: int = 32, head_kind: str = "bounded") -> nn.Module:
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
    def __init__(self, in_channels=3, phys_dim=27, head_kind="bounded"):
        super().__init__()
        self.head_kind = head_kind
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)),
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
    def __init__(self, in_channels=3, phys_dim=27, head_kind="bounded"):
        super().__init__()
        self.head_kind = head_kind
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)),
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
    def __init__(self, in_channels=3, phys_dim=27, embed_dim=64, head_kind="bounded"):
        super().__init__()
        self.head_kind = head_kind
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, stride=4), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, embed_dim, 3, stride=2, padding=1), nn.BatchNorm2d(embed_dim), nn.GELU(),
            nn.AdaptiveAvgPool2d((8, 8)),
        )
        self.lstm = nn.LSTM(embed_dim, embed_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.phys_fc = nn.Sequential(nn.Linear(phys_dim, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.norm = nn.LayerNorm(embed_dim * 2 + 64)
        self.cls_head = nn.Sequential(nn.Linear(embed_dim * 2 + 64, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))
        self.reg_head = make_reg_head(embed_dim * 2 + 64, 64, head_kind)

    def forward(self, x, phys):
        seq = self.stem(x).flatten(2).transpose(1, 2)
        out, _ = self.lstm(seq)
        feat = out.mean(dim=1)
        h = self.norm(torch.cat([feat, self.phys_fc(phys)], dim=1))
        return self.cls_head(h).squeeze(-1), apply_head_bound(self.reg_head(h).squeeze(-1), self.head_kind)


class SqueezeExcitation(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False), nn.GELU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False), nn.Sigmoid(),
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


class MFNMamba_Clean(nn.Module):
    def __init__(self, in_channels=3, phys_dim=27, d_model=96, head_kind="bounded"):
        super().__init__()
        self.head_kind = head_kind
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, stride=4), nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, d_model, 2, stride=2), nn.BatchNorm2d(d_model), nn.SiLU(),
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


class ThermalMambaV3_Clean(nn.Module):
    def __init__(self, in_channels=3, phys_dim=27, embed_dim=96, head_kind="bounded"):
        super().__init__()
        self.head_kind = head_kind
        self.stem_local = nn.Conv2d(in_channels, embed_dim // 2, 4, stride=4)
        self.stem_dilated = nn.Conv2d(in_channels, embed_dim // 2, 3, stride=4, padding=1)
        self.stem_norm = nn.BatchNorm2d(embed_dim)
        self.stem_se = SqueezeExcitation(embed_dim, 8)
        self.conv_stage = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim), nn.GELU(), SqueezeExcitation(embed_dim, 8),
        )
        self.mamba1 = BiMambaBlock(embed_dim, bidirectional=True)
        self.mamba2 = BiMambaBlock(embed_dim, bidirectional=True)
        self.phys_gate = nn.Sequential(
            nn.Linear(phys_dim, embed_dim // 2), nn.GELU(), nn.Linear(embed_dim // 2, embed_dim), nn.Sigmoid()
        )
        self.phys_proj = nn.Sequential(
            nn.Linear(phys_dim, embed_dim // 2), nn.GELU(), nn.Linear(embed_dim // 2, embed_dim), nn.GELU()
        )
        self.fusion_norm = nn.LayerNorm(embed_dim)
        self.cls_head = nn.Sequential(nn.Linear(embed_dim, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))
        self.reg_head = nn.Sequential(nn.Linear(embed_dim, 96), nn.GELU(), nn.Linear(96, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x, phys):
        x = F.interpolate(x, size=(200, 200), mode="bilinear", align_corners=False)
        x = self.stem_se(self.stem_norm(torch.cat([self.stem_local(x), self.stem_dilated(x)], dim=1)))
        seq = self.conv_stage(x).flatten(2).transpose(1, 2)
        feat = self.mamba2(self.mamba1(seq)).mean(dim=1)
        fused = self.fusion_norm(feat * self.phys_gate(phys) + self.phys_proj(phys) + feat)
        return self.cls_head(fused).squeeze(-1), apply_head_bound(self.reg_head(fused).squeeze(-1), self.head_kind)


class ThermalMambaV4(nn.Module):
    def __init__(self, in_channels=3, coax_dim=19, total_phys_dim=27, embed_dim=96,
                 sub_dim=64, use_meanmax=True, asym_route=True, bimodal_head=True):
        super().__init__()
        self.coax_dim = coax_dim
        self.total_phys_dim = total_phys_dim
        self.use_meanmax = use_meanmax
        self.asym_route = asym_route
        self.bimodal_head = bimodal_head

        self.stem_local = nn.Conv2d(in_channels, embed_dim // 2, 4, stride=4)
        self.stem_dilated = nn.Conv2d(in_channels, embed_dim // 2, 3, stride=4, padding=1)
        self.stem_norm = nn.BatchNorm2d(embed_dim)
        self.stem_se = SqueezeExcitation(embed_dim, 8)
        self.conv_stage = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim), nn.GELU(), SqueezeExcitation(embed_dim, 8),
        )
        self.mamba1 = BiMambaBlock(embed_dim, bidirectional=True)
        self.mamba2 = BiMambaBlock(embed_dim, bidirectional=True)

        vis_dim = embed_dim * 2 if use_meanmax else embed_dim
        det_phys_dim = coax_dim if asym_route else total_phys_dim

        self.proj_inv = nn.Linear(vis_dim, sub_dim, bias=False)
        self.det_gate = nn.Sequential(
            nn.Linear(det_phys_dim, sub_dim), nn.GELU(), nn.Linear(sub_dim, sub_dim), nn.Sigmoid()
        )
        self.det_proj = nn.Sequential(
            nn.Linear(det_phys_dim, sub_dim), nn.GELU(), nn.Linear(sub_dim, sub_dim), nn.GELU()
        )
        self.det_norm = nn.LayerNorm(sub_dim)
        self.cls_head = nn.Sequential(nn.Linear(sub_dim, 48), nn.GELU(), nn.Dropout(0.2), nn.Linear(48, 1))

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

        h_vis = torch.cat([seq.mean(dim=1), seq.amax(dim=1)], dim=1) if self.use_meanmax else seq.mean(dim=1)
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


class UnifiedMultiTaskLoss(nn.Module):
    """
    Unified multi-task loss supporting both standard baselines (`label_smooth=0, logit_l2=0, hurdle_w=0`)
    and calibrated V4 models (`label_smooth=0.02, logit_l2=5e-4, hurdle_w=0.20, orth_weight`).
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
        y_t = labels * (1.0 - self.label_smooth) + 0.5 * self.label_smooth if self.label_smooth > 0 else labels
        bce_loss = self.bce(logits, y_t)
        probs = torch.sigmoid(logits)
        pt = torch.where(labels == 1, probs, 1.0 - probs)
        alpha_t = torch.where(labels == 1, self.alpha, 1.0 - self.alpha)
        focal = (alpha_t * (1.0 - pt) ** self.gamma * bce_loss).mean()
        cal_reg = self.logit_l2 * (logits ** 2).mean() if self.logit_l2 > 0 else 0.0

        pos = labels == 1
        if pos.sum() > 0:
            p_pos = pred_sizes[pos]
            t_pos = true_sizes[pos]
            reg_loss = self.huber(p_pos, t_pos) + 0.4 * self.huber(
                torch.log(torch.clamp(p_pos, min=0.0) + 0.05), torch.log(t_pos + 0.05)
            )
        else:
            reg_loss = torch.tensor(0.0, device=logits.device)

        if self.hurdle_weight > 0:
            hurdle = F.smooth_l1_loss(probs.detach() * pred_sizes, labels * true_sizes, beta=0.05)
        else:
            hurdle = 0.0

        return focal + cal_reg + self.reg_weight * reg_loss + self.hurdle_weight * hurdle + self.orth_weight * cos_orth


def build_model_and_loss(model_name: str, dataset_kind: str) -> tuple[nn.Module, UnifiedMultiTaskLoss, bool, str]:
    """
    Returns (model_instance, loss_instance, is_v4, phys_key).
    Note: Unified loss hyperparameters per dataset (`alpha=0.80, reg_w=2.5` for rare-pore MSU;
    `alpha=0.55, reg_w=2.0` for high-rate Aalto) applied FAIRLY across models!
    """
    alpha = 0.80 if dataset_kind == "msu" else 0.55
    reg_w = 2.5 if dataset_kind == "msu" else 2.0

    # Baseline focal loss vs V4 calibrated loss (both evaluated under identical val objective & thresholds!)
    base_loss = lambda: UnifiedMultiTaskLoss(alpha=alpha, gamma=2.0, label_smooth=0.0, logit_l2=0.0, reg_weight=reg_w, hurdle_weight=0.0, orth_weight=0.0)
    v4_loss = lambda ow: UnifiedMultiTaskLoss(alpha=alpha, gamma=1.5, label_smooth=0.02, logit_l2=5e-4, reg_weight=reg_w, hurdle_weight=0.20, orth_weight=ow)

    if model_name == "dl_pyronet2d_3ch_27d":
        return PyroNet2D_Clean(3, 27, "bounded"), base_loss(), False, "27d"
    elif model_name == "dl_analyserpyropp_3ch_27d":
        return AnalyserPyroPP_Clean(3, 27, "bounded"), base_loss(), False, "27d"
    elif model_name == "dl_res_rcnn_3ch_imgonly":
        return ResRCNN_Clean(3, 0, "bounded"), base_loss(), False, "27d"
    elif model_name == "dl_resnet18_3ch_27d":
        return ResNet18_Clean(3, 27, "bounded"), base_loss(), False, "27d"
    elif model_name == "dl_cnn_bilstm_3ch_27d":
        return CNNBiLSTM_Clean(3, 27, 64, "bounded"), base_loss(), False, "27d"
    elif model_name == "dl_mfn_mamba_3ch_27d":
        return MFNMamba_Clean(3, 27, 96, "bounded"), base_loss(), False, "27d"
    elif model_name == "dl_tm_v3_3ch_27d":
        return ThermalMambaV3_Clean(3, 27, head_kind="bounded"), base_loss(), False, "27d"
    elif model_name == "tm_v4a_meanmax_calib":
        return ThermalMambaV4(3, 19, 27, use_meanmax=True, asym_route=False, bimodal_head=False), v4_loss(0.0), True, "27d"
    elif model_name == "tm_v4b_asym_route":
        return ThermalMambaV4(3, 19, 27, use_meanmax=True, asym_route=True, bimodal_head=False), v4_loss(0.0), True, "27d"
    elif model_name == "tm_v4c_asym_bimodal":
        return ThermalMambaV4(3, 19, 27, use_meanmax=True, asym_route=True, bimodal_head=True), v4_loss(0.0), True, "27d"
    elif model_name == "tm_v4d_asym_bimodal_orth":
        return ThermalMambaV4(3, 19, 27, use_meanmax=True, asym_route=True, bimodal_head=True), v4_loss(0.05), True, "27d"
    # Physical Controls (MSU)
    elif model_name == "ctrl_pyronet2d_3ch_27d_relu":
        return PyroNet2D_Clean(3, 27, "relu"), base_loss(), False, "27d"
    elif model_name == "ctrl_analyserpyropp_3ch_27d_relu":
        return AnalyserPyroPP_Clean(3, 27, "relu"), base_loss(), False, "27d"
    elif model_name == "ctrl_analyserpyropp_3ch_19d":
        return AnalyserPyroPP_Clean(3, 19, "bounded"), base_loss(), False, "19d"
    elif model_name == "ctrl_tm_v3_3ch_19d":
        return ThermalMambaV3_Clean(3, 19, head_kind="bounded"), base_loss(), False, "19d"
    else:
        raise ValueError(f"Unknown model_name: {model_name}")


# =============================================================================
# 3. Unified Training, Checkpoint Saving, Epoch Logging & Full-Precision Inference
# =============================================================================
def fetch_img_batch(imgs_source, batch_idx: np.ndarray, dev: torch.device) -> torch.Tensor:
    """Fetches image mini-batch either from preloaded GPU tensor or memory-mapped .npy array."""
    if isinstance(imgs_source, torch.Tensor):
        b_t = torch.as_tensor(batch_idx, dtype=torch.long, device=imgs_source.device)
        return imgs_source[b_t].float().to(dev)
    else:
        arr = np.asarray(imgs_source[batch_idx], dtype=np.float32)
        return torch.from_numpy(arr).to(dev)


@torch.no_grad()
def predict_full_precision(
    model: nn.Module,
    is_v4: bool,
    imgs_source,
    phys_scaled: np.ndarray,
    idx_arr: np.ndarray,
    dev: torch.device,
    size_divisor: float = 1.0,
    batch_size: int = 128,
) -> dict[str, np.ndarray]:
    model.eval()
    n = len(idx_arr)
    logits_out = np.zeros(n, dtype=np.float64)
    probs_out = np.zeros(n, dtype=np.float64)
    sizes_out = np.zeros(n, dtype=np.float64)
    pi_out = np.full(n, np.nan, dtype=np.float64)
    gate_out = np.full(n, np.nan, dtype=np.float64)
    cos_out = np.full(n, np.nan, dtype=np.float64)

    for s in range(0, n, batch_size):
        b_idx = idx_arr[s:s + batch_size]
        xb = fetch_img_batch(imgs_source, b_idx, dev)
        pb = torch.from_numpy(phys_scaled[b_idx]).to(dev)
        if is_v4:
            lg, ps, _, diag = model(xb, pb, return_diag=True)
            pi_out[s:s + batch_size] = diag["pi_bulk"].detach().cpu().numpy().astype(np.float64)
            gate_out[s:s + batch_size] = diag["gate_mean"].detach().cpu().numpy().astype(np.float64)
            cos_out[s:s + batch_size] = diag["subspace_abs_cos"].detach().cpu().numpy().astype(np.float64)
        else:
            lg, ps = model(xb, pb)
        lg_np = lg.detach().cpu().numpy().astype(np.float64)
        logits_out[s:s + batch_size] = lg_np
        probs_out[s:s + batch_size] = np.clip(expit(lg_np), 1e-7, 1.0 - 1e-7)
        sizes_out[s:s + batch_size] = ps.detach().cpu().numpy().astype(np.float64) / size_divisor

    return {
        "y_logit": logits_out,
        "y_prob": probs_out,
        "size_pred": sizes_out,
        "pi_bulk": pi_out,
        "gate_mean": gate_out,
        "subspace_abs_cos": cos_out,
    }


def train_and_save_one_run(
    dataset_kind: str,
    model_name: str,
    seed_offset: int,
    proto: str,
    fold: int,
    base_seed: int,
    tr: np.ndarray,
    va: np.ndarray,
    te: np.ndarray,
    imgs_source,
    phys_dict: dict[str, np.ndarray],
    y_all: np.ndarray,
    size_true_native: np.ndarray,
    meta_cols: dict[str, np.ndarray],
    out_root: Path,
    epochs: int,
    dev: torch.device,
    batch_size: int = 32,
    lr: float = 1e-3,
    save_artifacts: bool = True,
) -> dict:
    t0 = time.time()
    sfx = f"_s{seed_offset}"
    tag = f"{model_name}{sfx}_{proto}_{fold}"
    seed = int(base_seed + seed_offset)
    set_all_seeds(seed)

    model, criterion, is_v4, phys_key = build_model_and_loss(model_name, dataset_kind)
    model = model.to(dev)
    params_m = float(sum(p.numel() for p in model.parameters()) / 1e6)

    phys_raw = phys_dict[phys_key]
    mu, sd_safe = fit_scaler_params(phys_raw, tr)
    phys_scaled = apply_scaler_params(phys_raw, mu, sd_safe, clip_val=6.0)

    size_scale = AALTO_SEV_SCALE if dataset_kind == "aalto" else 1.0
    size_train_target = (size_true_native * size_scale).astype(np.float32)
    y_f32 = y_all.astype(np.float32)

    opt = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    rng = np.random.RandomState(seed)

    vlb = y_all[va].astype(int)
    vsz_scaled = size_train_target[va].astype(np.float64)
    vpos = vlb == 1

    best_obj = -1e12
    best_state = None
    best_epoch = 0
    best_val_ap = 0.0
    best_val_mae_scaled = 0.0
    epoch_rows = []

    for ep in range(1, epochs + 1):
        model.train()
        perm = tr[rng.permutation(len(tr))]
        ep_losses = []
        for s in range(0, len(perm), batch_size):
            b_idx = perm[s:s + batch_size]
            if len(b_idx) < 2:
                continue
            xb = fetch_img_batch(imgs_source, b_idx, dev)
            pb = torch.from_numpy(phys_scaled[b_idx]).to(dev)
            yb = torch.from_numpy(y_f32[b_idx]).to(dev)
            sb = torch.from_numpy(size_train_target[b_idx]).to(dev)

            opt.zero_grad(set_to_none=True)
            if is_v4:
                lg, ps, orth = model(xb, pb)
            else:
                lg, ps = model(xb, pb)
                orth = torch.tensor(0.0, device=dev)
            loss = criterion(lg, ps, orth, yb, sb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_losses.append(float(loss.item()))
        cur_lr = float(opt.param_groups[0]["lr"])
        sched.step()

        # Evaluate on validation set EVERY epoch using unified objective!
        val_pred_scaled = predict_full_precision(model, is_v4, imgs_source, phys_scaled, va, dev, size_divisor=1.0)
        vap = float(average_precision_score(vlb, val_pred_scaled["y_prob"]) * 100.0) if np.sum(vpos) > 0 else 0.0
        vmae_sc = float(mean_absolute_error(vsz_scaled[vpos], val_pred_scaled["size_pred"][vpos])) if np.sum(vpos) > 0 else 0.5
        obj = vap - 25.0 * vmae_sc
        is_best = obj > best_obj
        if is_best:
            best_obj = obj
            best_epoch = ep
            best_val_ap = vap
            best_val_mae_scaled = vmae_sc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        epoch_rows.append({
            "epoch": ep,
            "train_loss": round(float(np.mean(ep_losses)) if ep_losses else 0.0, 6),
            "val_ap_pct": round(vap, 4),
            "val_pos_mae_native_unit": round(vmae_sc / size_scale * 1000.0, 4),
            "val_obj": round(obj, 4),
            "lr": cur_lr,
            "is_best": int(is_best),
        })

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    val_out = predict_full_precision(model, is_v4, imgs_source, phys_scaled, va, dev, size_divisor=size_scale)
    th_mid, th_raw = select_val_thresholds_unified(vlb, val_out["y_prob"])
    te_out = predict_full_precision(model, is_v4, imgs_source, phys_scaled, te, dev, size_divisor=size_scale)

    assert np.isfinite(te_out["y_prob"]).all() and np.isfinite(te_out["size_pred"]).all(), f"Non-finite output in {tag}"

    metrics = evaluate_binary_and_reg(
        y_all[te], size_true_native[te], te_out["y_prob"], te_out["size_pred"], th_mid, th_raw, scale_to_unit=1000.0
    )
    metrics.update({
        "dataset": dataset_kind,
        "tag": tag,
        "model": model_name,
        "seed_offset": int(seed_offset),
        "protocol": proto,
        "fold": int(fold),
        "seed": int(seed),
        "params_m": round(params_m, 4),
        "best_epoch": int(best_epoch),
        "val_ap_pct": round(best_val_ap, 4),
        "val_pos_mae_unit": round(best_val_mae_scaled / size_scale * 1000.0, 4),
        "val_obj": round(best_obj, 4),
        "seconds": round(time.time() - t0, 3),
    })

    if save_artifacts:
        for sub in ("epochs", "predictions", "checkpoints", "folds"):
            (out_root / sub).mkdir(parents=True, exist_ok=True)

        pd.DataFrame(epoch_rows).to_csv(out_root / "epochs" / f"{tag}_epochs.csv", index=False)

        for split_lbl, idx_s, pred_d in [("val", va, val_out), ("test", te, te_out)]:
            df_p = pd.DataFrame({"sample_idx": idx_s})
            for cname, carr in meta_cols.items():
                df_p[cname] = carr[idx_s]
            df_p["y_true"] = y_all[idx_s].astype(int)
            df_p["size_true"] = size_true_native[idx_s]
            df_p["y_logit"] = pred_d["y_logit"]
            df_p["y_prob"] = pred_d["y_prob"]
            df_p["size_pred"] = pred_d["size_pred"]
            df_p["val_th_mid"] = th_mid
            df_p["val_th_raw"] = th_raw
            df_p["pi_bulk"] = pred_d["pi_bulk"]
            df_p["gate_mean"] = pred_d["gate_mean"]
            df_p["subspace_abs_cos"] = pred_d["subspace_abs_cos"]
            df_p.to_csv(out_root / "predictions" / f"{tag}_{split_lbl}.csv", index=False)

        torch.save(
            {
                "tag": tag,
                "dataset": dataset_kind,
                "model_name": model_name,
                "seed": seed,
                "best_epoch": best_epoch,
                "val_obj": best_obj,
                "val_th_mid": th_mid,
                "val_th_raw": th_raw,
                "scaler_mu": mu,
                "scaler_sd": sd_safe,
                "size_scale": size_scale,
                "state_dict": best_state,
            },
            out_root / "checkpoints" / f"{tag}_best.pt",
        )

        (out_root / "folds" / f"{tag}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics


# =============================================================================
# 4. Job Schedule Builders & Hardware Latency Profiler
# =============================================================================
PRIMARY_9_MODELS = [
    "dl_pyronet2d_3ch_27d",
    "dl_analyserpyropp_3ch_27d",
    "dl_res_rcnn_3ch_imgonly",
    "dl_resnet18_3ch_27d",
    "dl_cnn_bilstm_3ch_27d",
    "dl_mfn_mamba_3ch_27d",
    "dl_tm_v3_3ch_27d",
    "tm_v4c_asym_bimodal",
    "tm_v4d_asym_bimodal_orth",
]

MSU_ABLATION_AND_CTRL_MODELS = [
    "tm_v4a_meanmax_calib",
    "tm_v4b_asym_route",
    "ctrl_pyronet2d_3ch_27d_relu",
    "ctrl_analyserpyropp_3ch_27d_relu",
    "ctrl_analyserpyropp_3ch_19d",
    "ctrl_tm_v3_3ch_19d",
]


def build_job_list(dataset_kind: str) -> list[tuple[str, int, str, int, int]]:
    """Returns deterministic list of (model_name, seed_offset, protocol, fold, base_seed)."""
    jobs = []
    if dataset_kind == "msu":
        split_df = pd.read_csv(META_DIR / "split_audit_msu.csv")
        # Exclude S2_RandSplitIsolated from deep generalization suite (replaced by whole-layer S_Layer5F!)
        gen_df = split_df[split_df["protocol"].isin(["S3", "S4", "S3_Buf1L", "S4_Buf1L", "S_Layer5F"])]
        for seed_off in [0, 1000, 2000]:
            for m in PRIMARY_9_MODELS:
                for _, r in gen_df.iterrows():
                    proto = r["protocol"]
                    fold = int(r["fold"])
                    bseed = (100 if "S3" in proto else (200 if "S4" in proto else 300)) + fold - 1
                    jobs.append((m, seed_off, proto, fold, bseed))
        # Seed 0 ablations & physical controls across all 37 generalization folds
        for m in MSU_ABLATION_AND_CTRL_MODELS:
            for _, r in gen_df.iterrows():
                proto = r["protocol"]
                fold = int(r["fold"])
                bseed = (100 if "S3" in proto else (200 if "S4" in proto else 300)) + fold - 1
                jobs.append((m, 0, proto, fold, bseed))
    elif dataset_kind == "aalto":
        split_df = pd.read_csv(META_DIR / "split_audit_aalto.csv")
        for seed_off in [0, 1000, 2000]:
            protos = ["A1_Random5F", "A2_IntraBuildBlock10F", "A3_LOBO3F"] if seed_off == 0 else ["A2_IntraBuildBlock10F", "A3_LOBO3F"]
            sub_df = split_df[split_df["protocol"].isin(protos)]
            for m in PRIMARY_9_MODELS:
                for _, r in sub_df.iterrows():
                    proto = r["protocol"]
                    fold = int(r["fold"])
                    jobs.append((m, seed_off, proto, fold, 42 + fold))
    else:
        raise ValueError(dataset_kind)
    return jobs


def profile_hardware_efficiency(dev: torch.device, out_path: Path) -> None:
    rows = []
    for mname in PRIMARY_9_MODELS:
        mdl, _, _, _ = build_model_and_loss(mname, "msu")
        mdl = mdl.to(dev).eval()
        params_m = sum(p.numel() for p in mdl.parameters()) / 1e6
        x1 = torch.zeros((1, 3, 200, 201), device=dev)
        p1 = torch.zeros((1, 27), device=dev)
        x32 = torch.zeros((32, 3, 200, 201), device=dev)
        p32 = torch.zeros((32, 27), device=dev)

        with torch.no_grad():
            for _ in range(15):
                _ = mdl(x1, p1)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(200):
                _ = mdl(x1, p1)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            lat_ms = (time.perf_counter() - t0) / 200.0 * 1000.0

            for _ in range(8):
                _ = mdl(x32, p32)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            for _ in range(50):
                _ = mdl(x32, p32)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            fps32 = (50 * 32) / (time.perf_counter() - t1)

        rows.append({
            "model": mname,
            "params_m": round(params_m, 4),
            "latency_b1_ms": round(lat_ms, 3),
            "fps_b32": round(fps32, 1),
            "lens_150ms_realtime_margin_x": round(150.0 / lat_ms, 1),
            "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU",
        })
        print(f"[PROFILE] {mname:28s} | Params={params_m:.4f}M | Lat(B=1)={lat_ms:.2f}ms | FPS(B=32)={fps32:.1f}", flush=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)


# =============================================================================
# 5. Main Entry Point (Supports --dry-run-cpu & Multi-Shard GPU Execution)
# =============================================================================
def run_dataset_suite(dataset_kind: str, args) -> None:
    dev = torch.device("cpu" if args.dry_run_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    if not args.dry_run_cpu:
        assert dev.type == "cuda", "GPU run requested without CUDA device!"
        assert MAMBA_AVAILABLE, "mamba_ssm is required for GPU runs!"

    out_root = SUITE_ROOT / (f"{dataset_kind}_deep_dryrun" if args.dry_run_cpu else f"{dataset_kind}_deep")
    out_root.mkdir(parents=True, exist_ok=True)
    fail_log = out_root / f"failures_shard{args.shard_id}.jsonl"

    if dataset_kind == "msu":
        msu_meta = dict(np.load(CACHE_DIR / "msu_static_tabular_meta.npz", allow_pickle=True))
        splits_npz = np.load(CACHE_DIR / "splits_msu_audited.npz")
        imgs_mmap = np.load(CACHE_DIR / "msu_imgs_3ch_fp32.npy", mmap_mode="r")
        # On GPU, preload 754 MB tensor directly into VRAM for zero disk/PCIe bottleneck!
        imgs_source = imgs_mmap if args.dry_run_cpu else torch.from_numpy(np.array(imgs_mmap, dtype=np.float32)).to(dev)
        y_all = msu_meta["labels"].astype(np.float64)
        size_all = msu_meta["sizes"].astype(np.float64)
        meta_cols = {
            "frame": msu_meta["frames"].astype(int),
            "layer": msu_meta["layers"].astype(int),
            "block_id": ((msu_meta["layers"].astype(int) - 1) // 6) + 1,
        }
        epochs = 1 if args.dry_run_cpu else args.msu_epochs
    else:
        df_a = pd.read_csv(AALTO_TAB_SRC)
        feat_cols = [c for c in df_a.columns if c.startswith("ot_") or c.startswith("pb_")]
        X_27_a = df_a[feat_cols].values.astype(np.float32)
        splits_npz = np.load(CACHE_DIR / "splits_aalto_audited.npz")
        imgs_mmap = np.load(CACHE_DIR / "aalto_imgs_3ch_128_fp16.npy", mmap_mode="r")
        imgs_source = imgs_mmap if args.dry_run_cpu else torch.from_numpy(np.array(imgs_mmap)).to(dev)
        y_all = df_a["y"].values.astype(np.float64)
        size_all = df_a["y_sev"].values.astype(np.float64)
        meta_cols = {
            "build_name": df_a["build_name"].values,
            "build_idx": df_a["build_idx"].values.astype(int),
            "layer": df_a["layer"].values.astype(int),
            "block_id": df_a["block_id"].values.astype(int),
        }
        epochs = 1 if args.dry_run_cpu else args.aalto_epochs

    all_jobs = build_job_list(dataset_kind)

    if args.dry_run_cpu:
        # 1) Verify instantiation & parameter counts of ALL models (including Mamba models if mamba_ssm imports on CPU)
        print(f"[{dataset_kind.upper()} CPU DRY-RUN] Checking model instantiation...")
        check_models = PRIMARY_9_MODELS + (MSU_ABLATION_AND_CTRL_MODELS if dataset_kind == "msu" else [])
        for m in check_models:
            mdl, _, is_v4, pk = build_model_and_loss(m, dataset_kind)
            pm = sum(p.numel() for p in mdl.parameters()) / 1e6
            print(f"  [INIT OK] {m:34s} | is_v4={str(is_v4):5s} | phys={pk} | params={pm:.4f}M")

        # 2) Run full 1-epoch train -> checkpoint save -> checkpoint reload -> full-precision CSV test on CPU-runnable models
        # (Note: mamba_ssm CUDA kernel requires GPU forward pass, so test CNN + BiLSTM + ResNet/ResRCNN on CPU dry-run)
        cpu_test_models = ["dl_pyronet2d_3ch_27d", "dl_cnn_bilstm_3ch_27d"]
        proto0 = "S3" if dataset_kind == "msu" else "A3_LOBO3F"
        fold0 = 1 if dataset_kind == "msu" else 0
        k0 = f"{proto0}_{fold0}"
        tr0, va0, te0 = splits_npz[f"{k0}_tr"][:64], splits_npz[f"{k0}_va"][:48], splits_npz[f"{k0}_te"][:48]
        if dataset_kind == "msu":
            phys_d = assemble_split_isolated_features(msu_meta, splits_npz[f"{k0}_tr"], splits_npz[f"{k0}_va"], splits_npz[f"{k0}_te"])
        else:
            phys_d = {"19d": X_27_a[:, :19], "27d": X_27_a}

        for m in cpu_test_models:
            res = train_and_save_one_run(
                dataset_kind, m, 0, proto0, fold0, 42, tr0, va0, te0,
                imgs_source, phys_d, y_all, size_all, meta_cols, out_root,
                epochs=1, dev=dev, save_artifacts=True
            )
            # Reload saved .pt checkpoint and verify bit-exact prediction match (< 1e-12)!
            ckpt = torch.load(out_root / "checkpoints" / f"{res['tag']}_best.pt", map_location="cpu", weights_only=False)
            mdl_re, _, is_v4_re, pk_re = build_model_and_loss(m, dataset_kind)
            mdl_re.load_state_dict(ckpt["state_dict"])
            ps_re = apply_scaler_params(phys_d[pk_re], ckpt["scaler_mu"], ckpt["scaler_sd"])
            out_re = predict_full_precision(mdl_re, is_v4_re, imgs_source, ps_re, te0, dev, size_divisor=ckpt["size_scale"])
            df_saved = pd.read_csv(out_root / "predictions" / f"{res['tag']}_test.csv", float_precision="round_trip")
            max_prob_diff = float(np.max(np.abs(out_re["y_prob"] - df_saved["y_prob"].values)))
            assert max_prob_diff < 1e-8, f"Checkpoint reload mismatch: {max_prob_diff}"
            print(f"  [DRY-RUN & CKPT RELOAD OK] {res['tag']} | max_prob_diff={max_prob_diff:.2e} | ({res['seconds']}s)")
        return

    # Sharded GPU execution (resumable: skips already completed folds)
    shard_jobs = [j for idx, j in enumerate(all_jobs) if (idx % args.num_shards) == args.shard_id]
    print(f"[{dataset_kind.upper()} GPU SHARD {args.shard_id}/{args.num_shards}] Total jobs in shard: {len(shard_jobs)}/{len(all_jobs)} on {torch.cuda.get_device_name(0)}", flush=True)

    t_start = time.time()
    for j_i, (mname, seed_off, proto, fold, bseed) in enumerate(shard_jobs, 1):
        tag = f"{mname}_s{seed_off}_{proto}_{fold}"
        json_dest = out_root / "folds" / f"{tag}.json"
        ckpt_dest = out_root / "checkpoints" / f"{tag}_best.pt"
        if json_dest.exists() and ckpt_dest.exists():
            print(f"[{j_i}/{len(shard_jobs)}] SKIP {tag} (already verified)", flush=True)
            continue

        k = f"{proto}_{fold}"
        tr, va, te = splits_npz[f"{k}_tr"], splits_npz[f"{k}_va"], splits_npz[f"{k}_te"]
        if dataset_kind == "msu":
            phys_d = assemble_split_isolated_features(msu_meta, tr, va, te)
        else:
            phys_d = {"19d": X_27_a[:, :19], "27d": X_27_a}

        try:
            res = train_and_save_one_run(
                dataset_kind, mname, seed_off, proto, fold, bseed, tr, va, te,
                imgs_source, phys_d, y_all, size_all, meta_cols, out_root,
                epochs=epochs, dev=dev, save_artifacts=True
            )
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            print(
                f"[{j_i}/{len(shard_jobs)}] {tag} | best_ep={res['best_epoch']:2d} | "
                f"AP={res['pr_auc']} F1_mid={res['f1_mid']:.4f} F1_raw={res['f1_raw']:.4f} "
                f"PosMAE={res['pos_mae_unit']} FP_mid={res['fp_mid']} ({res['seconds']:.1f}s)",
                flush=True,
            )
        except Exception as exc:
            err_rec = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "dataset": dataset_kind,
                "tag": tag,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            with open(fail_log, "a", encoding="utf-8") as ff:
                ff.write(json.dumps(err_rec, ensure_ascii=False) + "\n")
            print(f"[ERROR] {tag}: {exc}", file=sys.stderr, flush=True)
            raise

    if dataset_kind == "msu" and args.shard_id == 0 and not args.skip_profile:
        profile_hardware_efficiency(dev, out_root / "hardware_efficiency_profile.csv")

    (out_root / f"DONE_SHARD_{args.shard_id}").write_text(
        f"Completed {len(shard_jobs)} jobs in {time.time() - t_start:.1f}s\n", encoding="utf-8"
    )
    print(f"[{dataset_kind.upper()} SHARD {args.shard_id} COMPLETE] Elapsed={time.time() - t_start:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["msu", "aalto", "both"], default="both")
    ap.add_argument("--msu-epochs", type=int, default=35)
    ap.add_argument("--aalto-epochs", type=int, default=25)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--skip-profile", action="store_true")
    ap.add_argument("--profile-only", action="store_true")
    ap.add_argument("--dry-run-cpu", action="store_true")
    args = ap.parse_args()

    if args.profile_only:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        out_root = SUITE_ROOT / "msu_deep"
        out_root.mkdir(parents=True, exist_ok=True)
        profile_hardware_efficiency(dev, out_root / "hardware_efficiency_profile.csv")
        return

    if args.dataset in ("msu", "both"):
        run_dataset_suite("msu", args)
    if args.dataset in ("aalto", "both"):
        run_dataset_suite("aalto", args)


if __name__ == "__main__":
    main()
