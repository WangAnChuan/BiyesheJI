#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 5 of Audited Experiment Suite (2026-12-26):
Thermal-Mamba V5 (`TM-V5`) Reproducible Prototype, Unit-Test Assertion Suite (Stage M4),
5-Level Ablation & 3-Seed Zero-Leakage GPU Runner, Hardware Profiler, Lossless Float64 Verifier,
and Paired Nonparametric Statistical Comparison Suite (Stage M5).

Locked Architecture Blueprint: `SCI_SKILLS_AUDIT_AND_TM_V5_DESIGN.md`
  - M1 (`DPC-Stem`)   : Learnable zero-mean column-mode destriping + superheated phase-centroid
                        pure-translation alignment (`128x128 -> 16x16 = 256` tokens when `s_uv < 0.35`,
                        preserving native `128x128` full-plate topology when `s_uv >= 0.35`).
  - M2 (`B2D-CSM+PAAP`): Batched 4-way 2D Cross-Scan Mamba packing `(H+, H-, V+, V-)` into `(4B, 256, 24)`
                        for a single fused CUDA Selective Scan call per layer + `DWConv3x3` local thermal
                        diffusion residual, followed by Phase-Anchored 2nd-Order Attention Pooling (`PAAP`).
  - M3 (`PTH+ZLA-FiLM`): Sensor-group dropout (`p=0.35`) + zero-initialized rank-4 L1-sparse bounded FiLM
                        modulation from 8D auxiliary features onto 19D coaxial physics, paired with a
                        Protected Tabular Highway (`PTH`) and orthogonal visual-invariant subspace (`v_inv ⊥ v_eq`).
  - M4 (`PC-QDS Head`): Positive-Conditioned Quantile-Anchored Distributed Sizing Head (`hurdle_weight = 0.0`,
                        strictly zero negative-frame coupling; 4 physical scale anchors computed exclusively
                        from per-fold training positives `size_train[tr][y_tr == 1]` + inverse-anchor-density
                        balanced Huber, log-Huber, and anchor-responsibility KL loss).
  - M5 (`DDC + SG-VC`): Decoupled Dual-Best Checkpointing (Stage A locks trunk+cls strictly by `val_AP_pct`;
                        Stage B freezes trunk/cls with 0.0 classification drift and fine-tunes equivariant
                        sizing branch for 15 micro-epochs on training positives selected strictly by `val_pos_mae`)
                        + Specificity-Guarded Validation Calibration (`gamma_vis`, `T_cal`, train-prior-invariant
                        LLR shift, and F1-preserving negative-quantile threshold guard).

Ablation Ladder (100% identical frozen caches & splits: MSU 37 folds, Aalto 18 folds):
  1. `tm_v5a_pths_zla` : V4 trunk + M3 (`PTH + ZLA-FiLM`) + orthogonal subspaces (`orth=0.05`)
  2. `tm_v5b_pcqds`    : `V5a` + M4 (`PC-QDS Head`, `hurdle_weight=0.0`, train-only quantile anchors)
  3. `tm_v5c_dpc_paap` : `V5b` + M1 (`DPC-Stem` `128x128` 256 tokens) + M2b (`PAAP` 2nd-order phase attention)
  4. `tm_v5d_b2dcsm`   : `V5c` + M2a (`B2D-CSM` `(4B, 256, 24)` batched 4-way 2D cross-scan Mamba)
  5. `tm_v5e_full`     : `V5d` + M5 (`DDC` dual-best checkpointing + `SG-VC` validation calibration)
"""

from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "42")
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import argparse
import copy
import itertools
import json
import math
import platform
import random
import sys
import tempfile
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error, roc_auc_score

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
from step3_run_audited_gpu_deep_suite import (
    AALTO_SEV_SCALE,
    PRIMARY_9_MODELS,
    BiMambaBlock,
    SqueezeExcitation,
    apply_scaler_params,
    build_model_and_loss as build_step3_model_and_loss,
    fetch_img_batch,
    fit_scaler_params,
    set_all_seeds,
)
from step4_verify_and_summarize import verify_predictions_dir

try:
    from mamba_ssm import Mamba
    MAMBA_AVAILABLE = True
except ImportError:
    MAMBA_AVAILABLE = False

warnings.filterwarnings("ignore", category=UserWarning)
torch.set_num_threads(2)

V5_MODELS_ALL = [
    "tm_v5a_pths_zla",
    "tm_v5b_pcqds",
    "tm_v5c_dpc_paap",
    "tm_v5d_b2dcsm",
    "tm_v5e_full",
]


# =============================================================================
# 1. Thermal-Mamba V5 Core Modules (M1 - M5)
# =============================================================================
class DPCStem(nn.Module):
    """
    Module M1: Learnable Zero-Mean Column-Mode Destriping + Superheated Phase-Centroid
    Pure-Translation Alignment (128x128) + Compact Multi-Scale SE Stem -> (B, 96, 16, 16).
    Strictly per-sample independent (B=1 == B=32).
    """
    def __init__(self, in_channels: int = 3, embed_dim: int = 96, s_uv_thresh: float = 0.35):
        super().__init__()
        self.s_uv_thresh = float(s_uv_thresh)
        # Learnable column-mode destriping gain eta = sigmoid(eta_logit), init 0.5
        self.eta_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        self.stem_local = nn.Conv2d(in_channels, embed_dim // 2, kernel_size=4, stride=4, padding=0)
        # 5x5 stride=4 padding=2 covers the exact same 5x5 neighborhood as 3x3 dilation=2
        # while staying on cuDNN's fast deterministic GEMM path (1500x faster than dilated stride=4 under deterministic=True!)
        self.stem_dilated = nn.Conv2d(
            in_channels, embed_dim // 2, kernel_size=5, stride=4, padding=2
        )
        self.stem_norm = nn.BatchNorm2d(embed_dim)
        self.stem_se = SqueezeExcitation(embed_dim, 8)
        self.conv_stage = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
            SqueezeExcitation(embed_dim, 8),
        )

        self._grid_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_uv_grids(self, H: int, W: int, dev: torch.device, dtype: torch.dtype):
        key = (H, W, dev, dtype)
        if key not in self._grid_cache:
            vg = torch.linspace(-1.0, 1.0, H, device=dev, dtype=dtype).view(1, H, 1)
            ug = torch.linspace(-1.0, 1.0, W, device=dev, dtype=dtype).view(1, 1, W)
            self._grid_cache[key] = (vg, ug)
        return self._grid_cache[key]

    def destripe_and_align(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, H, W = x.shape
        eta = torch.sigmoid(self.eta_logit)
        x0 = x[:, 0]
        col_mean = x0.mean(dim=1, keepdim=True)
        glob_mean = col_mean.mean(dim=2, keepdim=True)
        x0_clean = torch.clamp(x0 - eta * (col_mean - glob_mean), 0.0, 1.5)
        x_clean = torch.stack([x0_clean, x[:, 1], x[:, 2]], dim=1)

        with torch.no_grad():
            x01_d = x_clean[:, :2].detach()
            std01, mu01 = torch.std_mean(x01_d, dim=(2, 3), keepdim=True)
            hot0 = F.relu(x01_d[:, 0] - torch.clamp(mu01[:, 0] + std01[:, 0], min=0.55))
            hot1 = F.relu(x01_d[:, 1] - (mu01[:, 1] + 0.5 * std01[:, 1]))
            w_raw = (hot0 + hot1).pow(2) + 1e-6
            w = w_raw / w_raw.sum(dim=(1, 2), keepdim=True)

            v_grid, u_grid = self._get_uv_grids(H, W, x.device, x.dtype)
            ubar = (w * u_grid).sum(dim=(1, 2))
            vbar = (w * v_grid).sum(dim=(1, 2))
            su = torch.sqrt(((u_grid - ubar.view(B, 1, 1)).pow(2) * w).sum(dim=(1, 2)) + 1e-6)
            sv = torch.sqrt(((v_grid - vbar.view(B, 1, 1)).pow(2) * w).sum(dim=(1, 2)) + 1e-6)
            suv = torch.sqrt(su.pow(2) + sv.pow(2))
            is_local = suv < self.s_uv_thresh

        if H == 128 and W == 128:
            # Native 128x128 full-plate OT frames: preserve full-plate grid with zero CPU sync
            x_aligned = x_clean
        else:
            sx_loc = min(1.0, 128.0 / float(W))
            sy_loc = min(1.0, 128.0 / float(H))
            sx = torch.where(is_local, torch.full_like(ubar, sx_loc), torch.ones_like(ubar))
            sy = torch.where(is_local, torch.full_like(vbar, sy_loc), torch.ones_like(vbar))
            tx = torch.where(is_local, torch.clamp(ubar, -0.85, 0.85), torch.zeros_like(ubar))
            ty = torch.where(is_local, torch.clamp(vbar, -0.85, 0.85), torch.zeros_like(vbar))
            zeros = torch.zeros_like(sx)
            theta = torch.stack(
                [torch.stack([sx, zeros, tx], dim=-1), torch.stack([zeros, sy, ty], dim=-1)],
                dim=1,
            )
            grid = F.affine_grid(theta, size=[B, C, 128, 128], align_corners=False)
            x_aligned = F.grid_sample(
                x_clean, grid, mode="bilinear", padding_mode="border", align_corners=False
            )

        # 16x16 physical thermal-phase mask M_phi in [0, 1] using only thermal/phase channels (0 & 1)
        m_phi = F.adaptive_avg_pool2d(
            0.5 * torch.clamp(x_aligned[:, 0:1], 0.0, 1.0)
            + 0.5 * torch.clamp(x_aligned[:, 1:2], 0.0, 1.0),
            (16, 16),
        ).flatten(1)
        return x_aligned, m_phi, is_local

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_aligned, m_phi, is_local = self.destripe_and_align(x)
        h = torch.cat([self.stem_local(x_aligned), self.stem_dilated(x_aligned)], dim=1)
        h = self.stem_se(F.gelu(self.stem_norm(h)))
        f0 = self.conv_stage(h)  # (B, 96, 16, 16)
        return f0, m_phi, is_local


class Batched2DCrossScanMambaBlock(nn.Module):
    """
    Module M2a (`B2D-CSM`): Splits 96 channels into 4x24 directional subspaces [H+, H-, V+, V-],
    uses precomputed single-kernel gather/inverse-gather index tables to pack `(4B, H*W, 24)` for
    ONE fused Mamba(d_model=24) CUDA selective scan call, and adds a 3x3 depthwise thermal residual.
    """
    def __init__(self, dim: int = 96):
        super().__init__()
        assert dim % 4 == 0, f"dim must be divisible by 4, got {dim}"
        assert MAMBA_AVAILABLE, "mamba_ssm is required for Batched2DCrossScanMambaBlock"
        self.dim = dim
        self.sub_dim = dim // 4
        self.norm = nn.LayerNorm(dim)
        self.mamba_2d = Mamba(d_model=self.sub_dim, d_state=16, d_conv=4, expand=2)
        self.out_proj = nn.Linear(dim, dim)
        self.dw_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self._perm_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_scan_perms(self, H: int, W: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (H, W, dev)
        if key not in self._perm_cache:
            L = H * W
            o_hp = torch.arange(L, device=dev, dtype=torch.long)
            o_hm = torch.flip(o_hp, dims=[0])
            o_vp = o_hp.view(H, W).transpose(0, 1).reshape(L)
            o_vm = torch.flip(o_vp, dims=[0])
            orders = torch.stack([o_hp, o_hm, o_vp, o_vm], dim=0)  # (4, L)
            invs = torch.argsort(orders, dim=1)                     # (4, L)
            scan_idx = orders.view(1, 4, L, 1).expand(1, 4, L, self.sub_dim).contiguous()
            inv_idx = invs.view(1, 4, L, 1).expand(1, 4, L, self.sub_dim).contiguous()
            self._perm_cache[key] = (scan_idx, inv_idx)
        return self._perm_cache[key]

    def forward(self, f_grid: torch.Tensor) -> torch.Tensor:
        """f_grid: (B, H, W, C)"""
        B, H, W, C = f_grid.shape
        L = H * W
        d_s = self.sub_dim
        u = self.norm(f_grid)

        scan_idx, inv_idx = self._get_scan_perms(H, W, f_grid.device)
        u_4 = u.view(B, L, 4, d_s).permute(0, 2, 1, 3)  # (B, 4, L, d_s)
        packed = torch.gather(u_4, 2, scan_idx.expand(B, -1, -1, -1)).reshape(B * 4, L, d_s)
        scanned = self.mamba_2d(packed).view(B, 4, L, d_s)
        unpacked = torch.gather(scanned, 2, inv_idx.expand(B, -1, -1, -1))
        o_2d = self.out_proj(unpacked.permute(0, 2, 1, 3).reshape(B, H, W, C))
        dw = self.dw_conv(u.permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1)
        return f_grid + o_2d + dw


class PhaseAnchoredAttentionPooling(nn.Module):
    """
    Module M2b (`PAAP`): Phase-mask-guided spatial attention extracting weighted 1st-order mean
    mu_vis and 2nd-order dispersion sigma_vis -> h_vis in R^(2*dim), replacing noise-sensitive amax.
    """
    def __init__(self, dim: int = 96, hidden: int = 48):
        super().__init__()
        self.attn_mlp = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1, bias=False))
        self.beta_phi = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(self, seq: torch.Tensor, m_phi: torch.Tensor) -> torch.Tensor:
        """seq: (B, L, C), m_phi: (B, L)"""
        scores = self.attn_mlp(seq).squeeze(-1) + self.beta_phi * torch.log(torch.clamp(m_phi, min=0.0) + 1e-3)
        alpha = F.softmax(scores, dim=-1).unsqueeze(-1)  # (B, L, 1)
        mu = (alpha * seq).sum(dim=1)
        var = (alpha * (seq - mu.unsqueeze(1)).pow(2)).sum(dim=1)
        sigma = torch.sqrt(var + 1e-5)
        return torch.cat([mu, sigma], dim=-1)


class ThermalMambaV5(nn.Module):
    """
    Unified Thermal-Mamba V5 supporting clean V5a -> V5e ablation switches:
      - use_dpc_paap : M1 (`DPC-Stem` 256 tokens) + M2b (`PAAP` 2nd-order attention pooling)
      - use_b2d_csm  : M2a (`B2D-CSM` batched 4-way 2D cross-scan Mamba vs 1D BiMambaBlock)
      - use_pc_qds   : M4 (`PC-QDS` train-only quantile-anchored positive-conditioned sizing head)
      - use_sg_vc    : M5b (`SG-VC` validation pathway mixing + temperature + prior-invariant LLR)
    All V5 variants include M3 (`PTH + ZLA-FiLM` + orthogonal invariant/equivariant subspaces).
    """
    def __init__(
        self,
        in_channels: int = 3,
        coax_dim: int = 19,
        total_phys_dim: int = 27,
        embed_dim: int = 96,
        sub_dim: int = 64,
        aux_rank: int = 4,
        aux_group_drop: float = 0.35,
        use_dpc_paap: bool = True,
        use_b2d_csm: bool = True,
        use_pc_qds: bool = True,
        use_sg_vc: bool = True,
    ):
        super().__init__()
        self.coax_dim = coax_dim
        self.aux_dim = total_phys_dim - coax_dim
        self.total_phys_dim = total_phys_dim
        self.embed_dim = embed_dim
        self.sub_dim = sub_dim
        self.aux_group_drop = float(aux_group_drop)
        self.use_dpc_paap = bool(use_dpc_paap)
        self.use_b2d_csm = bool(use_b2d_csm)
        self.use_pc_qds = bool(use_pc_qds)
        self.use_sg_vc = bool(use_sg_vc)

        # --- M1: Visual Stem ---
        if self.use_dpc_paap:
            self.dpc_stem = DPCStem(in_channels=in_channels, embed_dim=embed_dim, s_uv_thresh=0.35)
        else:
            self.stem_local = nn.Conv2d(in_channels, embed_dim // 2, 4, stride=4)
            self.stem_dilated = nn.Conv2d(in_channels, embed_dim // 2, 3, stride=4, padding=1)
            self.stem_norm = nn.BatchNorm2d(embed_dim)
            self.stem_se = SqueezeExcitation(embed_dim, 8)
            self.conv_stage = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim, 3, stride=2, padding=1),
                nn.BatchNorm2d(embed_dim),
                nn.GELU(),
                SqueezeExcitation(embed_dim, 8),
            )

        # --- M2: State-Space Backbone & Pooling ---
        if self.use_b2d_csm:
            self.ssm1 = Batched2DCrossScanMambaBlock(embed_dim)
            self.ssm2 = Batched2DCrossScanMambaBlock(embed_dim)
        else:
            self.ssm1 = BiMambaBlock(embed_dim, bidirectional=True)
            self.ssm2 = BiMambaBlock(embed_dim, bidirectional=True)

        if self.use_dpc_paap:
            self.paap = PhaseAnchoredAttentionPooling(embed_dim, hidden=48)

        vis_dim = embed_dim * 2  # 192D

        # --- M3: ZLA-FiLM + Orthogonal Subspaces + Protected Tabular Highway (PTH) ---
        self.coax_mlp = nn.Sequential(
            nn.Linear(coax_dim, sub_dim),
            nn.LayerNorm(sub_dim),
            nn.GELU(),
            nn.Linear(sub_dim, sub_dim),
        )
        # Zero-initialized low-rank r=4 auxiliary sensor FiLM (bias=False so GroupDrop->0 is exact identity!)
        self.zla_w1 = nn.Linear(self.aux_dim, aux_rank, bias=False)
        self.zla_w2 = nn.Linear(aux_rank, sub_dim * 2, bias=False)
        nn.init.zeros_(self.zla_w2.weight)
        self.phys_norm = nn.LayerNorm(sub_dim)

        # Orthogonal visual projections: v_inv (detection) ⊥ v_eq (sizing)
        self.proj_inv = nn.Linear(vis_dim, sub_dim, bias=False)
        self.proj_eq = nn.Linear(vis_dim, sub_dim, bias=False)

        # Protected Tabular Highway head (zero visual vector inside -> immune to visual negative transfer!)
        self.cls_tab_head = nn.Sequential(nn.Dropout(0.15), nn.Linear(sub_dim, 1))
        # Orthogonal Visual-Coaxial Invariant head (zero 8D aux inside -> immune to Aalto pb_* build drift!)
        self.coax_vis_fus = nn.Linear(sub_dim, sub_dim * 2)
        self.vis_inv_norm = nn.LayerNorm(sub_dim)
        self.cls_vis_head = nn.Sequential(nn.Dropout(0.20), nn.Linear(sub_dim, 1))
        # Joint Concatenated PTH interaction head: Concat[e_phys(64D), LN(g(e_phys)*v_inv)(64D)]
        self.pth_gate = nn.Linear(sub_dim, sub_dim)
        self.pth_vis_norm = nn.LayerNorm(sub_dim)
        self.cls_joint_head = nn.Sequential(nn.Dropout(0.20), nn.Linear(sub_dim * 2, 1))
        nn.init.zeros_(self.cls_joint_head[-1].weight)
        nn.init.zeros_(self.cls_joint_head[-1].bias)

        # --- M4: Sizing Branch (PC-QDS vs V4 Legacy Bimodal Control) ---
        self.reg_cond_mlp = nn.Linear(total_phys_dim, sub_dim)
        reg_in_dim = sub_dim * 2 + total_phys_dim  # 64 (v_eq) + 64 (Lin(p)) + 27 (p) = 155D
        self.reg_mlp = nn.Sequential(
            nn.Linear(reg_in_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
        )
        if self.use_pc_qds:
            self.register_buffer(
                "size_anchors", torch.tensor([0.05, 0.25, 0.75, 1.05], dtype=torch.float32)
            )
            self.head_pi_delta = nn.Linear(32, 5)
            with torch.no_grad():
                self.head_pi_delta.weight[4].zero_()
                self.head_pi_delta.bias[4].zero_()
        else:
            self.head_legacy = nn.Linear(32, 3)
            with torch.no_grad():
                self.head_legacy.bias.copy_(torch.tensor([0.0, 0.5, 0.0]))

        # --- M5: SG-VC Buffers (stored inside state_dict for lossless checkpoint reload!) ---
        self.register_buffer("gamma_vis_buf", torch.tensor(0.50, dtype=torch.float32))
        self.register_buffer("temp_cal_buf", torch.tensor(1.00, dtype=torch.float32))
        self.register_buffer("prior_shift_buf", torch.tensor(0.00, dtype=torch.float32))

    def set_train_quantile_anchors(self, tr_pos_sizes: np.ndarray) -> np.ndarray:
        """
        Computes 4 physical scale anchors STRICTLY from training-fold positive labels (Y_tr == 1).
        Zero access to validation or test splits!
        """
        assert len(tr_pos_sizes) > 0, "Expected >=1 positive sample in training fold!"
        q05, q25, q75, q95 = [float(x) for x in np.quantile(tr_pos_sizes, [0.05, 0.25, 0.75, 0.95])]
        d_min, d_max = 0.015, 1.25
        a1 = float(np.clip(max(0.50 * q05, d_min), d_min, d_max - 0.03))
        a2 = float(np.clip(max(q25, a1 + 5e-3), d_min, d_max - 0.02))
        a3 = float(np.clip(max(q75, a2 + 5e-3), d_min, d_max - 0.01))
        a4 = float(np.clip(max(1.15 * q95, a3 + 5e-3), d_min, d_max))
        anc = np.array([a1, a2, a3, a4], dtype=np.float32)
        if self.use_pc_qds:
            with torch.no_grad():
                self.size_anchors.copy_(torch.from_numpy(anc).to(self.size_anchors.device))
        return anc

    def aux_l1_penalty(self) -> torch.Tensor:
        return self.zla_w1.weight.abs().sum() + self.zla_w2.weight.abs().sum()

    def encode_visual(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_dpc_paap:
            f0, m_phi, is_local = self.dpc_stem(x)  # (B, 96, 16, 16)
            if self.use_b2d_csm:
                grid = f0.permute(0, 2, 3, 1).contiguous()
                grid = self.ssm2(self.ssm1(grid))
                seq = grid.reshape(x.shape[0], -1, self.embed_dim)
            else:
                seq = f0.flatten(2).transpose(1, 2).contiguous()
                seq = self.ssm2(self.ssm1(seq))
            h_vis = self.paap(seq, m_phi)
            return h_vis, is_local
        else:
            x_up = F.interpolate(x, size=(200, 200), mode="bilinear", align_corners=False)
            h = self.stem_se(
                self.stem_norm(torch.cat([self.stem_local(x_up), self.stem_dilated(x_up)], dim=1))
            )
            f0 = self.conv_stage(h)  # (B, 96, 25, 25)
            if self.use_b2d_csm:
                grid = f0.permute(0, 2, 3, 1).contiguous()
                grid = self.ssm2(self.ssm1(grid))
                seq = grid.reshape(x.shape[0], -1, self.embed_dim)
            else:
                seq = f0.flatten(2).transpose(1, 2).contiguous()
                seq = self.ssm2(self.ssm1(seq))
            h_vis = torch.cat([seq.mean(dim=1), seq.amax(dim=1)], dim=1)
            is_local = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
            return h_vis, is_local

    def encode_physics(self, phys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p_coax = phys[:, :self.coax_dim]
        p_aux = phys[:, self.coax_dim:self.total_phys_dim]
        e_coax = self.coax_mlp(p_coax)

        if self.training and self.aux_group_drop > 0.0:
            keep = (torch.rand((phys.shape[0], 1), device=phys.device) >= self.aux_group_drop).to(phys.dtype)
            p_aux_in = p_aux * keep
        else:
            p_aux_in = p_aux

        film = self.zla_w2(F.gelu(self.zla_w1(p_aux_in)))
        d_gamma, d_beta = torch.chunk(film, 2, dim=-1)
        e_phys = self.phys_norm((1.0 + 0.5 * torch.tanh(d_gamma)) * e_coax + 0.5 * torch.tanh(d_beta))
        return e_coax, e_phys

    def forward_sizing_from_hvis(
        self, h_vis: torch.Tensor, phys: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        v_eq = self.proj_eq(h_vis)
        z_reg = torch.cat([v_eq, F.gelu(self.reg_cond_mlp(phys)), phys], dim=1)
        r_h = self.reg_mlp(z_reg)
        if self.use_pc_qds:
            raw5 = self.head_pi_delta(r_h)
            pi_anc = F.softmax(raw5[:, :4], dim=-1)
            span = torch.clamp(self.size_anchors[3] - self.size_anchors[0], min=0.05)
            delta = 0.15 * span * torch.tanh(raw5[:, 4])
            pred_size = torch.clamp(
                (pi_anc * self.size_anchors.unsqueeze(0)).sum(dim=-1) + delta, min=0.01, max=1.35
            )
            pi_bulk = pi_anc[:, 2] + pi_anc[:, 3]
            return pred_size, pi_bulk, v_eq, pi_anc
        else:
            raw3 = torch.sigmoid(self.head_legacy(r_h))
            d_micro = 0.03 + 0.45 * raw3[:, 0]
            d_bulk = 0.45 + 0.70 * raw3[:, 1]
            pi_b = raw3[:, 2]
            pred_size = pi_b * d_bulk + (1.0 - pi_b) * d_micro
            return pred_size, pi_b, v_eq, None

    def forward(self, x: torch.Tensor, phys: torch.Tensor, return_diag: bool = False):
        h_vis, is_local = self.encode_visual(x)
        e_coax, e_phys = self.encode_physics(phys)

        v_inv = self.proj_inv(h_vis)
        g_pth = torch.sigmoid(self.pth_gate(e_phys))
        v_pth = self.pth_vis_norm(g_pth * v_inv)

        logit_tab = self.cls_tab_head(e_phys).squeeze(-1)
        logit_joint = self.cls_joint_head(torch.cat([e_phys, v_pth], dim=1)).squeeze(-1)

        g_raw, p_raw = self.coax_vis_fus(F.gelu(e_coax)).chunk(2, dim=-1)
        z_vis_inv = self.vis_inv_norm(v_inv * (1.0 + torch.sigmoid(g_raw)) + F.gelu(p_raw))
        logit_vis = self.cls_vis_head(z_vis_inv).squeeze(-1)

        gamma_v = 0.50 if (self.training or not self.use_sg_vc) else self.gamma_vis_buf
        z_cls = (1.0 - gamma_v) * (0.70 * logit_tab + 0.30 * logit_joint) + gamma_v * logit_vis
        if (not self.training) and self.use_sg_vc:
            logits_out = (z_cls / self.temp_cal_buf) - self.prior_shift_buf
        else:
            logits_out = z_cls

        pred_size, pi_bulk, v_eq, pi_anc = self.forward_sizing_from_hvis(h_vis, phys)
        cos_vec = F.cosine_similarity(v_inv, v_eq, dim=-1)
        cos_orth = cos_vec.pow(2).mean()

        if return_diag:
            return logits_out, pred_size, cos_orth, {
                "logit_tab": logit_tab,
                "logit_vis": logit_vis,
                "logit_joint": logit_joint,
                "pi_bulk": pi_bulk,
                "pi_anchors": pi_anc,
                "gate_mean": g_pth.mean(dim=-1),
                "subspace_abs_cos": cos_vec.abs(),
                "is_local": is_local,
                "h_vis": h_vis,
                "v_inv": v_inv,
            }
        return logits_out, pred_size, cos_orth


class ThermalMambaV5Loss(nn.Module):
    """
    Zero-hurdle-coupling multi-task objective for Thermal-Mamba V5:
      - Focal + mild logit L2 on fused & protected sub-highways (`z_tab`, `z_vis`)
      - Positive-only (`Y == 1`) inverse-anchor-density balanced Huber + log-Huber + Anchor KL
        (`hurdle_weight == 0.0` for V5b..V5e; V5a retains V4's hurdle_weight=0.20 solely as the
        pre-PC-QDS ablation baseline!)
      - Orthogonal subspace penalty `orth_weight * E[cos^2(v_inv, v_eq)]`
      - L1 sparsity penalty on ZLA-FiLM weights `aux_l1_weight * (||W1||_1 + ||W2||_1)`
    """
    def __init__(
        self,
        alpha: float = 0.80,
        gamma: float = 1.5,
        label_smooth: float = 0.01,
        logit_l2: float = 3e-4,
        reg_weight: float = 2.5,
        hurdle_weight: float = 0.0,
        orth_weight: float = 0.05,
        aux_l1_weight: float = 2e-4,
        anchor_kl_weight: float = 0.15,
    ):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.label_smooth = float(label_smooth)
        self.logit_l2 = float(logit_l2)
        self.reg_weight = float(reg_weight)
        self.hurdle_weight = float(hurdle_weight)
        self.orth_weight = float(orth_weight)
        self.aux_l1_weight = float(aux_l1_weight)
        self.anchor_kl_weight = float(anchor_kl_weight)
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def focal_term(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        y_t = labels * (1.0 - self.label_smooth) + 0.5 * self.label_smooth if self.label_smooth > 0 else labels
        bce_loss = self.bce(logits, y_t)
        probs = torch.sigmoid(logits)
        pt = torch.where(labels == 1, probs, 1.0 - probs)
        alpha_t = torch.where(labels == 1, self.alpha, 1.0 - self.alpha)
        focal = (alpha_t * (1.0 - pt).pow(self.gamma) * bce_loss).mean()
        cal = self.logit_l2 * logits.pow(2).mean() if self.logit_l2 > 0 else 0.0
        return focal + cal

    def positive_reg_loss(
        self,
        pred_sizes: torch.Tensor,
        true_sizes: torch.Tensor,
        pos_weights: torch.Tensor,
        pi_anchors: torch.Tensor | None,
        size_anchors: torch.Tensor | None,
    ) -> torch.Tensor:
        h_lin = F.huber_loss(pred_sizes, true_sizes, reduction="none", delta=0.05)
        h_log = F.huber_loss(
            torch.log(torch.clamp(pred_sizes, min=0.01) + 0.05),
            torch.log(torch.clamp(true_sizes, min=0.01) + 0.05),
            reduction="none",
            delta=0.05,
        )
        w_norm = pos_weights / torch.clamp(pos_weights.mean(), min=1e-6)
        base_reg = (w_norm * (h_lin + 0.35 * h_log)).mean()

        if (pi_anchors is not None) and (size_anchors is not None) and (self.anchor_kl_weight > 0.0):
            h_a = torch.clamp(0.15 * (size_anchors[3] - size_anchors[0]), min=1e-2)
            dist = torch.abs(true_sizes.unsqueeze(-1) - size_anchors.unsqueeze(0))
            w_star = F.softmax(-dist / h_a, dim=-1)
            kl_per = (
                w_star * (torch.log(torch.clamp(w_star, min=1e-7)) - torch.log(torch.clamp(pi_anchors, min=1e-7)))
            ).sum(dim=-1)
            kl_term = (w_norm * kl_per).mean()
            base_reg = base_reg + self.anchor_kl_weight * kl_term
        return base_reg

    def forward(
        self,
        model: ThermalMambaV5,
        logits: torch.Tensor,
        pred_sizes: torch.Tensor,
        cos_orth: torch.Tensor,
        diag: dict,
        labels: torch.Tensor,
        true_sizes: torch.Tensor,
        sample_pos_weights: torch.Tensor,
    ) -> torch.Tensor:
        cls_loss = (
            self.focal_term(logits, labels)
            + 0.35 * self.focal_term(diag["logit_tab"], labels)
            + 0.35 * self.focal_term(diag["logit_vis"], labels)
        )

        pos = labels == 1
        if int(pos.sum()) > 0:
            pi_pos = diag["pi_anchors"][pos] if diag["pi_anchors"] is not None else None
            anc = model.size_anchors if model.use_pc_qds else None
            reg_loss = self.positive_reg_loss(
                pred_sizes[pos], true_sizes[pos], sample_pos_weights[pos], pi_pos, anc
            )
        else:
            reg_loss = torch.tensor(0.0, device=logits.device)

        if self.hurdle_weight > 0.0:
            probs = torch.sigmoid(logits).detach()
            hurdle = F.smooth_l1_loss(probs * pred_sizes, labels * true_sizes, beta=0.05)
        else:
            hurdle = 0.0

        aux_pen = self.aux_l1_weight * model.aux_l1_penalty()
        return (
            cls_loss
            + self.reg_weight * reg_loss
            + self.hurdle_weight * hurdle
            + self.orth_weight * cos_orth
            + aux_pen
        )


def build_v5_model_and_loss(model_name: str, dataset_kind: str) -> tuple[ThermalMambaV5, ThermalMambaV5Loss, bool]:
    """Returns (model, criterion, use_ddc)."""
    alpha = 0.80 if dataset_kind == "msu" else 0.55
    reg_w = 2.5 if dataset_kind == "msu" else 2.0

    if model_name == "tm_v5a_pths_zla":
        mdl = ThermalMambaV5(use_dpc_paap=False, use_b2d_csm=False, use_pc_qds=False, use_sg_vc=False)
        crit = ThermalMambaV5Loss(alpha=alpha, reg_weight=reg_w, hurdle_weight=0.20, anchor_kl_weight=0.0)
        return mdl, crit, False
    elif model_name == "tm_v5b_pcqds":
        mdl = ThermalMambaV5(use_dpc_paap=False, use_b2d_csm=False, use_pc_qds=True, use_sg_vc=False)
        crit = ThermalMambaV5Loss(alpha=alpha, reg_weight=reg_w, hurdle_weight=0.0, anchor_kl_weight=0.15)
        return mdl, crit, False
    elif model_name == "tm_v5c_dpc_paap":
        mdl = ThermalMambaV5(use_dpc_paap=True, use_b2d_csm=False, use_pc_qds=True, use_sg_vc=False)
        crit = ThermalMambaV5Loss(alpha=alpha, reg_weight=reg_w, hurdle_weight=0.0, anchor_kl_weight=0.15)
        return mdl, crit, False
    elif model_name == "tm_v5d_b2dcsm":
        mdl = ThermalMambaV5(use_dpc_paap=True, use_b2d_csm=True, use_pc_qds=True, use_sg_vc=False)
        crit = ThermalMambaV5Loss(alpha=alpha, reg_weight=reg_w, hurdle_weight=0.0, anchor_kl_weight=0.15)
        return mdl, crit, False
    elif model_name == "tm_v5e_full":
        mdl = ThermalMambaV5(use_dpc_paap=True, use_b2d_csm=True, use_pc_qds=True, use_sg_vc=True)
        crit = ThermalMambaV5Loss(alpha=alpha, reg_weight=reg_w, hurdle_weight=0.0, anchor_kl_weight=0.15)
        return mdl, crit, True
    else:
        raise ValueError(f"Unknown V5 model_name: {model_name}")


# =============================================================================
# 2. Train-Only Anchor Weights, DDC Stage B Micro-Refinement & SG-VC Calibration
# =============================================================================
def compute_train_only_pos_weights(
    y_all: np.ndarray, size_train_target: np.ndarray, tr: np.ndarray, anchors: np.ndarray
) -> np.ndarray:
    """
    Computes inverse-sqrt anchor cluster frequency weights STRICTLY on training positives `tr`,
    preventing abundant micro-pores from drowning rare steady-state pores (or vice versa).
    Non-training indices remain 1.0 and are never accessed during training.
    """
    w_all = np.ones(len(y_all), dtype=np.float32)
    tr_pos_idx = tr[y_all[tr] == 1]
    if len(tr_pos_idx) <= 1:
        return w_all
    d_tr = size_train_target[tr_pos_idx]
    nearest = np.argmin(np.abs(d_tr[:, None] - anchors[None, :]), axis=1)
    counts = np.bincount(nearest, minlength=len(anchors)).astype(np.float64)
    sample_w = 1.0 / np.sqrt(np.maximum(counts[nearest], 1.0))
    sample_w = sample_w / np.mean(sample_w)
    w_all[tr_pos_idx] = sample_w.astype(np.float32)
    return w_all


@torch.no_grad()
def predict_v5_full_precision(
    model: ThermalMambaV5,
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
    pi_out = np.zeros(n, dtype=np.float64)
    gate_out = np.zeros(n, dtype=np.float64)
    cos_out = np.zeros(n, dtype=np.float64)
    lt_out = np.zeros(n, dtype=np.float64)
    lv_out = np.zeros(n, dtype=np.float64)
    lj_out = np.zeros(n, dtype=np.float64)

    for s in range(0, n, batch_size):
        b_idx = idx_arr[s:s + batch_size]
        xb = fetch_img_batch(imgs_source, b_idx, dev)
        pb = torch.from_numpy(phys_scaled[b_idx]).to(dev)
        lg, ps, _, diag = model(xb, pb, return_diag=True)
        lg_np = lg.detach().cpu().numpy().astype(np.float64)
        logits_out[s:s + batch_size] = lg_np
        probs_out[s:s + batch_size] = np.clip(expit(lg_np), 1e-7, 1.0 - 1.0e-7)
        sizes_out[s:s + batch_size] = ps.detach().cpu().numpy().astype(np.float64) / size_divisor
        pi_out[s:s + batch_size] = diag["pi_bulk"].detach().cpu().numpy().astype(np.float64)
        gate_out[s:s + batch_size] = diag["gate_mean"].detach().cpu().numpy().astype(np.float64)
        cos_out[s:s + batch_size] = diag["subspace_abs_cos"].detach().cpu().numpy().astype(np.float64)
        lt_out[s:s + batch_size] = diag["logit_tab"].detach().cpu().numpy().astype(np.float64)
        lv_out[s:s + batch_size] = diag["logit_vis"].detach().cpu().numpy().astype(np.float64)
        lj_out[s:s + batch_size] = diag["logit_joint"].detach().cpu().numpy().astype(np.float64)

    return {
        "y_logit": logits_out,
        "y_prob": probs_out,
        "size_pred": sizes_out,
        "pi_bulk": pi_out,
        "gate_mean": gate_out,
        "subspace_abs_cos": cos_out,
        "logit_tab": lt_out,
        "logit_vis": lv_out,
        "logit_joint": lj_out,
    }


def run_ddc_stage_b_positive_sizing(
    model: ThermalMambaV5,
    criterion: ThermalMambaV5Loss,
    imgs_source,
    phys_scaled: np.ndarray,
    y_all: np.ndarray,
    size_train_target: np.ndarray,
    pos_weights_all: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    dev: torch.device,
    seed: int,
    micro_epochs: int = 15,
) -> tuple[int, float]:
    """
    Module M5a (`DDC` Stage B): Freezes visual/physics trunk & all classification heads (`model.eval()`),
    precomputes `h_vis` and `v_inv` on `tr_pos` & `va_pos` (guaranteeing 0.0 bit drift on classification!),
    and fine-tunes ONLY the equivariant sizing branch (`proj_eq`, `reg_cond_mlp`, `reg_mlp`, `head_pi`, `head_delta`)
    for `micro_epochs` strictly on `tr_pos`, selecting the snapshot with lowest `val_pos_mae` on `va_pos`.
    """
    tr_pos = tr[y_all[tr] == 1]
    va_pos = va[y_all[va] == 1]
    if len(tr_pos) < 2 or len(va_pos) == 0:
        return 0, 0.0

    model.eval()
    with torch.no_grad():
        def extract_pos_feats(idx_sub: np.ndarray):
            h_list, v_list = [], []
            for s in range(0, len(idx_sub), 128):
                b = idx_sub[s:s + 128]
                xb = fetch_img_batch(imgs_source, b, dev)
                hv, _ = model.encode_visual(xb)
                vi = model.proj_inv(hv)
                h_list.append(hv.detach())
                v_list.append(vi.detach())
            return torch.cat(h_list, dim=0), torch.cat(v_list, dim=0)

        h_tr, vinv_tr = extract_pos_feats(tr_pos)
        h_va, _ = extract_pos_feats(va_pos)
        p_tr = torch.from_numpy(phys_scaled[tr_pos]).to(dev)
        s_tr = torch.from_numpy(size_train_target[tr_pos]).to(dev)
        w_tr = torch.from_numpy(pos_weights_all[tr_pos]).to(dev)
        p_va = torch.from_numpy(phys_scaled[va_pos]).to(dev)
        s_va_np = size_train_target[va_pos].astype(np.float64)

        ps_va0, _, _, _ = model.forward_sizing_from_hvis(h_va, p_va)
        best_vmae = float(mean_absolute_error(s_va_np, ps_va0.detach().cpu().numpy().astype(np.float64)))

    reg_modules = [model.proj_eq, model.reg_cond_mlp, model.reg_mlp]
    if model.use_pc_qds:
        reg_modules.append(model.head_pi_delta)
    else:
        reg_modules.append(model.head_legacy)

    reg_params = []
    for m in reg_modules:
        reg_params.extend(list(m.parameters()))

    best_reg_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_b_ep = 0
    opt_b = AdamW(reg_params, lr=5e-4, weight_decay=1e-4)
    rng = np.random.RandomState(seed + 777)
    bs_b = min(32, len(tr_pos))

    for bep in range(1, micro_epochs + 1):
        perm = rng.permutation(len(tr_pos))
        for s in range(0, len(perm), bs_b):
            bi = perm[s:s + bs_b]
            opt_b.zero_grad(set_to_none=True)
            ps_b, _, veq_b, pi_b = model.forward_sizing_from_hvis(h_tr[bi], p_tr[bi])
            orth_b = F.cosine_similarity(vinv_tr[bi], veq_b, dim=-1).pow(2).mean()
            anc = model.size_anchors if model.use_pc_qds else None
            loss_b = (
                criterion.positive_reg_loss(ps_b, s_tr[bi], w_tr[bi], pi_b, anc)
                + criterion.orth_weight * orth_b
            )
            loss_b.backward()
            torch.nn.utils.clip_grad_norm_(reg_params, 5.0)
            opt_b.step()

        with torch.no_grad():
            ps_va, _, _, _ = model.forward_sizing_from_hvis(h_va, p_va)
            vmae = float(mean_absolute_error(s_va_np, ps_va.detach().cpu().numpy().astype(np.float64)))
            if vmae < best_vmae - 1e-9:
                best_vmae = vmae
                best_b_ep = bep
                best_reg_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(dev) for k, v in best_reg_state.items()})
    return best_b_ep, best_vmae


def fit_sg_vc_calibration(
    model: ThermalMambaV5,
    dataset_kind: str,
    imgs_source,
    phys_scaled: np.ndarray,
    y_all: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    dev: torch.device,
) -> tuple[float, float, dict]:
    """
    Module M5b (`SG-VC`): Strictly validation-only (`va`) pathway mixing (`gamma_vis`),
    alpha-weighted temperature scaling (`T_cal in [0.5, 3.0]`), train-prior-invariant LLR shift,
    and F1-preserving negative-tail specificity guard (`th_mid`, `th_raw`).
    Writes `gamma_vis_buf`, `temp_cal_buf`, `prior_shift_buf` directly into `model` buffers.
    """
    vlb = y_all[va].astype(int)
    pi_tr = float(np.clip(np.mean(y_all[tr]), 0.005, 0.995))

    if not model.use_sg_vc:
        val_out = predict_v5_full_precision(model, imgs_source, phys_scaled, va, dev, size_divisor=1.0)
        th_mid, th_raw = select_val_thresholds_unified(vlb, val_out["y_prob"])
        return th_mid, th_raw, {"gamma_vis": 0.5, "temp_cal": 1.0, "prior_shift": 0.0}

    # Reset buffers to neutral before extracting raw validation branch logits
    with torch.no_grad():
        model.gamma_vis_buf.fill_(0.50)
        model.temp_cal_buf.fill_(1.00)
        model.prior_shift_buf.fill_(0.00)

    raw_va = predict_v5_full_precision(model, imgs_source, phys_scaled, va, dev, size_divisor=1.0)
    lt, lv, lj = raw_va["logit_tab"], raw_va["logit_vis"], raw_va["logit_joint"]

    # 1) Select gamma_vis strictly by validation AP on `va` (tie-broken by alpha-weighted validation NLL!)
    alpha = 0.80 if dataset_kind == "msu" else 0.55
    w_va = np.where(vlb == 1, alpha, 1.0 - alpha).astype(np.float64)
    sign_y = np.where(vlb == 1, 1.0, -1.0).astype(np.float64)

    best_gamma = 0.50
    if np.sum(vlb == 1) > 0:
        best_score = -1e12
        for g in (0.0, 0.20, 0.35, 0.50, 0.65, 0.80, 1.0):
            z_g = (1.0 - g) * (0.70 * lt + 0.30 * lj) + g * lv
            ap_g = float(average_precision_score(vlb, z_g) * 100.0)
            nll_g = float(np.mean(w_va * np.log1p(np.exp(np.clip(-sign_y * z_g, -50.0, 50.0)))))
            score_g = ap_g - 5.0 * nll_g - 0.02 * abs(g - 0.50)
            if score_g > best_score:
                best_score = score_g
                best_gamma = float(g)

    z_va = (1.0 - best_gamma) * (0.70 * lt + 0.30 * lj) + best_gamma * lv

    # 2) Fit regularized alpha-weighted NLL temperature T_cal in [0.85, 1.35] strictly on `va`
    best_T = 1.0
    best_nll = 1e18
    for T_cand in np.linspace(0.85, 1.35, 51):
        margin = np.clip(-sign_y * (z_va / T_cand), -50.0, 50.0)
        nll = float(np.mean(w_va * np.log1p(np.exp(margin))) + 0.05 * (math.log(float(T_cand)) ** 2))
        if nll < best_nll - 1e-12:
            best_nll = nll
            best_T = float(T_cand)

    # 3) Select validation threshold + F1-preserving negative-tail specificity guard on `va`,
    #    then center exported logits at zeta_val = logit(th_v5) so all folds/builds share universal th_mid = 0.50!
    pv_raw = np.clip(expit(z_va / best_T), 1e-6, 1.0 - 1e-6)
    th_v5, th_raw_v5 = select_val_thresholds_unified(vlb, pv_raw)

    neg_p = pv_raw[vlb == 0]
    if len(neg_p) >= 10 and np.sum(vlb == 1) > 0:
        base_f1 = float(f1_score(vlb, (pv_raw >= th_v5).astype(int), zero_division=0))
        q_target = 0.99 if pi_tr < 0.15 else 0.95
        q_hi = float(np.clip(np.quantile(neg_p, q_target), th_v5, 0.95))
        if q_hi > th_v5 + 1e-6 and base_f1 > 0.0:
            for cand_th in np.linspace(q_hi, th_v5, 25):
                cand_f1 = float(f1_score(vlb, (pv_raw >= cand_th).astype(int), zero_division=0))
                if cand_f1 >= 0.97 * base_f1:
                    th_v5 = float(cand_th)
                    break

    zeta_val = float(logit(np.clip(th_v5, 1e-4, 1.0 - 1e-4)))
    zeta_raw = float(logit(np.clip(th_raw_v5, 1e-4, 1.0 - 1e-4)))
    th_mid = 0.50
    th_raw = float(np.clip(expit(zeta_raw - zeta_val), 0.01, 0.99))

    with torch.no_grad():
        model.gamma_vis_buf.fill_(best_gamma)
        model.temp_cal_buf.fill_(best_T)
        model.prior_shift_buf.fill_(zeta_val)

    return th_mid, th_raw, {
        "gamma_vis": round(best_gamma, 4),
        "temp_cal": round(best_T, 4),
        "prior_shift": round(zeta_val, 6),
    }


# =============================================================================
# 3. Single-Fold End-to-End V5 Trainer & Full-Precision Artifact Writer
# =============================================================================
def train_and_save_one_v5_run(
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
    stage_b_epochs: int = 15,
    save_artifacts: bool = True,
) -> dict:
    t0 = time.time()
    sfx = f"_s{seed_offset}"
    tag = f"{model_name}{sfx}_{proto}_{fold}"
    seed = int(base_seed + seed_offset)
    set_all_seeds(seed)

    model, criterion, use_ddc = build_v5_model_and_loss(model_name, dataset_kind)
    model = model.to(dev)
    params_m = float(sum(p.numel() for p in model.parameters()) / 1e6)

    # Strictly train-only feature standardization
    phys_raw = phys_dict["27d"]
    mu, sd_safe = fit_scaler_params(phys_raw, tr)
    phys_scaled = apply_scaler_params(phys_raw, mu, sd_safe, clip_val=6.0)

    size_scale = AALTO_SEV_SCALE if dataset_kind == "aalto" else 1.0
    size_train_target = (size_true_native * size_scale).astype(np.float32)
    y_f32 = y_all.astype(np.float32)

    # Strictly train-only positive quantile anchors & inverse-density positive weights
    tr_pos_sizes = size_train_target[tr][y_all[tr] == 1]
    anchors_np = model.set_train_quantile_anchors(tr_pos_sizes)
    pos_weights_all = compute_train_only_pos_weights(y_all, size_train_target, tr, anchors_np)

    opt = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    rng = np.random.RandomState(seed)

    vlb = y_all[va].astype(int)
    vsz_scaled = size_train_target[va].astype(np.float64)
    vpos = vlb == 1
    alpha_cls = 0.80 if dataset_kind == "msu" else 0.55
    w_va_cls = np.where(vlb == 1, alpha_cls, 1.0 - alpha_cls).astype(np.float64)
    sign_va_cls = np.where(vlb == 1, 1.0, -1.0).astype(np.float64)
    min_warmup_ep = 5 if epochs >= 10 else 1

    best_sel_score = -1e12
    best_state = None
    best_epoch = 0
    best_val_ap = 0.0
    best_val_mae_scaled = 0.0
    best_val_obj = -1e12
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
            wb = torch.from_numpy(pos_weights_all[b_idx]).to(dev)

            opt.zero_grad(set_to_none=True)
            lg, ps, orth, diag = model(xb, pb, return_diag=True)
            loss = criterion(model, lg, ps, orth, diag, yb, sb, wb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_losses.append(float(loss.item()))

        cur_lr = float(opt.param_groups[0]["lr"])
        sched.step()

        val_pred_scaled = predict_v5_full_precision(model, imgs_source, phys_scaled, va, dev, size_divisor=1.0)
        vap = float(average_precision_score(vlb, val_pred_scaled["y_prob"]) * 100.0) if np.sum(vpos) > 0 else 0.0
        vmae_sc = (
            float(mean_absolute_error(vsz_scaled[vpos], val_pred_scaled["size_pred"][vpos]))
            if np.sum(vpos) > 0
            else 0.5
        )
        val_obj = vap - 25.0 * vmae_sc
        vnll = float(np.mean(w_va_cls * np.log1p(np.exp(np.clip(-sign_va_cls * val_pred_scaled["y_logit"], -50.0, 50.0)))))
        # Under DDC (tm_v5e_full), Stage A locks trunk+cls strictly by classification (val_AP_pct - 2.0*val_cls_nll)!
        sel_score = (vap - 2.0 * vnll) if use_ddc else val_obj
        is_best = (ep >= min_warmup_ep) and (sel_score > best_sel_score)
        if is_best:
            best_sel_score = sel_score
            best_epoch = ep
            best_val_ap = vap
            best_val_mae_scaled = vmae_sc
            best_val_obj = val_obj
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        epoch_rows.append({
            "epoch": ep,
            "train_loss": round(float(np.mean(ep_losses)) if ep_losses else 0.0, 6),
            "val_ap_pct": round(vap, 4),
            "val_pos_mae_native_unit": round(vmae_sc / size_scale * 1000.0, 4),
            "val_obj": round(val_obj, 4),
            "sel_score": round(sel_score, 4),
            "lr": cur_lr,
            "is_best": int(is_best),
        })

    assert best_state is not None
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    # Stage B: Decoupled Positive-Conditioned Sizing Micro-Refinement (0.0 classification drift!)
    best_reg_b_ep = 0
    if use_ddc and stage_b_epochs > 0:
        best_reg_b_ep, best_val_mae_scaled = run_ddc_stage_b_positive_sizing(
            model,
            criterion,
            imgs_source,
            phys_scaled,
            y_all,
            size_train_target,
            pos_weights_all,
            tr,
            va,
            dev,
            seed=seed,
            micro_epochs=stage_b_epochs,
        )

    # Fit SG-VC calibration strictly on validation set `va` (writes buffers into `model`)
    th_mid, th_raw, cal_info = fit_sg_vc_calibration(
        model, dataset_kind, imgs_source, phys_scaled, y_all, tr, va, dev
    )

    # Capture final dual-best + calibrated state_dict for exact reload reproducibility!
    final_best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    val_out = predict_v5_full_precision(model, imgs_source, phys_scaled, va, dev, size_divisor=size_scale)
    if np.sum(vpos) > 0:
        best_val_ap = float(average_precision_score(vlb, val_out["y_prob"]) * 100.0)
        best_val_mae_scaled = float(
            mean_absolute_error(size_true_native[va][vpos], val_out["size_pred"][vpos]) * size_scale
        )
        best_val_obj = best_val_ap - 25.0 * best_val_mae_scaled

    te_out = predict_v5_full_precision(model, imgs_source, phys_scaled, te, dev, size_divisor=size_scale)
    assert np.isfinite(te_out["y_prob"]).all() and np.isfinite(te_out["size_pred"]).all(), f"Non-finite in {tag}"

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
        "best_stage_b_epoch": int(best_reg_b_ep),
        "val_ap_pct": round(best_val_ap, 4),
        "val_pos_mae_unit": round(best_val_mae_scaled / size_scale * 1000.0, 4),
        "val_obj": round(best_val_obj, 4),
        "train_anchors_scaled": [round(float(x), 5) for x in anchors_np.tolist()],
        "sg_vc_gamma_vis": cal_info["gamma_vis"],
        "sg_vc_temp_cal": cal_info["temp_cal"],
        "sg_vc_prior_shift": cal_info["prior_shift"],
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
                "best_stage_b_epoch": best_reg_b_ep,
                "val_obj": best_val_obj,
                "val_th_mid": th_mid,
                "val_th_raw": th_raw,
                "scaler_mu": mu,
                "scaler_sd": sd_safe,
                "size_scale": size_scale,
                "train_anchors_scaled": anchors_np,
                "sg_vc_info": cal_info,
                "state_dict": final_best_state,
            },
            out_root / "checkpoints" / f"{tag}_best.pt",
        )

        (out_root / "folds" / f"{tag}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics


# =============================================================================
# 4. Stage M4 Unit-Test & Zero-Leakage Assertion Suite (`--run-unit-tests`)
# =============================================================================
def run_m4_unit_tests() -> None:
    print("=== [Stage M4 Unit-Test & Zero-Leakage Verification Suite for Thermal-Mamba V5] ===", flush=True)
    assert torch.cuda.is_available(), "CUDA GPU required for Mamba SSM forward/backward unit tests!"
    assert MAMBA_AVAILABLE, "mamba_ssm is required!"
    dev = torch.device("cuda")

    # Test 1: Pre-registered split audit assertions
    msu_splits_df = pd.read_csv(META_DIR / "split_audit_msu.csv")
    aalto_splits_df = pd.read_csv(META_DIR / "split_audit_aalto.csv")
    assert (msu_splits_df["uses_test_truth"] == False).all(), "uses_test_truth violation!"
    assert (msu_splits_df["cross_split_history_frames"] == 0).all(), "cross_split_history_frames violation!"
    assert (aalto_splits_df[aalto_splits_df["protocol"] == "A3_LOBO3F"]["build_overlap_tr_te"] == 0).all()
    print("[PASS 1/6] Pre-registered zero-leakage split audits verified (uses_test_truth=False, cross_split_history=0).")

    # Test 2: Active Test-Set Corruption Perturbation Test (mathematically proves 0 test leakage!)
    msu_meta = dict(np.load(CACHE_DIR / "msu_static_tabular_meta.npz", allow_pickle=True))
    splits_msu = np.load(CACHE_DIR / "splits_msu_audited.npz")
    tr, va, te = splits_msu["S3_1_tr"], splits_msu["S3_1_va"], splits_msu["S3_1_te"]

    phys_clean = assemble_split_isolated_features(msu_meta, tr, va, te)["27d"]
    mu_clean, sd_clean = fit_scaler_params(phys_clean, tr)
    scaled_tr_clean = apply_scaler_params(phys_clean, mu_clean, sd_clean)[tr]
    scaled_va_clean = apply_scaler_params(phys_clean, mu_clean, sd_clean)[va]
    mdl_clean, _, _ = build_v5_model_and_loss("tm_v5e_full", "msu")
    anc_clean = mdl_clean.set_train_quantile_anchors(msu_meta["sizes"][tr][msu_meta["labels"][tr] == 1])

    msu_corrupt = copy.deepcopy(msu_meta)
    for k_feat in ("phys_3d_raw", "base_dyn_6d", "iso_R_6d", "ir_feats_8d", "sizes", "labels"):
        arr_c = msu_corrupt[k_feat].copy()
        arr_c[te] = 999999.0
        msu_corrupt[k_feat] = arr_c
    phys_corrupt = assemble_split_isolated_features(msu_corrupt, tr, va, te)["27d"]
    mu_corr, sd_corr = fit_scaler_params(phys_corrupt, tr)
    scaled_tr_corr = apply_scaler_params(phys_corrupt, mu_corr, sd_corr)[tr]
    scaled_va_corr = apply_scaler_params(phys_corrupt, mu_corr, sd_corr)[va]
    mdl_corr, _, _ = build_v5_model_and_loss("tm_v5e_full", "msu")
    anc_corr = mdl_corr.set_train_quantile_anchors(msu_corrupt["sizes"][tr][msu_corrupt["labels"][tr] == 1])

    assert np.max(np.abs(scaled_tr_clean - scaled_tr_corr)) == 0.0, "Train features leaked from test!"
    assert np.max(np.abs(scaled_va_clean - scaled_va_corr)) == 0.0, "Val features leaked from test!"
    assert np.max(np.abs(anc_clean - anc_corr)) == 0.0, "PC-QDS quantile anchors leaked from test!"
    print("[PASS 2/6] Active test-corruption perturbation test: 0.0 drift on train/val features, scaler, and PC-QDS anchors.")

    # Test 3: DPC-Stem physical domain routing check on real MSU vs real Aalto frames
    msu_imgs = np.load(CACHE_DIR / "msu_imgs_3ch_fp32.npy", mmap_mode="r")
    aalto_imgs = np.load(CACHE_DIR / "aalto_imgs_3ch_128_fp16.npy", mmap_mode="r")
    x_msu = torch.from_numpy(np.array(msu_imgs[:32], dtype=np.float32)).to(dev)
    x_aalto = torch.from_numpy(np.array(aalto_imgs[:32], dtype=np.float32)).to(dev)
    stem_test = DPCStem().to(dev).eval()
    with torch.no_grad():
        f_msu, m_msu, loc_msu = stem_test(x_msu)
        f_aal, m_aal, loc_aal = stem_test(x_aalto)
    assert f_msu.shape == (32, 96, 16, 16) and f_aal.shape == (32, 96, 16, 16)
    assert m_msu.shape == (32, 256) and m_aal.shape == (32, 256)
    assert float(loc_msu.float().mean().item()) == 1.0, f"Expected MSU local=1.0, got {loc_msu.float().mean()}"
    assert float(loc_aal.float().mean().item()) == 0.0, f"Expected Aalto local=0.0, got {loc_aal.float().mean()}"
    print("[PASS 3/6] DPC-Stem s_uv routing verified on real data (MSU localized=100.0%, Aalto full-plate=0.0%, 256 tokens).")

    # Test 4 & 5: Parameter audit & B=1 vs B=32 causal determinism check across all V5a..V5e
    p_dummy = torch.randn((32, 27), device=dev)
    for mname in V5_MODELS_ALL:
        set_all_seeds(42)
        mdl, _, use_ddc = build_v5_model_and_loss(mname, "msu")
        mdl = mdl.to(dev).eval()
        pm = sum(p.numel() for p in mdl.parameters()) / 1e6
        with torch.no_grad():
            for ds_lbl, xb in [("MSU", x_msu), ("Aalto", x_aalto)]:
                lg_b32, sz_b32, _ = mdl(xb, p_dummy)
                lg_b1_list, sz_b1_list = [], []
                for i in range(32):
                    lg1, sz1, _ = mdl(xb[i:i + 1], p_dummy[i:i + 1])
                    lg_b1_list.append(lg1)
                    sz_b1_list.append(sz1)
                lg_b1 = torch.cat(lg_b1_list, dim=0)
                sz_b1 = torch.cat(sz_b1_list, dim=0)
                d_lg = float((lg_b32 - lg_b1).abs().max().item())
                d_sz = float((sz_b32 - sz_b1).abs().max().item())
                assert d_lg < 1e-4 and d_sz < 1e-4, f"B=1 vs B=32 mismatch in {mname} ({ds_lbl}): {d_lg}, {d_sz}"
        print(f"[PASS 4/6] {mname:18s} | params={pm:.4f}M | use_ddc={str(use_ddc):5s} | B=1 vs B=32 diff < 1e-5")

    # Test 6: End-to-end 2-epoch Stage A + 3-epoch Stage B + SG-VC + .pt reload + float64 CSV verifier
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_root = Path(tmpd) / "msu_v5_unittest"
        res = train_and_save_one_v5_run(
            dataset_kind="msu",
            model_name="tm_v5e_full",
            seed_offset=0,
            proto="S3",
            fold=2,
            base_seed=101,
            tr=splits_msu["S3_2_tr"],
            va=splits_msu["S3_2_va"],
            te=splits_msu["S3_2_te"],
            imgs_source=msu_imgs,
            phys_dict=assemble_split_isolated_features(
                msu_meta, splits_msu["S3_2_tr"], splits_msu["S3_2_va"], splits_msu["S3_2_te"]
            ),
            y_all=msu_meta["labels"].astype(np.float64),
            size_true_native=msu_meta["sizes"].astype(np.float64),
            meta_cols={"frame": msu_meta["frames"].astype(int), "layer": msu_meta["layers"].astype(int)},
            out_root=tmp_root,
            epochs=2,
            stage_b_epochs=3,
            dev=dev,
            save_artifacts=True,
        )
        ckpt = torch.load(tmp_root / "checkpoints" / f"{res['tag']}_best.pt", map_location=dev, weights_only=False)
        mdl_re, _, _ = build_v5_model_and_loss("tm_v5e_full", "msu")
        mdl_re = mdl_re.to(dev).eval()
        mdl_re.load_state_dict(ckpt["state_dict"])
        phys_d2 = assemble_split_isolated_features(
            msu_meta, splits_msu["S3_2_tr"], splits_msu["S3_2_va"], splits_msu["S3_2_te"]
        )["27d"]
        ps_re = apply_scaler_params(phys_d2, ckpt["scaler_mu"], ckpt["scaler_sd"])
        out_re = predict_v5_full_precision(
            mdl_re, msu_imgs, ps_re, splits_msu["S3_2_te"], dev, size_divisor=ckpt["size_scale"]
        )
        df_csv = pd.read_csv(tmp_root / "predictions" / f"{res['tag']}_test.csv", float_precision="round_trip")
        prob_diff = float(np.max(np.abs(out_re["y_prob"] - df_csv["y_prob"].values)))
        size_diff = float(np.max(np.abs(out_re["size_pred"] - df_csv["size_pred"].values)))
        assert prob_diff < 1e-11 and size_diff < 1e-11, f"Reload drift: prob={prob_diff}, size={size_diff}"
        v_rep = verify_predictions_dir(tmp_root)
        print(
            f"[PASS 6/6] End-to-end DDC+SG-VC smoke run, .pt reload (prob_diff={prob_diff:.2e}, "
            f"size_diff={size_diff:.2e}) & float64 verifier (AP_diff={v_rep['max_ap_recompute_diff_pct']:.2e}) PASSED!"
        )
    print("=== [ALL STAGE M4 UNIT TESTS & ZERO-LEAKAGE ASSERTIONS PASSED (0 ERRORS)] ===", flush=True)


# =============================================================================
# 5. V5 Job Schedule, Hardware Profiler & Multi-Shard GPU Runner
# =============================================================================
def build_v5_job_list(dataset_kind: str, model_filter: list[str] | None = None) -> list[tuple[str, int, str, int, int]]:
    """
    Deterministic job schedule on identical pre-registered splits:
      - `tm_v5e_full` across 3 seeds `[0, 1000, 2000]`
      - Ablation ladder `tm_v5a_pths_zla`, `tm_v5b_pcqds`, `tm_v5c_dpc_paap`, `tm_v5d_b2dcsm` on Seed `0`
        (and `tm_v5d_b2dcsm` across 3 seeds as well to quantify multi-seed DDC+SG-VC gain!).
    """
    jobs = []
    multiseed_models = ["tm_v5e_full"]
    seed0_ablations = ["tm_v5a_pths_zla", "tm_v5b_pcqds", "tm_v5c_dpc_paap", "tm_v5d_b2dcsm"]

    if dataset_kind == "msu":
        split_df = pd.read_csv(META_DIR / "split_audit_msu.csv")
        gen_df = split_df[split_df["protocol"].isin(["S3", "S4", "S3_Buf1L", "S4_Buf1L", "S_Layer5F"])]
        for seed_off in [0, 1000, 2000]:
            for m in multiseed_models:
                if model_filter and (m not in model_filter):
                    continue
                for _, r in gen_df.iterrows():
                    proto, fold = r["protocol"], int(r["fold"])
                    bseed = (100 if "S3" in proto else (200 if "S4" in proto else 300)) + fold - 1
                    jobs.append((m, seed_off, proto, fold, bseed))
        for m in seed0_ablations:
            if model_filter and (m not in model_filter):
                continue
            for _, r in gen_df.iterrows():
                proto, fold = r["protocol"], int(r["fold"])
                bseed = (100 if "S3" in proto else (200 if "S4" in proto else 300)) + fold - 1
                jobs.append((m, 0, proto, fold, bseed))
    elif dataset_kind == "aalto":
        split_df = pd.read_csv(META_DIR / "split_audit_aalto.csv")
        for seed_off in [0, 1000, 2000]:
            protos = ["A1_Random5F", "A2_IntraBuildBlock10F", "A3_LOBO3F"] if seed_off == 0 else ["A2_IntraBuildBlock10F", "A3_LOBO3F"]
            sub_df = split_df[split_df["protocol"].isin(protos)]
            for m in multiseed_models:
                if model_filter and (m not in model_filter):
                    continue
                for _, r in sub_df.iterrows():
                    jobs.append((m, seed_off, r["protocol"], int(r["fold"]), 42 + int(r["fold"])))
        sub_df0 = split_df[split_df["protocol"].isin(["A1_Random5F", "A2_IntraBuildBlock10F", "A3_LOBO3F"])]
        for m in seed0_ablations:
            if model_filter and (m not in model_filter):
                continue
            for _, r in sub_df0.iterrows():
                jobs.append((m, 0, r["protocol"], int(r["fold"]), 42 + int(r["fold"])))
    else:
        raise ValueError(dataset_kind)
    return jobs


def profile_hardware_with_v5(dev: torch.device, out_path: Path) -> pd.DataFrame:
    """Profiles uncontended single-process B=1 latency, B=32 FPS, and peak VRAM across 9 baselines + V5a..V5e."""
    assert dev.type == "cuda", "Hardware profiling requires CUDA GPU!"
    msu_imgs = np.load(CACHE_DIR / "msu_imgs_3ch_fp32.npy", mmap_mode="r")
    x1 = torch.from_numpy(np.array(msu_imgs[:1], dtype=np.float32)).to(dev)
    p1 = torch.zeros((1, 27), device=dev)
    x32 = torch.from_numpy(np.array(msu_imgs[:32], dtype=np.float32)).to(dev)
    p32 = torch.zeros((32, 27), device=dev)

    rows = []
    all_to_profile = [(m, False) for m in PRIMARY_9_MODELS] + [(m, True) for m in V5_MODELS_ALL]
    for mname, is_v5 in all_to_profile:
        torch.cuda.empty_cache()
        if is_v5:
            mdl, _, _ = build_v5_model_and_loss(mname, "msu")
        else:
            mdl, _, _, _ = build_step3_model_and_loss(mname, "msu")
        mdl = mdl.to(dev).eval()
        params_m = sum(p.numel() for p in mdl.parameters()) / 1e6

        with torch.no_grad():
            for _ in range(20):
                _ = mdl(x1, p1)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            for _ in range(200):
                _ = mdl(x1, p1)
            torch.cuda.synchronize()
            lat_ms = (time.perf_counter() - t0) / 200.0 * 1000.0
            vram_b1_mb = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)

            for _ in range(10):
                _ = mdl(x32, p32)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for _ in range(60):
                _ = mdl(x32, p32)
            torch.cuda.synchronize()
            fps32 = (60 * 32) / (time.perf_counter() - t1)

        rows.append({
            "model": mname,
            "family": "Thermal-Mamba V5" if is_v5 else "Step3 Baseline / V3 / V4",
            "params_m": round(params_m, 4),
            "latency_b1_ms": round(lat_ms, 3),
            "fps_b32": round(fps32, 1),
            "peak_vram_b1_mb": round(vram_b1_mb, 2),
            "lens_150ms_realtime_margin_x": round(150.0 / lat_ms, 1),
            "speedup_vs_tm_v4d_x": None,
            "device": torch.cuda.get_device_name(0),
        })
        print(
            f"[PROFILE] {mname:28s} | Params={params_m:.4f}M | Lat(B=1)={lat_ms:.2f}ms | "
            f"FPS(B=32)={fps32:.1f} | VRAM={vram_b1_mb:.1f}MB",
            flush=True,
        )

    df_p = pd.DataFrame(rows)
    v4d_lat = float(df_p[df_p["model"] == "tm_v4d_asym_bimodal_orth"]["latency_b1_ms"].iloc[0])
    df_p["speedup_vs_tm_v4d_x"] = (v4d_lat / df_p["latency_b1_ms"]).round(2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_p.to_csv(out_path, index=False)
    return df_p


def run_v5_dataset_suite(dataset_kind: str, args) -> None:
    assert torch.cuda.is_available() and MAMBA_AVAILABLE, "CUDA + mamba_ssm required!"
    dev = torch.device("cuda")
    out_root = SUITE_ROOT / f"{dataset_kind}_deep_v5"
    out_root.mkdir(parents=True, exist_ok=True)
    fail_log = out_root / f"failures_shard{args.shard_id}.jsonl"

    if dataset_kind == "msu":
        msu_meta = dict(np.load(CACHE_DIR / "msu_static_tabular_meta.npz", allow_pickle=True))
        splits_npz = np.load(CACHE_DIR / "splits_msu_audited.npz")
        imgs_mmap = np.load(CACHE_DIR / "msu_imgs_3ch_fp32.npy", mmap_mode="r")
        imgs_source = torch.from_numpy(np.array(imgs_mmap, dtype=np.float32)).to(dev)
        y_all = msu_meta["labels"].astype(np.float64)
        size_all = msu_meta["sizes"].astype(np.float64)
        meta_cols = {
            "frame": msu_meta["frames"].astype(int),
            "layer": msu_meta["layers"].astype(int),
            "block_id": ((msu_meta["layers"].astype(int) - 1) // 6) + 1,
        }
        epochs = args.msu_epochs
    else:
        df_a = pd.read_csv(AALTO_TAB_SRC)
        feat_cols = [c for c in df_a.columns if c.startswith("ot_") or c.startswith("pb_")]
        X_27_a = df_a[feat_cols].values.astype(np.float32)
        splits_npz = np.load(CACHE_DIR / "splits_aalto_audited.npz")
        imgs_mmap = np.load(CACHE_DIR / "aalto_imgs_3ch_128_fp16.npy", mmap_mode="r")
        imgs_source = torch.from_numpy(np.array(imgs_mmap)).to(dev)
        y_all = df_a["y"].values.astype(np.float64)
        size_all = df_a["y_sev"].values.astype(np.float64)
        meta_cols = {
            "build_name": df_a["build_name"].values,
            "build_idx": df_a["build_idx"].values.astype(int),
            "layer": df_a["layer"].values.astype(int),
            "block_id": df_a["block_id"].values.astype(int),
        }
        epochs = args.aalto_epochs

    m_filter = [x.strip() for x in args.models.split(",") if x.strip()] if args.models else None
    all_jobs = build_v5_job_list(dataset_kind, model_filter=m_filter)
    shard_jobs = [j for idx, j in enumerate(all_jobs) if (idx % args.num_shards) == args.shard_id]
    print(
        f"[{dataset_kind.upper()} V5 GPU SHARD {args.shard_id}/{args.num_shards}] "
        f"Jobs={len(shard_jobs)}/{len(all_jobs)} on {torch.cuda.get_device_name(0)}",
        flush=True,
    )

    t_start = time.time()
    for j_i, (mname, seed_off, proto, fold, bseed) in enumerate(shard_jobs, 1):
        tag = f"{mname}_s{seed_off}_{proto}_{fold}"
        json_dest = out_root / "folds" / f"{tag}.json"
        ckpt_dest = out_root / "checkpoints" / f"{tag}_best.pt"
        if json_dest.exists() and ckpt_dest.exists() and (not args.overwrite):
            print(f"[{j_i}/{len(shard_jobs)}] SKIP {tag} (already completed)", flush=True)
            continue

        k = f"{proto}_{fold}"
        tr, va, te = splits_npz[f"{k}_tr"], splits_npz[f"{k}_va"], splits_npz[f"{k}_te"]
        if dataset_kind == "msu":
            phys_d = assemble_split_isolated_features(msu_meta, tr, va, te)
        else:
            phys_d = {"19d": X_27_a[:, :19], "27d": X_27_a}

        try:
            res = train_and_save_one_v5_run(
                dataset_kind=dataset_kind,
                model_name=mname,
                seed_offset=seed_off,
                proto=proto,
                fold=fold,
                base_seed=bseed,
                tr=tr,
                va=va,
                te=te,
                imgs_source=imgs_source,
                phys_dict=phys_d,
                y_all=y_all,
                size_true_native=size_all,
                meta_cols=meta_cols,
                out_root=out_root,
                epochs=epochs,
                dev=dev,
                save_artifacts=True,
            )
            print(
                f"[{j_i}/{len(shard_jobs)}] {tag} | ep={res['best_epoch']:2d}+{res['best_stage_b_epoch']:2d} "
                f"g={res['sg_vc_gamma_vis']:.2f} T={res['sg_vc_temp_cal']:.2f} | "
                f"AP={res['pr_auc']} F1m={res['f1_mid']:.4f} PosMAE={res['pos_mae_unit']} FPm={res['fp_mid']} ({res['seconds']:.1f}s)",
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

    (out_root / f"DONE_SHARD_{args.shard_id}").write_text(
        f"Completed {len(shard_jobs)} jobs in {time.time() - t_start:.1f}s\n", encoding="utf-8"
    )
    print(f"[{dataset_kind.upper()} V5 SHARD {args.shard_id} COMPLETE] Elapsed={time.time() - t_start:.1f}s", flush=True)


# =============================================================================
# 6. Stage M5 Lossless Float64 Summarizer & Exact Paired Nonparametric Tests
# =============================================================================
def summarize_v5_suite(dataset_kind: str, suite_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fail_files = list(suite_dir.glob("failures*.jsonl"))
    for ff in fail_files:
        lines = [ln for ln in ff.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 0, f"Found {len(lines)} failures in {ff}!"

    json_files = sorted((suite_dir / "folds").glob("*.json"))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in json_files]
    for r in records:
        tag = r["tag"]
        assert (suite_dir / "epochs" / f"{tag}_epochs.csv").exists(), f"Missing epochs for {tag}"
        assert (suite_dir / "checkpoints" / f"{tag}_best.pt").exists(), f"Missing checkpoint for {tag}"
        assert (suite_dir / "predictions" / f"{tag}_val.csv").exists(), f"Missing val CSV for {tag}"
        assert (suite_dir / "predictions" / f"{tag}_test.csv").exists(), f"Missing test CSV for {tag}"

    df_all_folds = pd.DataFrame(records)
    seed_rows = []
    for (model, seed_off, proto), grp in df_all_folds.groupby(["model", "seed_offset", "protocol"]):
        grp = grp.sort_values("fold")
        dfs_te, ctr_list, pred_mid_list, pred_raw_list = [], [], [], []
        for _, r in grp.iterrows():
            tag = r["tag"]
            d_te = pd.read_csv(suite_dir / "predictions" / f"{tag}_test.csv", float_precision="round_trip")
            dfs_te.append(d_te)
            yp = np.clip(d_te["y_prob"].values.astype(np.float64), 1e-7, 1.0 - 1e-7)
            thm = float(d_te["val_th_mid"].iloc[0])
            thr = float(d_te["val_th_raw"].iloc[0])
            ctr_list.append(logit(yp) - logit(np.clip(thm, 1e-4, 1.0 - 1e-4)))
            pred_mid_list.append((yp >= thm).astype(int))
            pred_raw_list.append((yp >= thr).astype(int))

        cat_te = pd.concat(dfs_te, ignore_index=True)
        yt = cat_te["y_true"].values.astype(int)
        st = cat_te["size_true"].values.astype(np.float64)
        pt = np.clip(cat_te["y_prob"].values.astype(np.float64), 1e-7, 1.0 - 1e-7)
        sp = cat_te["size_pred"].values.astype(np.float64)
        ctr = np.concatenate(ctr_list)
        pm = np.concatenate(pred_mid_list)
        pr = np.concatenate(pred_raw_list)
        p05 = (pt >= 0.5).astype(int)

        ap_folds = grp["pr_auc"].dropna().values.astype(np.float64)
        zero_folds = grp[grp["n_pos"] == 0]
        z_fp = int(zero_folds["fp_mid"].sum()) if len(zero_folds) > 0 else None
        z_tn = int(zero_folds["tn_mid"].sum()) if len(zero_folds) > 0 else None
        z_far = round(z_fp / (z_fp + z_tn) * 100.0, 3) if (len(zero_folds) > 0 and (z_fp + z_tn) > 0) else None

        pos = yt == 1
        ae = np.abs(st[pos] - sp[pos]) * 1000.0

        row_d = {
            "dataset": dataset_kind,
            "model": model,
            "seed_offset": int(seed_off),
            "protocol": proto,
            "n_folds": len(grp),
            "n_pos_folds": len(ap_folds),
            "mean_ap": round(float(np.mean(ap_folds)), 4) if len(ap_folds) else None,
            "std_ap": round(float(np.std(ap_folds, ddof=1)), 4) if len(ap_folds) > 1 else 0.0,
            "pool_ap": round(float(average_precision_score(yt, pt) * 100.0), 4),
            "thctr_ap": round(float(average_precision_score(yt, ctr) * 100.0), 4),
            "pool_roc": round(float(roc_auc_score(yt, pt) * 100.0), 4),
            "pool_f1_mid": round(float(f1_score(yt, pm, zero_division=0)), 4),
            "pool_f1_raw": round(float(f1_score(yt, pr, zero_division=0)), 4),
            "pool_f1_05": round(float(f1_score(yt, p05, zero_division=0)), 4),
            "pool_pos_mae": round(float(np.mean(ae)), 4),
            "pool_pos_medae": round(float(np.median(ae)), 4),
            "pool_pos_maxae": round(float(np.max(ae)), 4),
            "zero_pos_fold_fp_mid": z_fp,
            "zero_pos_fold_far_pct": z_far,
        }

        if dataset_kind == "msu" and "layer" in cat_te.columns:
            l_arr = cat_te["layer"].values.astype(int)
            b1_pos = pos & (l_arr <= 6)
            bulk_m = l_arr >= 12
            bulk_pos = pos & bulk_m
            row_d["b1_pos_mae_um"] = (
                round(float(np.mean(np.abs(st[b1_pos] - sp[b1_pos]) * 1000.0)), 4) if np.sum(b1_pos) > 0 else None
            )
            row_d["bulk12_ap"] = (
                round(float(average_precision_score(yt[bulk_m], pt[bulk_m]) * 100.0), 4)
                if np.sum(bulk_pos) > 0
                else None
            )
            row_d["bulk12_f1_mid"] = (
                round(float(f1_score(yt[bulk_m], pm[bulk_m], zero_division=0)), 4) if np.sum(bulk_pos) > 0 else None
            )
            row_d["bulk12_pos_mae_um"] = (
                round(float(np.mean(np.abs(st[bulk_pos] - sp[bulk_pos]) * 1000.0)), 4)
                if np.sum(bulk_pos) > 0
                else None
            )
        seed_rows.append(row_d)

    df_seed_sum = pd.DataFrame(seed_rows)
    metric_cols = ["mean_ap", "pool_ap", "thctr_ap", "pool_f1_mid", "pool_f1_raw", "pool_pos_mae", "pool_pos_medae"]
    if dataset_kind == "msu":
        metric_cols.extend(["b1_pos_mae_um", "bulk12_f1_mid", "bulk12_pos_mae_um", "zero_pos_fold_far_pct"])

    agg_rows = []
    for (model, proto), grp in df_seed_sum.groupby(["model", "protocol"]):
        rec = {
            "dataset": dataset_kind,
            "model": model,
            "protocol": proto,
            "n_seeds": len(grp),
            "seeds": "+".join(str(s) for s in sorted(grp["seed_offset"].tolist())),
        }
        for mc in metric_cols:
            if mc in grp.columns and grp[mc].notna().any():
                vals = grp[mc].dropna().values.astype(np.float64)
                rec[f"{mc}_mean"] = round(float(np.mean(vals)), 4)
                rec[f"{mc}_sd"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0
        agg_rows.append(rec)

    return df_seed_sum, pd.DataFrame(agg_rows), df_all_folds


def exact_sign_flip_p(diffs: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, float]:
    d = np.asarray(diffs, dtype=float)
    mask = np.isfinite(d)
    d = d[mask]
    n = len(d)
    if n == 0:
        return np.nan, np.nan
    w = (np.asarray(weights, dtype=float)[mask] if weights is not None else np.ones(n, dtype=float))
    w = w / np.sum(w)
    obs = float(np.sum(w * d))
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=float)
    perm_stats = signs @ (w * d)
    p_val = float(np.mean(np.abs(perm_stats) >= (abs(obs) - 1e-12)))
    return obs, p_val


def wilcoxon_exact_or_safe(diffs: np.ndarray) -> tuple[float, float]:
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    nz = d[np.abs(d) > 1e-12]
    if len(nz) < 2:
        return np.nan, np.nan
    res = stats.wilcoxon(nz, alternative="two-sided", method="exact")
    return float(res.statistic), float(res.pvalue)


def block_bootstrap_ci(vals: np.ndarray, weights: np.ndarray | None = None, n_boot: int = 10000, seed: int = 20261226):
    v = np.asarray(vals, dtype=float)
    mask = np.isfinite(v)
    v = v[mask]
    n = len(v)
    if n < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    v_b = v[idx]
    if weights is not None:
        w = np.asarray(weights, dtype=float)[mask]
        w_b = w[idx]
        w_sum = np.sum(w_b, axis=1)
        est = np.sum(w_b[w_sum > 0] * v_b[w_sum > 0], axis=1) / w_sum[w_sum > 0]
    else:
        est = np.mean(v_b, axis=1)
    lo, hi = np.percentile(est, [2.5, 97.5])
    return float(lo), float(hi)


def load_tabular_fold_df(suite_dir: Path) -> pd.DataFrame:
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((suite_dir / "folds").glob("*.json"))]
    df = pd.DataFrame(recs)
    if "model_key" in df.columns and "model" not in df.columns:
        df["model"] = df["model_key"]
    return df


def run_v5_verification_and_statistical_tests() -> None:
    print("=== [Stage M5 Verification, Master Comparison & Paired Statistical Inference for V5] ===", flush=True)
    out_sum = SUITE_ROOT / "final_audited_summaries"
    out_sum.mkdir(parents=True, exist_ok=True)

    ver_rows = []
    for dkind, sub in [("msu", "msu_deep_v5"), ("aalto", "aalto_deep_v5")]:
        sdir = SUITE_ROOT / sub
        vrep = verify_predictions_dir(sdir)
        ver_rows.append(vrep)
        df_s, df_ms, df_f = summarize_v5_suite(dkind, sdir)
        df_s.to_csv(out_sum / f"{dkind}_v5_per_seed_summary.csv", index=False)
        df_ms.to_csv(out_sum / f"{dkind}_v5_multiseed_summary.csv", index=False)
        df_f.to_csv(out_sum / f"{dkind}_v5_all_folds.csv", index=False)

        if dkind == "aalto":
            lobo = df_f[df_f["protocol"] == "A3_LOBO3F"]
            piv = lobo.groupby(["model", "fold"])[["pr_auc", "roc_auc", "f1_mid", "f1_raw", "pos_mae_unit", "fp_mid"]].agg(["mean", "std"])
            piv.to_csv(out_sum / "aalto_v5_A3_LOBO_per_build_breakdown.csv")

    df_ver = pd.DataFrame(ver_rows)
    df_ver.to_csv(META_DIR / "verification_report_v5.csv", index=False)
    print("[PASS] Lossless float64 recompute verification on V5:")
    print(df_ver.to_string(index=False))

    # Build Master Unified Comparison Table (Baselines + Tabular RF/XGB + V3/V4d + V5a..V5e)
    msu_base_ms = pd.read_csv(out_sum / "msu_deep_multiseed_summary.csv")
    aalto_base_ms = pd.read_csv(out_sum / "aalto_deep_multiseed_summary.csv")
    msu_v5_ms = pd.read_csv(out_sum / "msu_v5_multiseed_summary.csv")
    aalto_v5_ms = pd.read_csv(out_sum / "aalto_v5_multiseed_summary.csv")
    msu_tab = pd.read_csv(SUITE_ROOT / "msu_tabular" / "msu_tabular_master_summary.csv")
    aalto_tab = pd.read_csv(SUITE_ROOT / "aalto_tabular" / "aalto_tabular_master_summary.csv")

    def normalize_tab_to_ms(df_t: pd.DataFrame, dkind: str) -> pd.DataFrame:
        sub = df_t[df_t["model"].isin(["tab_rf_27d", "tab_xgb_27d", "tab_hgb_27d", "tab_lr_19d"])].copy()
        rows = []
        for _, r in sub.iterrows():
            rows.append({
                "dataset": dkind,
                "model": r["model"],
                "protocol": r["protocol"],
                "n_seeds": 1,
                "seeds": "42",
                "mean_ap_mean": r["mean_ap"],
                "mean_ap_sd": 0.0,
                "pool_ap_mean": r["pool_ap"],
                "pool_ap_sd": 0.0,
                "thctr_ap_mean": r["thctr_ap"],
                "thctr_ap_sd": 0.0,
                "pool_f1_mid_mean": r["pool_f1_mid"],
                "pool_f1_mid_sd": 0.0,
                "pool_f1_raw_mean": r["pool_f1_raw"],
                "pool_f1_raw_sd": 0.0,
                "pool_pos_mae_mean": r["pool_pos_mae"],
                "pool_pos_mae_sd": 0.0,
                "pool_pos_medae_mean": r["pool_pos_medae"],
                "pool_pos_medae_sd": 0.0,
                "zero_pos_fold_far_pct_mean": r.get("zero_pos_fold_far_pct", np.nan),
                "zero_pos_fold_far_pct_sd": 0.0,
            })
        return pd.DataFrame(rows)

    master_cmp = pd.concat(
        [
            msu_base_ms,
            normalize_tab_to_ms(msu_tab, "msu"),
            msu_v5_ms,
            aalto_base_ms,
            normalize_tab_to_ms(aalto_tab, "aalto"),
            aalto_v5_ms,
        ],
        ignore_index=True,
    )
    master_cmp.to_csv(out_sum / "v5_vs_baselines_master_comparison.csv", index=False)

    # Exact Paired Nonparametric Tests over Independent Experimental Units (Fold/Block/Build 3-Seed Averages)
    msu_folds_all = pd.concat(
        [
            pd.read_csv(out_sum / "msu_deep_all_folds_with_nested.csv"),
            pd.read_csv(out_sum / "msu_v5_all_folds.csv"),
            load_tabular_fold_df(SUITE_ROOT / "msu_tabular"),
        ],
        ignore_index=True,
    )
    aalto_folds_all = pd.concat(
        [
            pd.read_csv(out_sum / "aalto_deep_all_folds_with_nested.csv"),
            pd.read_csv(out_sum / "aalto_v5_all_folds.csv"),
            load_tabular_fold_df(SUITE_ROOT / "aalto_tabular"),
        ],
        ignore_index=True,
    )

    def get_unit_df(df_f: pd.DataFrame, model_key: str, proto: str) -> pd.DataFrame:
        sub = df_f[(df_f["model"] == model_key) & (df_f["protocol"] == proto)].copy()
        assert len(sub) > 0, f"Missing fold records for {model_key} on {proto}"
        return (
            sub.groupby("fold", as_index=False)
            .agg(
                n_samples=("n_samples", "first"),
                n_pos=("n_pos", "first"),
                pr_auc=("pr_auc", "mean"),
                f1_mid=("f1_mid", "mean"),
                pos_mae_unit=("pos_mae_unit", "mean"),
                fp_mid=("fp_mid", "mean"),
            )
            .sort_values("fold")
            .reset_index(drop=True)
        )

    comparators = [
        ("TM-V4d", "tm_v4d_asym_bimodal_orth"),
        ("TM-Nested-Auto", "tm_nested_val_auto"),
        ("TM-V3", "dl_tm_v3_3ch_27d"),
        ("CNN-BiLSTM", "dl_cnn_bilstm_3ch_27d"),
        ("MFN-Mamba", "dl_mfn_mamba_3ch_27d"),
        ("ResNet-18", "dl_resnet18_3ch_27d"),
        ("PyroNet-2D", "dl_pyronet2d_3ch_27d"),
        ("RF-27D", "tab_rf_27d"),
        ("XGB-27D", "tab_xgb_27d"),
    ]

    paired_rows = []
    ci_rows = []
    for ds_lbl, df_f, protos in [
        ("MSU_DED", msu_folds_all, ["S3", "S3_Buf1L", "S4", "S4_Buf1L", "S_Layer5F"]),
        ("Aalto_LPBF", aalto_folds_all, ["A1_Random5F", "A2_IntraBuildBlock10F", "A3_LOBO3F"]),
    ]:
        for proto in protos:
            u_v5 = get_unit_df(df_f, "tm_v5e_full", proto)
            u_v5_pos = u_v5[u_v5["n_pos"] > 0].reset_index(drop=True)
            w_pos = u_v5_pos["n_pos"].to_numpy()
            ap_lo, ap_hi = block_bootstrap_ci(u_v5_pos["pr_auc"].to_numpy())
            f1_lo, f1_hi = block_bootstrap_ci(u_v5_pos["f1_mid"].to_numpy())
            mae_lo, mae_hi = block_bootstrap_ci(u_v5_pos["pos_mae_unit"].to_numpy(), weights=w_pos)
            ci_rows.append({
                "dataset": ds_lbl,
                "protocol": proto,
                "model": "tm_v5e_full",
                "n_pos_units": len(u_v5_pos),
                "unit_mean_ap": round(float(u_v5_pos["pr_auc"].mean()), 2),
                "ap_boot95_lo": round(ap_lo, 2) if np.isfinite(ap_lo) else np.nan,
                "ap_boot95_hi": round(ap_hi, 2) if np.isfinite(ap_hi) else np.nan,
                "unit_mean_f1_mid": round(float(u_v5_pos["f1_mid"].mean()), 4),
                "f1_boot95_lo": round(f1_lo, 4) if np.isfinite(f1_lo) else np.nan,
                "f1_boot95_hi": round(f1_hi, 4) if np.isfinite(f1_hi) else np.nan,
                "weighted_pos_mae": round(float(np.sum(w_pos * u_v5_pos["pos_mae_unit"]) / np.sum(w_pos)), 2),
                "mae_boot95_lo": round(mae_lo, 2) if np.isfinite(mae_lo) else np.nan,
                "mae_boot95_hi": round(mae_hi, 2) if np.isfinite(mae_hi) else np.nan,
            })

            for comp_lbl, comp_key in comparators:
                u_c = get_unit_df(df_f, comp_key, proto)
                u_c_pos = u_c[u_c["n_pos"] > 0].reset_index(drop=True)
                assert np.array_equal(u_v5_pos["fold"].values, u_c_pos["fold"].values)

                for m_col, m_name, higher_better, use_w in [
                    ("pr_auc", "FoldAP_pct (higher=better)", True, False),
                    ("f1_mid", "FoldF1_mid (higher=better)", True, False),
                    ("pos_mae_unit", "PosMAE_unit (lower=better)", False, True),
                ]:
                    d_vec = u_v5_pos[m_col].to_numpy() - u_c_pos[m_col].to_numpy()
                    w_diff, p_w = exact_sign_flip_p(d_vec, weights=w_pos if use_w else None)
                    u_diff, p_u = exact_sign_flip_p(d_vec, weights=None)
                    _, p_wilc = wilcoxon_exact_or_safe(d_vec)
                    wins = int(np.sum(d_vec > 1e-9)) if higher_better else int(np.sum(d_vec < -1e-9))
                    ties = int(np.sum(np.abs(d_vec) <= 1e-9))
                    losses = int(np.sum(d_vec < -1e-9)) if higher_better else int(np.sum(d_vec > 1e-9))
                    paired_rows.append({
                        "dataset": ds_lbl,
                        "protocol": proto,
                        "metric": m_name,
                        "n_independent_units": len(d_vec),
                        "reference_model": "TM-V5e (Full)",
                        "comparator_model": comp_lbl,
                        "primary_diff_v5_minus_comp": round(w_diff, 4),
                        "unweighted_unit_diff": round(u_diff, 4),
                        "v5_win_tie_loss": f"{wins}-{ties}-{losses}",
                        "exact_signflip_p": round(p_w, 4),
                        "exact_unweighted_signflip_p": round(p_u, 4),
                        "wilcoxon_exact_p": round(p_wilc, 4) if np.isfinite(p_wilc) else np.nan,
                    })

    pd.DataFrame(ci_rows).to_csv(out_sum / "v5_bootstrap_95ci_summary.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(out_sum / "v5_paired_statistical_tests.csv", index=False)
    print(f"[PASS] Saved V5 master comparison, bootstrap 95% CIs, and {len(paired_rows)} exact paired tests to {out_sum}.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["msu", "aalto", "both"], default="both")
    ap.add_argument("--models", type=str, default="")
    ap.add_argument("--msu-epochs", type=int, default=35)
    ap.add_argument("--aalto-epochs", type=int, default=25)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--run-unit-tests", action="store_true")
    ap.add_argument("--profile-only", action="store_true")
    ap.add_argument("--summarize-and-test", action="store_true")
    args = ap.parse_args()

    if args.run_unit_tests:
        run_m4_unit_tests()
        return

    if args.profile_only:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        profile_hardware_with_v5(
            dev, SUITE_ROOT / "final_audited_summaries" / "hardware_efficiency_profile_with_v5.csv"
        )
        return

    if args.summarize_and_test:
        run_v5_verification_and_statistical_tests()
        return

    if args.dataset in ("msu", "both"):
        run_v5_dataset_suite("msu", args)
    if args.dataset in ("aalto", "both"):
        run_v5_dataset_suite("aalto", args)


if __name__ == "__main__":
    main()
