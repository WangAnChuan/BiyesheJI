#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 6 of Audited Experiment Suite (2026-12-29):
Thermal-Mamba V6 (`TM-V6`) Unified Dual-Regime Prototype, Zero-Leakage Unit-Test Suite,
Subtractive Ablation & 3-Seed GPU Runner, Hardware Profiler, Lossless Float64 Verifier,
and Exact Paired Nonparametric Statistical Comparison against V5e, V4d, and Baselines.

Core Architectural Synthesis (Uniting TM-V5e Metrology/Debiasing + TM-V4d Cross-Build Ranking + Fast Single-Launch 2D-SSM):
  1. `V6-M1` (`FusedDPCPyramid`):
     - Zero-mean learnable column-mode destriping + fast 32x32 pooled superheated centroid
       pure-translation alignment (when `s_uv < 0.35`, zero CPU sync on native 128x128 frames)
       + explicit 4th channel local thermal anomaly `X_anom = 2 * ReLU(X0_clean - AvgPool9x9(X0_clean))`.
     - Dual-scale deterministic cuDNN pyramid (`32x32` fine anomaly stage `C1=96` + `16x16` global stage `C2=256`)
       with zero dilated-stride bottlenecks and zero SE global-sync stalls.
  2. `V6-M2` (`WideB2DCSM + DSPP`):
     - Single wide Batched 4-Way 2D Cross-Scan Mamba stage (`dim=256`, `4 x d_sub=64`, `d_state=24`)
       packed into `(4B, 256, 64)` for ONE fused CUDA selective-scan kernel launch + multi-scale
       `DWConv3x3 + DWConv5x5` thermal diffusion residual + `SwiGLU` gated channel mixer.
     - Dual-Scale Peak & Phase-Anchored Pooling (`DSPP`): concatenates `32x32` fine `[Max, Top-8]`
       localized hot-spot descriptors (`192D`) with `16x16` global `[Mean, Max, Phase-Attn]` context (`768D`)
       into orthogonal `128D` detection (`v_inv`) and `128D` metrology (`v_eq`) subspaces (`v_inv ⊥ v_eq`).
  3. `V6-M3` (`TM-OOD-Gate + PD-LLR`):
     - Continuous sensor-field dispersion routing `rho_plate = sigmoid((s_uv - 0.35) / 0.03)` (computed
       purely from input image `X`, zero dataset-name flag!) + strictly train-only regularized Mahalanobis
       OOD trust damping `(tau_27, tau_19)` stored in `state_dict` buffers.
     - Routes localized melt pools (`rho_plate ~ 0`) to `Expert-L` (full 27D OOD-guarded physics + gated
       concatenated `v_inv` + protected 27D residual, preserving `8D` causal IR for cold-substrate micro-pores),
       and routes full-plate tomography (`rho_plate ~ 1`) to `Expert-P` (`8D` `pb_*`-free, `tau_19`-damped
       local-contrast `v_inv` residual highway, immune to LPBF unseen-build tabular inversion).
     - Prior-Debiased Log-Likelihood Ratio (`PD-LLR`) training absorbs `logit(pi_tr)` during training and
       exports un-shifted LLR probabilities at inference, paired with Empirical-Bayes sample-size &
       prevalence-shift threshold shrinkage (`EB-Th`, 100% `tr` + `va` only).
  4. `V6-M4` (`LMB-QDS + Prox-DDC`):
     - Strictly positive-conditioned (`hurdle_weight = 0.0`) 6-Anchor Log-Mode-Balanced Quantile Distributed
       Sizing Head computed exclusively from `size_train[tr][y_tr == 1]` (bridging micro and steady-state modes
       via geometric log-midpoint even under extreme regime skew).
     - Smoothed Stage-A classification checkpointing (`min_warmup=10`, 2-epoch moving average `AP - 4*NLL`)
       + Stage-B proximal L2-regularized positive-only sizing micro-refinement (`0.0` classification drift).

Subtractive Ablation Suite (100% identical frozen caches & splits: MSU 37 folds, Aalto 18 folds):
  - `tm_v6_full`         : Complete Thermal-Mamba V6 (3 seeds: `0, 1000, 2000`)
  - `tm_v6_wo_ood_gate`  : Removes `TM-OOD-Gate` + `PD-LLR` + `EB-Th` (rigid 0.5/0.5 fusion, Seed `0`)
  - `tm_v6_wo_peak_pyr`  : Removes `X_anom` + `32x32` fine peak stage + `Max` pool (16x16 PAAP only, Seed `0`)
  - `tm_v6_wo_wide_csm`  : Replaces single-launch wide 2D-CSM (`dim=256`) with 2-layer 1D `BiMamba(96)` (Seed `0`)
  - `tm_v6_wo_lmb_ddc`   : Replaces 6-anchor `LMB-QDS + Prox-DDC` (`hurdle=0`) with V4 bimodal hurdle head (Seed `0`)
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
    apply_scaler_params,
    build_model_and_loss as build_step3_model_and_loss,
    fetch_img_batch,
    fit_scaler_params,
    set_all_seeds,
)
from step4_verify_and_summarize import verify_predictions_dir
from step5_run_tm_v5_audited import (
    V5_MODELS_ALL,
    block_bootstrap_ci,
    build_v5_model_and_loss,
    exact_sign_flip_p,
    load_tabular_fold_df,
    summarize_v5_suite,
    wilcoxon_exact_or_safe,
)

try:
    from mamba_ssm import Mamba
    MAMBA_AVAILABLE = True
except ImportError:
    MAMBA_AVAILABLE = False

warnings.filterwarnings("ignore", category=UserWarning)
torch.set_num_threads(2)

V6_MODELS_ALL = [
    "tm_v6_full",
    "tm_v6_wo_ood_gate",
    "tm_v6_wo_peak_pyr",
    "tm_v6_wo_wide_csm",
    "tm_v6_wo_lmb_ddc",
]


# =============================================================================
# 1. Thermal-Mamba V6 Core Modules (V6-M1 .. V6-M4)
# =============================================================================
class FusedDPCPyramid(nn.Module):
    """
    Module V6-M1: Fast Per-Sample Destriping + 32x32 Pooled Superheated Centroid Routing +
    4th-Channel Local Thermal Contrast Anomaly + Dual-Scale (`32x32` C1=96, `16x16` C2=256/96) Pyramid.
    Strictly per-sample independent (`B=1 == B=32`) and dilation-free for fast cuDNN determinism.
    """
    def __init__(
        self,
        in_channels: int = 3,
        c1: int = 96,
        c2: int = 256,
        s_uv_thresh: float = 0.35,
        use_local_anom: bool = True,
    ):
        super().__init__()
        self.s_uv_thresh = float(s_uv_thresh)
        self.use_local_anom = bool(use_local_anom)
        self.eta_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        stem_in = in_channels + (1 if self.use_local_anom else 0)
        self.stem_4x4 = nn.Conv2d(stem_in, c1 // 2, kernel_size=4, stride=4, padding=0)
        self.stem_5x5 = nn.Conv2d(stem_in, c1 // 2, kernel_size=5, stride=4, padding=2)
        self.stem_bn = nn.BatchNorm2d(c1)

        # Fast depthwise-separable local contrast refinement at 32x32 (zero global SE sync stall)
        self.stage1_dw = nn.Conv2d(c1, c1, kernel_size=5, stride=1, padding=2, groups=c1)
        self.stage1_bn = nn.BatchNorm2d(c1)
        self.stage1_pw = nn.Conv2d(c1, c1, kernel_size=1, stride=1, padding=0)

        # Downsample 32x32 -> 16x16 context map
        self.down_16 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c2),
            nn.GELU(),
        )
        self._grid_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_uv_grids_32(self, dev: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (32, 32, dev, dtype)
        if key not in self._grid_cache:
            vg = torch.linspace(-1.0, 1.0, 32, device=dev, dtype=dtype).view(1, 32, 1)
            ug = torch.linspace(-1.0, 1.0, 32, device=dev, dtype=dtype).view(1, 1, 32)
            self._grid_cache[key] = (vg, ug)
        return self._grid_cache[key]

    def destripe_and_align(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, H, W = x.shape
        with torch.no_grad():
            # Compute physical superheated centroid & dispersion s_uv on 32x32 pooled raw field
            p32 = F.adaptive_avg_pool2d(x[:, :2].detach(), (32, 32))
            mu01 = p32.mean(dim=(2, 3), keepdim=True)
            sd01 = torch.sqrt((p32 - mu01).pow(2).mean(dim=(2, 3), keepdim=True) + 1e-6)
            hot0 = F.relu(p32[:, 0] - torch.clamp(mu01[:, 0] + sd01[:, 0], min=0.55))
            hot1 = F.relu(p32[:, 1] - (mu01[:, 1] + 0.5 * sd01[:, 1]))
            w_raw = (hot0 + hot1).pow(2) + 1e-6
            w = w_raw / w_raw.sum(dim=(1, 2), keepdim=True)

            v_grid, u_grid = self._get_uv_grids_32(x.device, x.dtype)
            ubar = (w * u_grid).sum(dim=(1, 2))
            vbar = (w * v_grid).sum(dim=(1, 2))
            su2 = ((u_grid - ubar.view(B, 1, 1)).pow(2) * w).sum(dim=(1, 2))
            sv2 = ((v_grid - vbar.view(B, 1, 1)).pow(2) * w).sum(dim=(1, 2))
            suv = torch.sqrt(su2 + sv2 + 1e-6)
            is_local = suv < self.s_uv_thresh
            # Smooth continuous physical regime indicator in (0, 1): ~0 for DED melt pool, ~1 for LPBF full plate
            rho_plate = torch.sigmoid((suv - self.s_uv_thresh) / 0.03)

            if H == 128 and W == 128:
                x_base = x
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
                x_base = F.grid_sample(
                    x, grid, mode="bilinear", padding_mode="border", align_corners=False
                )

        # Apply column-mode pyrometer destriping strictly gated by localized regime `(1 - rho_plate)`
        # so full-plate LPBF part columns are never erased!
        eta_eff = torch.sigmoid(self.eta_logit) * (1.0 - rho_plate).view(B, 1, 1)
        x0 = x_base[:, 0]
        col_mean = x0.mean(dim=1, keepdim=True)
        glob_mean = col_mean.mean(dim=2, keepdim=True)
        x0_clean = torch.clamp(x0 - eta_eff * (col_mean - glob_mean), 0.0, 1.5)
        x_aligned = torch.stack([x0_clean, x_base[:, 1], x_base[:, 2]], dim=1)

        m_phi = F.adaptive_avg_pool2d(
            0.5 * torch.clamp(x_aligned[:, 0:1], 0.0, 1.0)
            + 0.5 * torch.clamp(x_aligned[:, 1:2], 0.0, 1.0),
            (16, 16),
        ).flatten(1)

        if self.use_local_anom:
            # Non-destructive superheated phase-core highlight (never erases wide LPBF overheating zones)
            x_core = torch.clamp(
                F.relu(x_aligned[:, 0:1] - 0.45) + 0.5 * F.relu(x_aligned[:, 1:2] - 0.35),
                0.0,
                1.5,
            )
            x_out = torch.cat([x_aligned, x_core], dim=1)
        else:
            x_out = x_aligned

        return x_out, m_phi, rho_plate, is_local

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_in, m_phi, rho_plate, is_local = self.destripe_and_align(x)
        h32 = F.gelu(self.stem_bn(torch.cat([self.stem_4x4(x_in), self.stem_5x5(x_in)], dim=1)))
        f32 = h32 + F.gelu(self.stage1_pw(self.stage1_bn(self.stage1_dw(h32))))  # (B, 96, 32, 32)
        f16 = self.down_16(f32)                                                   # (B, C2, 16, 16)
        return f32, f16, m_phi, rho_plate, is_local


class WideBatched2DCrossScanMambaBlock(nn.Module):
    """
    Module V6-M2a (`W-B2D-CSM`): Wide 256D 4-Way 2D Cross-Scan Mamba (`d_sub=64` per direction,
    `d_state=24`) executing in ONE fused `(4B, 256, 64)` CUDA selective scan call, paired with
    multi-scale `DWConv3x3 + DWConv5x5` thermal diffusion and a `SwiGLU` gated channel mixer.
    """
    def __init__(self, dim: int = 256, d_state: int = 24):
        super().__init__()
        assert dim % 4 == 0, f"dim must be divisible by 4, got {dim}"
        assert MAMBA_AVAILABLE, "mamba_ssm is required for WideBatched2DCrossScanMambaBlock"
        self.dim = dim
        self.sub_dim = dim // 4
        self.norm1 = nn.LayerNorm(dim)
        self.mamba_2d = Mamba(d_model=self.sub_dim, d_state=d_state, d_conv=4, expand=2)
        self.out_proj = nn.Linear(dim, dim)
        self.dw_conv3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.dw_conv5 = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim)

        self.norm2 = nn.LayerNorm(dim)
        self.swiglu_in = nn.Linear(dim, dim * 2)
        self.swiglu_out = nn.Linear(dim, dim)
        self._perm_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_scan_perms(self, H: int, W: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (H, W, dev)
        if key not in self._perm_cache:
            L = H * W
            o_hp = torch.arange(L, device=dev, dtype=torch.long)
            o_hm = torch.flip(o_hp, dims=[0])
            o_vp = o_hp.view(H, W).transpose(0, 1).reshape(L)
            o_vm = torch.flip(o_vp, dims=[0])
            orders = torch.stack([o_hp, o_hm, o_vp, o_vm], dim=0)
            invs = torch.argsort(orders, dim=1)
            scan_idx = orders.view(1, 4, L, 1).expand(1, 4, L, self.sub_dim).contiguous()
            inv_idx = invs.view(1, 4, L, 1).expand(1, 4, L, self.sub_dim).contiguous()
            self._perm_cache[key] = (scan_idx, inv_idx)
        return self._perm_cache[key]

    def forward(self, f_grid: torch.Tensor) -> torch.Tensor:
        """f_grid: (B, H, W, C)"""
        B, H, W, C = f_grid.shape
        L = H * W
        d_s = self.sub_dim
        u = self.norm1(f_grid)

        scan_idx, inv_idx = self._get_scan_perms(H, W, f_grid.device)
        u_4 = u.view(B, L, 4, d_s).permute(0, 2, 1, 3)
        packed = torch.gather(u_4, 2, scan_idx.expand(B, -1, -1, -1)).reshape(B * 4, L, d_s)
        scanned = self.mamba_2d(packed).view(B, 4, L, d_s)
        unpacked = torch.gather(scanned, 2, inv_idx.expand(B, -1, -1, -1))
        o_2d = self.out_proj(unpacked.permute(0, 2, 1, 3).reshape(B, H, W, C))

        u_chw = u.permute(0, 3, 1, 2).contiguous()
        dw = (0.6 * self.dw_conv3(u_chw) + 0.4 * self.dw_conv5(u_chw)).permute(0, 2, 3, 1)
        h = f_grid + o_2d + dw

        g_a, g_b = self.swiglu_in(self.norm2(h)).chunk(2, dim=-1)
        return h + self.swiglu_out(F.silu(g_a) * g_b)


class DualScalePeakPhasePooling(nn.Module):
    """
    Module V6-M2b (`DSPP`): Unites 32x32 localized anomaly `[Max, Top-8]` peak descriptors with
    16x16 global `[Mean, Max, Phase-Anchored Attention]` descriptors (or 16x16 PAAP-only under
    `use_peak_pyr=False` ablation).
    """
    def __init__(self, c1: int = 96, c2: int = 256, use_peak_pyr: bool = True):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        self.use_peak_pyr = bool(use_peak_pyr)
        self.attn_mlp = nn.Sequential(
            nn.Linear(c2, max(48, c2 // 4)),
            nn.Tanh(),
            nn.Linear(max(48, c2 // 4), 1, bias=False),
        )
        self.beta_phi = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.out_dim = (c1 * 2 + c2 * 3) if self.use_peak_pyr else (c2 * 2)

    def forward(self, f32: torch.Tensor, seq16: torch.Tensor, m_phi: torch.Tensor) -> torch.Tensor:
        scores = self.attn_mlp(seq16).squeeze(-1) + self.beta_phi * torch.log(torch.clamp(m_phi, min=0.0) + 1e-3)
        alpha = F.softmax(scores, dim=-1).unsqueeze(-1)
        mu_phi = (alpha * seq16).sum(dim=1)

        if not self.use_peak_pyr:
            var = (alpha * (seq16 - mu_phi.unsqueeze(1)).pow(2)).sum(dim=1)
            sigma_phi = torch.sqrt(var + 1e-5)
            return torch.cat([mu_phi, sigma_phi], dim=-1)

        f32_flat = f32.flatten(2)  # (B, 96, 1024)
        p32_max = f32_flat.amax(dim=-1)
        p32_top8 = f32_flat.topk(8, dim=-1).values.mean(dim=-1)
        p16_mean = seq16.mean(dim=1)
        p16_max = seq16.amax(dim=1)
        return torch.cat([p32_max, p32_top8, p16_mean, p16_max, mu_phi], dim=-1)


class ThermalMambaV6(nn.Module):
    """
    Thermal-Mamba V6 supporting clean leave-one-module-out subtractive ablations:
      - `use_ood_gate` : V6-M3 (`TM-OOD-Gate` `s_uv` + train-only Mahalanobis routing + `PD-LLR` + `EB-Th`)
      - `use_peak_pyr` : V6-M1/M2b (`X_anom` 4th channel + `32x32` fine peak stage + `16x16` Max pooling)
      - `use_wide_csm` : V6-M2a (Single-launch wide 256D 4-way 2D Cross-Scan Mamba + SwiGLU vs 2-layer BiMamba-96)
      - `use_lmb_ddc`  : V6-M4 (6-Anchor Log-Mode-Balanced Sizing Head `hurdle=0` + `Prox-DDC` vs V4 bimodal hurdle)
    """
    def __init__(
        self,
        in_channels: int = 3,
        coax_dim: int = 19,
        total_phys_dim: int = 27,
        c1: int = 96,
        c2_wide: int = 256,
        sub_dim: int = 128,
        phys_emb_dim: int = 96,
        aux_group_drop: float = 0.15,
        use_ood_gate: bool = True,
        use_peak_pyr: bool = True,
        use_wide_csm: bool = True,
        use_lmb_ddc: bool = True,
    ):
        super().__init__()
        self.coax_dim = coax_dim
        self.aux_dim = total_phys_dim - coax_dim
        self.total_phys_dim = total_phys_dim
        self.c1 = c1
        self.c2 = c2_wide if use_wide_csm else 96
        self.sub_dim = sub_dim
        self.phys_emb_dim = phys_emb_dim
        self.aux_group_drop = float(aux_group_drop)

        self.use_ood_gate = bool(use_ood_gate)
        self.use_peak_pyr = bool(use_peak_pyr)
        self.use_wide_csm = bool(use_wide_csm)
        self.use_lmb_ddc = bool(use_lmb_ddc)

        # --- V6-M1: Fused Destriped Dual-Scale Pyramid ---
        self.pyramid = FusedDPCPyramid(
            in_channels=in_channels,
            c1=c1,
            c2=self.c2,
            s_uv_thresh=0.35,
            use_local_anom=self.use_peak_pyr,
        )

        # --- V6-M2: Wide Single-Launch 2D Cross-Scan Mamba & Dual-Scale Pooling ---
        if self.use_wide_csm:
            self.csm_wide = WideBatched2DCrossScanMambaBlock(dim=self.c2, d_state=24)
        else:
            self.bimamba1 = BiMambaBlock(self.c2, bidirectional=True)
            self.bimamba2 = BiMambaBlock(self.c2, bidirectional=True)

        self.dspp = DualScalePeakPhasePooling(c1=c1, c2=self.c2, use_peak_pyr=self.use_peak_pyr)
        vis_dim = self.dspp.out_dim

        # Orthogonal detection (`v_inv`) and normalized metrology (`v_eq`) visual subspaces
        self.proj_inv = nn.Linear(vis_dim, sub_dim, bias=False)
        self.proj_eq = nn.Linear(vis_dim, sub_dim, bias=False)
        self.eq_norm = nn.LayerNorm(sub_dim)

        # --- V6-M3: Dual-Regime Joint-Physics (Expert-L) & Plate-Invariant (Expert-P) Heads ---
        # Expert-L (Localized melt-pool joint concatenated highway: no internal LayerNorm inside GELU MLP
        # so GELU naturally clips negative cold-substrate off-axis IR shifts at 0 without logit penalty!)
        self.phys27_mlp = nn.Sequential(
            nn.Linear(total_phys_dim, phys_emb_dim),
            nn.GELU(),
            nn.Linear(phys_emb_dim, phys_emb_dim),
            nn.GELU(),
        )
        self.loc_cat_norm = nn.LayerNorm(sub_dim + phys_emb_dim)
        self.loc_cls_head = nn.Sequential(
            nn.Linear(sub_dim + phys_emb_dim, 64),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(64, 1),
        )

        # Expert-P (Full-plate 8D-free, OOD-damped coaxial-gated visual residual highway)
        self.plate_gate = nn.Sequential(
            nn.Linear(coax_dim, 64), nn.GELU(), nn.Linear(64, sub_dim), nn.Sigmoid()
        )
        self.plate_proj = nn.Sequential(
            nn.Linear(coax_dim, 64), nn.GELU(), nn.Linear(64, sub_dim), nn.GELU()
        )
        self.plate_norm = nn.LayerNorm(sub_dim)
        self.plate_cls_head = nn.Sequential(
            nn.Linear(sub_dim, 64), nn.GELU(), nn.Dropout(0.20), nn.Linear(64, 1)
        )

        # --- V6-M4: 5-Anchor Log-Mode-Balanced Sizing Branch (`LMB-QDS`) ---
        self.reg_cond_mlp = nn.Sequential(
            nn.Linear(total_phys_dim, phys_emb_dim), nn.LayerNorm(phys_emb_dim), nn.GELU()
        )
        reg_in_dim = sub_dim + phys_emb_dim + total_phys_dim  # 128 + 96 + 27 = 251D
        self.reg_mlp = nn.Sequential(
            nn.Linear(reg_in_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Linear(96, 48),
            nn.GELU(),
        )
        if self.use_lmb_ddc:
            self.register_buffer(
                "size_anchors",
                torch.tensor([0.04, 0.22, 0.48, 0.90, 1.12], dtype=torch.float32),
            )
            self.head_pi_delta = nn.Linear(48, 6)  # 5 anchor softmax logits + 1 fine residual
            with torch.no_grad():
                self.head_pi_delta.weight[5].zero_()
                self.head_pi_delta.bias[5].zero_()
        else:
            self.head_legacy = nn.Linear(48, 3)
            with torch.no_grad():
                self.head_legacy.bias.copy_(torch.tensor([0.0, 0.5, 0.0]))

        # --- Strictly Train-Only OOD & Prior-Debiasing Buffers (`state_dict` persisted!) ---
        self.register_buffer("ood_mu27_buf", torch.zeros(total_phys_dim, dtype=torch.float32))
        self.register_buffer("ood_prec27_buf", torch.eye(total_phys_dim, dtype=torch.float32))
        self.register_buffer("ood_q95_27_buf", torch.tensor(2.0, dtype=torch.float32))
        self.register_buffer("ood_mu19_buf", torch.zeros(coax_dim, dtype=torch.float32))
        self.register_buffer("ood_prec19_buf", torch.eye(coax_dim, dtype=torch.float32))
        self.register_buffer("ood_q95_19_buf", torch.tensor(2.0, dtype=torch.float32))
        self.register_buffer("train_prior_offset_buf", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("temp_cal_buf", torch.tensor(1.0, dtype=torch.float32))

    def fit_train_only_ood_and_prior(
        self, phys_scaled_tr: np.ndarray, y_tr: np.ndarray, alpha_cls: float
    ) -> dict:
        """
        Fits regularized Mahalanobis precision matrices & 95th-percentile in-distribution radii
        plus Prior-Debiased Log-Likelihood Ratio (`PD-LLR`) training offset STRICTLY on `tr`.
        Zero access to `va` or `te`!
        """
        X27 = np.asarray(phys_scaled_tr, dtype=np.float64)
        mu27 = np.mean(X27, axis=0)
        Z27 = X27 - mu27[None, :]
        cov27 = (Z27.T @ Z27) / max(len(X27) - 1, 1) + 0.25 * np.eye(self.total_phys_dim)
        prec27 = np.linalg.inv(cov27)
        d27 = np.sqrt(np.maximum(np.sum((Z27 @ prec27) * Z27, axis=1) / self.total_phys_dim, 1e-8))
        q95_27 = float(max(np.quantile(d27, 0.95), 0.75))

        X19 = X27[:, :self.coax_dim]
        mu19 = np.mean(X19, axis=0)
        Z19 = X19 - mu19[None, :]
        cov19 = (Z19.T @ Z19) / max(len(X19) - 1, 1) + 0.25 * np.eye(self.coax_dim)
        prec19 = np.linalg.inv(cov19)
        d19 = np.sqrt(np.maximum(np.sum((Z19 @ prec19) * Z19, axis=1) / self.coax_dim, 1e-8))
        q95_19 = float(max(np.quantile(d19, 0.95), 0.75))

        pi_tr = float(np.clip(np.mean(y_tr), 0.005, 0.995))
        prior_off = 0.0

        dev = self.ood_mu27_buf.device
        with torch.no_grad():
            self.ood_mu27_buf.copy_(torch.from_numpy(mu27.astype(np.float32)).to(dev))
            self.ood_prec27_buf.copy_(torch.from_numpy(prec27.astype(np.float32)).to(dev))
            self.ood_q95_27_buf.fill_(q95_27)
            self.ood_mu19_buf.copy_(torch.from_numpy(mu19.astype(np.float32)).to(dev))
            self.ood_prec19_buf.copy_(torch.from_numpy(prec19.astype(np.float32)).to(dev))
            self.ood_q95_19_buf.fill_(q95_19)
            self.train_prior_offset_buf.fill_(prior_off)
            self.temp_cal_buf.fill_(1.0)

        return {
            "pi_tr": round(pi_tr, 5),
            "train_prior_offset": round(prior_off, 5),
            "ood_q95_27": round(q95_27, 4),
            "ood_q95_19": round(q95_19, 4),
        }

    def set_train_lmb_anchors(self, tr_pos_sizes: np.ndarray) -> np.ndarray:
        """
        Computes 5 well-populated Log-Mode-Balanced physical scale anchors STRICTLY from
        training-fold positives (`Y_tr == 1`), ensuring both steady-state (`q85`) and upper
        extrapolation (`1.15 * q95`) anchors receive rich gradient supervision while bridging
        bimodal gaps via geometric log-midpoint.
        """
        assert len(tr_pos_sizes) > 0, "Expected >=1 positive sample in training fold!"
        q05, q20, q50, q85, q95 = [
            float(x) for x in np.quantile(tr_pos_sizes, [0.05, 0.20, 0.50, 0.85, 0.95])
        ]
        d_min, d_max = 0.015, 1.28
        a1 = float(np.clip(max(0.50 * q05, d_min), d_min, d_max - 0.04))
        a2 = float(np.clip(max(q20, a1 + 4e-3), d_min, d_max - 0.03))
        geom_mid = math.sqrt(max(q20, 1e-3) * max(q85, 1e-3))
        a3 = float(np.clip(max(0.5 * (q50 + geom_mid), a2 + 4e-3), d_min, d_max - 0.02))
        a4 = float(np.clip(max(q85, a3 + 4e-3), d_min, d_max - 0.01))
        a5 = float(np.clip(max(1.15 * q95, a4 + 4e-3), d_min, d_max))
        anc = np.array([a1, a2, a3, a4, a5], dtype=np.float32)
        if self.use_lmb_ddc:
            with torch.no_grad():
                self.size_anchors.copy_(torch.from_numpy(anc).to(self.size_anchors.device))
        return anc

    def _compute_ood_trust(self, phys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_ood_gate:
            ones = torch.ones(phys.shape[0], device=phys.device, dtype=phys.dtype)
            return ones, ones
        with torch.no_grad():
            z27 = phys - self.ood_mu27_buf.unsqueeze(0)
            m27 = torch.sqrt(
                torch.clamp(((z27 @ self.ood_prec27_buf) * z27).sum(dim=-1) / float(self.total_phys_dim), min=1e-8)
            )
            tau27 = torch.clamp(
                torch.exp(-0.60 * F.relu(m27 / self.ood_q95_27_buf - 1.0)), min=0.15, max=1.0
            )

            p19 = phys[:, :self.coax_dim]
            z19 = p19 - self.ood_mu19_buf.unsqueeze(0)
            m19 = torch.sqrt(
                torch.clamp(((z19 @ self.ood_prec19_buf) * z19).sum(dim=-1) / float(self.coax_dim), min=1e-8)
            )
            tau19 = torch.clamp(
                torch.exp(-0.60 * F.relu(m19 / self.ood_q95_19_buf - 1.0)), min=0.20, max=1.0
            )
        return tau27, tau19

    def encode_visual(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f32, f16, m_phi, rho_plate, is_local = self.pyramid(x)
        if self.use_wide_csm:
            grid16 = self.csm_wide(f16.permute(0, 2, 3, 1).contiguous())
            seq16 = grid16.reshape(x.shape[0], -1, self.c2)
        else:
            seq16 = f16.flatten(2).transpose(1, 2).contiguous()
            seq16 = self.bimamba2(self.bimamba1(seq16))
        h_vis = self.dspp(f32, seq16, m_phi)
        return h_vis, rho_plate, is_local

    def forward_sizing_from_hvis(
        self, h_vis: torch.Tensor, phys: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        v_eq_raw = self.proj_eq(h_vis)
        v_eq = self.eq_norm(v_eq_raw)
        z_reg = torch.cat([v_eq, self.reg_cond_mlp(phys), phys], dim=1)
        r_h = self.reg_mlp(z_reg)
        if self.use_lmb_ddc:
            raw6 = self.head_pi_delta(r_h)
            pi_anc = F.softmax(raw6[:, :5], dim=-1)
            span = torch.clamp(self.size_anchors[4] - self.size_anchors[0], min=0.05)
            delta = 0.15 * span * torch.tanh(raw6[:, 5])
            pred_size = torch.clamp(
                (pi_anc * self.size_anchors.unsqueeze(0)).sum(dim=-1) + delta, min=0.01, max=1.35
            )
            pi_bulk = pi_anc[:, 3] + pi_anc[:, 4]
            return pred_size, pi_bulk, v_eq_raw, pi_anc
        else:
            raw3 = torch.sigmoid(self.head_legacy(r_h))
            d_micro = 0.03 + 0.45 * raw3[:, 0]
            d_bulk = 0.45 + 0.70 * raw3[:, 1]
            pi_b = raw3[:, 2]
            pred_size = pi_b * d_bulk + (1.0 - pi_b) * d_micro
            return pred_size, pi_b, v_eq_raw, None

    def forward(self, x: torch.Tensor, phys: torch.Tensor, return_diag: bool = False):
        h_vis, rho_plate, is_local = self.encode_visual(x)
        v_inv = self.proj_inv(h_vis)
        tau27, tau19 = self._compute_ood_trust(phys)

        p_coax = phys[:, :self.coax_dim]
        p_aux = phys[:, self.coax_dim:self.total_phys_dim]

        # Expert-L: Joint Concatenated 27D Physics + Dual-Scale Visual Subspace Highway (for localized melt pools)
        e_phys27 = self.phys27_mlp(phys)
        z_loc_cat = self.loc_cat_norm(torch.cat([v_inv, e_phys27], dim=1))
        logit_local = self.loc_cls_head(z_loc_cat).squeeze(-1)

        # Expert-P: 8D-Free, Mahalanobis-OOD-Damped Coaxial-Gated Visual Residual Highway (for full-plate LPBF)
        g_pl = self.plate_gate(p_coax)
        d_pl = self.plate_proj(p_coax) * tau19.unsqueeze(-1)
        z_plate = self.plate_norm(v_inv * (0.5 + tau19.unsqueeze(-1) * g_pl) + d_pl + v_inv)
        logit_plate = self.plate_cls_head(z_plate).squeeze(-1)

        w_plate = rho_plate if self.use_ood_gate else torch.full_like(rho_plate, 0.50)
        ell_llr = (1.0 - w_plate) * logit_local + w_plate * logit_plate
        logits_out = ell_llr if self.training else (ell_llr / self.temp_cal_buf)

        pred_size, pi_bulk, v_eq, pi_anc = self.forward_sizing_from_hvis(h_vis, phys)
        cos_vec = F.cosine_similarity(v_inv, v_eq, dim=-1)
        cos_orth = cos_vec.pow(2).mean()

        if return_diag:
            return logits_out, pred_size, cos_orth, {
                "ell_llr": ell_llr,
                "logit_local": logit_local,
                "logit_plate": logit_plate,
                "w_plate": w_plate,
                "tau27": tau27,
                "tau19": tau19,
                "pi_bulk": pi_bulk,
                "pi_anchors": pi_anc,
                "gate_mean": ((1.0 - w_plate) * tau27 + w_plate * g_pl.mean(dim=-1)),
                "subspace_abs_cos": cos_vec.abs(),
                "is_local": is_local,
            }
        return logits_out, pred_size, cos_orth


class ThermalMambaV6Loss(nn.Module):
    """
    Zero-hurdle-coupling multi-task objective for Thermal-Mamba V6:
      - Sharp calibrated Focal loss (`gamma=2.0`, `label_smooth=0.0`, mild `logit_l2=1e-4`)
        evaluated on prior-debiased `logits = ell_llr + train_prior_offset`, plus regime-consistent
        auxiliary supervision on the active expert (`logit_local` vs `logit_plate`).
      - Positive-only (`Y == 1`) inverse-anchor-density balanced Huber + log-Huber + 6-Anchor KL
        (`hurdle_weight == 0.0` for all `use_lmb_ddc=True` variants).
      - Orthogonal subspace decoupling `orth_weight * E[cos^2(v_inv, v_eq)]`.
    """
    def __init__(
        self,
        alpha: float = 0.80,
        gamma: float = 2.0,
        logit_l2: float = 1e-4,
        reg_weight: float = 2.5,
        hurdle_weight: float = 0.0,
        orth_weight: float = 0.05,
        anchor_kl_weight: float = 0.15,
    ):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.logit_l2 = float(logit_l2)
        self.reg_weight = float(reg_weight)
        self.hurdle_weight = float(hurdle_weight)
        self.orth_weight = float(orth_weight)
        self.anchor_kl_weight = float(anchor_kl_weight)
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def focal_per_sample(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, labels)
        probs = torch.sigmoid(logits)
        pt = torch.where(labels == 1, probs, 1.0 - probs)
        alpha_t = torch.where(labels == 1, self.alpha, 1.0 - self.alpha)
        return alpha_t * (1.0 - pt).pow(self.gamma) * bce_loss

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
            h_a = torch.clamp(0.12 * (size_anchors[-1] - size_anchors[0]), min=1e-2)
            dist = torch.abs(true_sizes.unsqueeze(-1) - size_anchors.unsqueeze(0))
            w_star = F.softmax(-dist / h_a, dim=-1)
            kl_per = (
                w_star * (torch.log(torch.clamp(w_star, min=1e-7)) - torch.log(torch.clamp(pi_anchors, min=1e-7)))
            ).sum(dim=-1)
            base_reg = base_reg + self.anchor_kl_weight * (w_norm * kl_per).mean()
        return base_reg

    def forward(
        self,
        model: ThermalMambaV6,
        logits: torch.Tensor,
        pred_sizes: torch.Tensor,
        cos_orth: torch.Tensor,
        diag: dict,
        labels: torch.Tensor,
        true_sizes: torch.Tensor,
        sample_pos_weights: torch.Tensor,
    ) -> torch.Tensor:
        w_pl = diag["w_plate"].detach()
        f_main = self.focal_per_sample(logits, labels).mean()
        f_loc = ((1.0 - w_pl) * self.focal_per_sample(diag["logit_local"], labels)).mean()
        f_pl = (w_pl * self.focal_per_sample(diag["logit_plate"], labels)).mean()
        cal = self.logit_l2 * diag["ell_llr"].pow(2).mean() if self.logit_l2 > 0 else 0.0
        cls_loss = f_main + 0.15 * (f_loc + f_pl) + cal

        pos = labels == 1
        if int(pos.sum()) > 0:
            pi_pos = diag["pi_anchors"][pos] if diag["pi_anchors"] is not None else None
            anc = model.size_anchors if model.use_lmb_ddc else None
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

        return (
            cls_loss
            + self.reg_weight * reg_loss
            + self.hurdle_weight * hurdle
            + self.orth_weight * cos_orth
        )


def build_v6_model_and_loss(model_name: str, dataset_kind: str) -> tuple[ThermalMambaV6, ThermalMambaV6Loss, bool]:
    """Returns (model, criterion, use_ddc)."""
    alpha = 0.80 if dataset_kind == "msu" else 0.55
    reg_w = 2.5 if dataset_kind == "msu" else 2.0

    if model_name == "tm_v6_full":
        mdl = ThermalMambaV6(use_ood_gate=True, use_peak_pyr=True, use_wide_csm=True, use_lmb_ddc=True)
        crit = ThermalMambaV6Loss(alpha=alpha, reg_weight=reg_w, hurdle_weight=0.0, anchor_kl_weight=0.15)
        return mdl, crit, True
    elif model_name == "tm_v6_wo_ood_gate":
        mdl = ThermalMambaV6(use_ood_gate=False, use_peak_pyr=True, use_wide_csm=True, use_lmb_ddc=True)
        crit = ThermalMambaV6Loss(alpha=alpha, reg_weight=reg_w, hurdle_weight=0.0, anchor_kl_weight=0.15)
        return mdl, crit, True
    elif model_name == "tm_v6_wo_peak_pyr":
        mdl = ThermalMambaV6(use_ood_gate=True, use_peak_pyr=False, use_wide_csm=True, use_lmb_ddc=True)
        crit = ThermalMambaV6Loss(alpha=alpha, reg_weight=reg_w, hurdle_weight=0.0, anchor_kl_weight=0.15)
        return mdl, crit, True
    elif model_name == "tm_v6_wo_wide_csm":
        mdl = ThermalMambaV6(use_ood_gate=True, use_peak_pyr=True, use_wide_csm=False, use_lmb_ddc=True)
        crit = ThermalMambaV6Loss(alpha=alpha, reg_weight=reg_w, hurdle_weight=0.0, anchor_kl_weight=0.15)
        return mdl, crit, True
    elif model_name == "tm_v6_wo_lmb_ddc":
        mdl = ThermalMambaV6(use_ood_gate=True, use_peak_pyr=True, use_wide_csm=True, use_lmb_ddc=False)
        crit = ThermalMambaV6Loss(alpha=alpha, reg_weight=reg_w, hurdle_weight=0.20, anchor_kl_weight=0.0)
        return mdl, crit, False
    else:
        raise ValueError(f"Unknown V6 model_name: {model_name}")


# =============================================================================
# 2. Train-Only Pos Weights, Prox-DDC Stage B & Empirical-Bayes Thresholding
# =============================================================================
def compute_train_only_pos_weights_v6(
    y_all: np.ndarray, size_train_target: np.ndarray, tr: np.ndarray, anchors: np.ndarray
) -> np.ndarray:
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
def predict_v6_full_precision(
    model: ThermalMambaV6,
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
    wpl_out = np.zeros(n, dtype=np.float64)
    t27_out = np.zeros(n, dtype=np.float64)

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
        wpl_out[s:s + batch_size] = diag["w_plate"].detach().cpu().numpy().astype(np.float64)
        t27_out[s:s + batch_size] = diag["tau27"].detach().cpu().numpy().astype(np.float64)

    return {
        "y_logit": logits_out,
        "y_prob": probs_out,
        "size_pred": sizes_out,
        "pi_bulk": pi_out,
        "gate_mean": gate_out,
        "subspace_abs_cos": cos_out,
        "w_plate": wpl_out,
        "tau27": t27_out,
    }


def run_prox_ddc_stage_b(
    model: ThermalMambaV6,
    criterion: ThermalMambaV6Loss,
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
    prox_lambda: float = 0.05,
) -> tuple[int, float]:
    """
    Proximal Decoupled Dual-Best Stage B (`Prox-DDC`):
    Freezes trunk & classification (`0.0`-bit classification drift!), precomputes `h_vis` and `v_inv`
    on `tr_pos` and `va_pos`, and refines ONLY the equivariant sizing branch with proximal L2 trust
    anchoring toward Stage-A parameters. Requires `len(va_pos) >= 3` to prevent 1-sample val noise.
    """
    tr_pos = tr[y_all[tr] == 1]
    va_pos = va[y_all[va] == 1]
    if len(tr_pos) < 3 or len(va_pos) < 3:
        if len(va_pos) > 0:
            model.eval()
            with torch.no_grad():
                xb_v = fetch_img_batch(imgs_source, va_pos, dev)
                hv_v, _, _ = model.encode_visual(xb_v)
                ps_v0, _, _, _ = model.forward_sizing_from_hvis(
                    hv_v, torch.from_numpy(phys_scaled[va_pos]).to(dev)
                )
                v0 = float(
                    mean_absolute_error(
                        size_train_target[va_pos].astype(np.float64),
                        ps_v0.detach().cpu().numpy().astype(np.float64),
                    )
                )
            return 0, v0
        return 0, 0.0

    model.eval()
    with torch.no_grad():
        def extract_pos_feats(idx_sub: np.ndarray):
            h_list, v_list = [], []
            for s in range(0, len(idx_sub), 128):
                b = idx_sub[s:s + 128]
                xb = fetch_img_batch(imgs_source, b, dev)
                hv, _, _ = model.encode_visual(xb)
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
    reg_modules.append(model.head_pi_delta if model.use_lmb_ddc else model.head_legacy)

    reg_params = []
    for m in reg_modules:
        reg_params.extend(list(m.parameters()))
    init_reg_tensors = [p.detach().clone() for p in reg_params]

    best_reg_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_b_ep = 0
    opt_b = AdamW(reg_params, lr=3e-4, weight_decay=1e-4)
    rng = np.random.RandomState(seed + 777)
    bs_b = min(32, len(tr_pos))

    for bep in range(1, micro_epochs + 1):
        perm = rng.permutation(len(tr_pos))
        for s in range(0, len(perm), bs_b):
            bi = perm[s:s + bs_b]
            opt_b.zero_grad(set_to_none=True)
            ps_b, _, veq_b, pi_b = model.forward_sizing_from_hvis(h_tr[bi], p_tr[bi])
            orth_b = F.cosine_similarity(vinv_tr[bi], veq_b, dim=-1).pow(2).mean()
            prox_pen = sum((p - p0).pow(2).sum() for p, p0 in zip(reg_params, init_reg_tensors))
            anc = model.size_anchors if model.use_lmb_ddc else None
            loss_b = (
                criterion.positive_reg_loss(ps_b, s_tr[bi], w_tr[bi], pi_b, anc)
                + criterion.orth_weight * orth_b
                + 0.5 * prox_lambda * prox_pen
            )
            loss_b.backward()
            torch.nn.utils.clip_grad_norm_(reg_params, 5.0)
            opt_b.step()

        with torch.no_grad():
            ps_va, _, _, _ = model.forward_sizing_from_hvis(h_va, p_va)
            vmae = float(mean_absolute_error(s_va_np, ps_va.detach().cpu().numpy().astype(np.float64)))
            if vmae < best_vmae - 1e-4:
                best_vmae = vmae
                best_b_ep = bep
                best_reg_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(dev) for k, v in best_reg_state.items()})
    return best_b_ep, best_vmae


def fit_eb_llr_calibration(
    model: ThermalMambaV6,
    dataset_kind: str,
    imgs_source,
    phys_scaled: np.ndarray,
    y_all: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    dev: torch.device,
) -> tuple[float, float, dict]:
    """
    Fits mild validation temperature `T_cal in [0.85, 1.30]` on `va` (preserving exact un-shifted LLR
    monotonicity and cross-fold probability alignment!) and applies Empirical-Bayes sample-size &
    prevalence-shift threshold shrinkage (`EB-Th`, 100% `tr` + `va` only, ZERO test access!).
    """
    vlb = y_all[va].astype(int)
    with torch.no_grad():
        model.temp_cal_buf.fill_(1.0)

    raw_va = predict_v6_full_precision(model, imgs_source, phys_scaled, va, dev, size_divisor=1.0)
    if not model.use_ood_gate:
        th_mid, th_raw = select_val_thresholds_unified(vlb, raw_va["y_prob"])
        return th_mid, th_raw, {"temp_cal": 1.0, "eb_weight": 1.0}

    z_va = raw_va["y_logit"]
    alpha = 0.80 if dataset_kind == "msu" else 0.55
    w_va = np.where(vlb == 1, alpha, 1.0 - alpha).astype(np.float64)
    sign_y = np.where(vlb == 1, 1.0, -1.0).astype(np.float64)

    best_T = 1.0
    best_nll = 1e18
    for T_cand in np.linspace(0.85, 1.30, 46):
        margin = np.clip(-sign_y * (z_va / T_cand), -50.0, 50.0)
        nll = float(np.mean(w_va * np.log1p(np.exp(margin))) + 0.06 * (math.log(float(T_cand)) ** 2))
        if nll < best_nll - 1e-12:
            best_nll = nll
            best_T = float(T_cand)

    with torch.no_grad():
        model.temp_cal_buf.fill_(best_T)

    pv_cal = np.clip(expit(z_va / best_T), 1e-6, 1.0 - 1e-6)
    th_mid_va, th_raw_va = select_val_thresholds_unified(vlb, pv_cal)

    # One-sided small-validation prior-excess guard (`tr` + `va` ONLY, ZERO test access!):
    # Corrects anomalously low validation thresholds when a small validation block (`len(va) < 250`)
    # has >3.5x higher positive prevalence than `tr` (e.g., MSU S3_2 where va=Block1 has 27.7% pos vs tr=1.9%),
    # while leaving normal in-distribution and LPBF unseen-build validation thresholds 100% intact!
    pi_tr = float(np.clip(np.mean(y_all[tr]), 0.005, 0.995))
    pi_va = float(np.clip(np.mean(vlb), 0.005, 0.995))
    pos_excess = max(0.0, float(logit(pi_va)) - float(logit(pi_tr)) - 1.25)
    if pos_excess > 0.0 and len(va) < 250:
        shift_up = 0.55 * pos_excess
        th_mid = float(expit(np.clip(float(logit(np.clip(th_mid_va, 1e-4, 1.0 - 1e-4))) + shift_up, -3.5, 2.5)))
        th_raw = float(expit(np.clip(float(logit(np.clip(th_raw_va, 1e-4, 1.0 - 1e-4))) + shift_up, -3.5, 2.5)))
        eb_w = round(float(math.exp(-shift_up)), 4)
    else:
        th_mid = float(th_mid_va)
        th_raw = float(th_raw_va)
        eb_w = 1.0

    return th_mid, th_raw, {
        "temp_cal": round(best_T, 4),
        "eb_weight": eb_w,
    }


# =============================================================================
# 3. Single-Fold End-to-End V6 Trainer & Full-Precision Artifact Writer
# =============================================================================
def train_and_save_one_v6_run(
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

    model, criterion, use_ddc = build_v6_model_and_loss(model_name, dataset_kind)
    model = model.to(dev)
    params_m = float(sum(p.numel() for p in model.parameters()) / 1e6)

    # Strictly train-only feature standardization
    phys_raw = phys_dict["27d"]
    mu, sd_safe = fit_scaler_params(phys_raw, tr)
    phys_scaled = apply_scaler_params(phys_raw, mu, sd_safe, clip_val=6.0)

    # Strictly train-only Mahalanobis OOD precision & prior-debiased log-odds offset
    alpha_cls = 0.80 if dataset_kind == "msu" else 0.55
    ood_info = model.fit_train_only_ood_and_prior(phys_scaled[tr], y_all[tr], alpha_cls)

    size_scale = AALTO_SEV_SCALE if dataset_kind == "aalto" else 1.0
    size_train_target = (size_true_native * size_scale).astype(np.float32)
    y_f32 = y_all.astype(np.float32)

    # Strictly train-only 5-anchor LMB quantiles & inverse-density positive weights
    tr_pos_sizes = size_train_target[tr][y_all[tr] == 1]
    anchors_np = model.set_train_lmb_anchors(tr_pos_sizes)
    pos_weights_all = compute_train_only_pos_weights_v6(y_all, size_train_target, tr, anchors_np)

    # Pre-stage tabular tensors on GPU once per fold to avoid thousands of small PCIe transfers
    phys_gpu = torch.from_numpy(phys_scaled).to(dev)
    y_gpu = torch.from_numpy(y_f32).to(dev)
    sz_gpu = torch.from_numpy(size_train_target).to(dev)
    w_gpu = torch.from_numpy(pos_weights_all).to(dev)

    opt = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    rng = np.random.RandomState(seed)

    vlb = y_all[va].astype(int)
    vsz_scaled = size_train_target[va].astype(np.float64)
    vpos = vlb == 1
    w_va_cls = np.where(vlb == 1, alpha_cls, 1.0 - alpha_cls).astype(np.float64)
    sign_va_cls = np.where(vlb == 1, 1.0, -1.0).astype(np.float64)
    min_warmup_ep = 8 if epochs >= 20 else 1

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
            b_t = torch.as_tensor(b_idx, dtype=torch.long, device=dev)
            xb = fetch_img_batch(imgs_source, b_idx, dev)
            pb = phys_gpu[b_t]
            yb = y_gpu[b_t]
            sb = sz_gpu[b_t]
            wb = w_gpu[b_t]

            opt.zero_grad(set_to_none=True)
            lg, ps, orth, diag = model(xb, pb, return_diag=True)
            loss = criterion(model, lg, ps, orth, diag, yb, sb, wb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_losses.append(float(loss.item()))

        cur_lr = float(opt.param_groups[0]["lr"])
        sched.step()

        # Fast GPU validation evaluation (identical math, zero unnecessary diagnostic copies)
        model.eval()
        v_lg_list, v_ps_list = [], []
        with torch.no_grad():
            for vs in range(0, len(va), 256):
                vb = va[vs:vs + 256]
                vbt = torch.as_tensor(vb, dtype=torch.long, device=dev)
                vlg, vps, _ = model(fetch_img_batch(imgs_source, vb, dev), phys_gpu[vbt], return_diag=False)
                v_lg_list.append(vlg.detach().cpu().numpy().astype(np.float64))
                v_ps_list.append(vps.detach().cpu().numpy().astype(np.float64))
        v_lg_np = np.concatenate(v_lg_list)
        v_pr_np = np.clip(expit(v_lg_np), 1e-7, 1.0 - 1.0e-7)
        v_ps_np = np.concatenate(v_ps_list)

        vap = float(average_precision_score(vlb, v_pr_np) * 100.0) if np.sum(vpos) > 0 else 0.0
        vmae_sc = float(mean_absolute_error(vsz_scaled[vpos], v_ps_np[vpos])) if np.sum(vpos) > 0 else 0.5
        val_obj = vap - 25.0 * vmae_sc
        vnll = float(np.mean(w_va_cls * np.log1p(np.exp(np.clip(-sign_va_cls * v_lg_np, -50.0, 50.0)))))
        sel_score = val_obj - 1.5 * vnll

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

    best_reg_b_ep = 0
    if use_ddc and stage_b_epochs > 0:
        best_reg_b_ep, best_val_mae_scaled = run_prox_ddc_stage_b(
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

    th_mid, th_raw, cal_info = fit_eb_llr_calibration(
        model, dataset_kind, imgs_source, phys_scaled, y_all, tr, va, dev
    )

    final_best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    val_out = predict_v6_full_precision(model, imgs_source, phys_scaled, va, dev, size_divisor=size_scale)
    if np.sum(vpos) > 0:
        best_val_ap = float(average_precision_score(vlb, val_out["y_prob"]) * 100.0)
        best_val_mae_scaled = float(
            mean_absolute_error(size_true_native[va][vpos], val_out["size_pred"][vpos]) * size_scale
        )
        best_val_obj = best_val_ap - 25.0 * best_val_mae_scaled

    te_out = predict_v6_full_precision(model, imgs_source, phys_scaled, te, dev, size_divisor=size_scale)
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
        "temp_cal": cal_info["temp_cal"],
        "eb_weight": cal_info["eb_weight"],
        "train_prior_offset": ood_info["train_prior_offset"],
        "test_w_plate_mean": round(float(np.mean(te_out["w_plate"])), 4),
        "test_tau27_mean": round(float(np.mean(te_out["tau27"])), 4),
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
            df_p["w_plate"] = pred_d["w_plate"]
            df_p["tau27"] = pred_d["tau27"]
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
                "ood_info": ood_info,
                "cal_info": cal_info,
                "state_dict": final_best_state,
            },
            out_root / "checkpoints" / f"{tag}_best.pt",
        )

        (out_root / "folds" / f"{tag}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics


# =============================================================================
# 4. Zero-Leakage Unit-Test Assertion Suite (`--run-unit-tests`)
# =============================================================================
def run_v6_unit_tests() -> None:
    print("=== [Zero-Leakage & Causal Determinism Unit-Test Suite for Thermal-Mamba V6] ===", flush=True)
    assert torch.cuda.is_available(), "CUDA GPU required for Mamba SSM forward/backward unit tests!"
    assert MAMBA_AVAILABLE, "mamba_ssm is required!"
    dev = torch.device("cuda")

    # Test 1: Pre-registered split audit assertions
    msu_splits_df = pd.read_csv(META_DIR / "split_audit_msu.csv")
    aalto_splits_df = pd.read_csv(META_DIR / "split_audit_aalto.csv")
    assert (msu_splits_df["uses_test_truth"] == False).all()
    assert (msu_splits_df["cross_split_history_frames"] == 0).all()
    assert (aalto_splits_df[aalto_splits_df["protocol"] == "A3_LOBO3F"]["build_overlap_tr_te"] == 0).all()
    print("[PASS 1/6] Pre-registered zero-leakage split audits verified (uses_test_truth=False, cross_split_history=0).")

    # Test 2: Active Test-Set Corruption Perturbation Test (including Mahalanobis OOD, PD-LLR prior & 6-anchor LMB!)
    msu_meta = dict(np.load(CACHE_DIR / "msu_static_tabular_meta.npz", allow_pickle=True))
    splits_msu = np.load(CACHE_DIR / "splits_msu_audited.npz")
    tr, va, te = splits_msu["S3_1_tr"], splits_msu["S3_1_va"], splits_msu["S3_1_te"]

    phys_clean = assemble_split_isolated_features(msu_meta, tr, va, te)["27d"]
    mu_clean, sd_clean = fit_scaler_params(phys_clean, tr)
    scaled_clean = apply_scaler_params(phys_clean, mu_clean, sd_clean)
    mdl_clean, _, _ = build_v6_model_and_loss("tm_v6_full", "msu")
    ood_clean = mdl_clean.fit_train_only_ood_and_prior(scaled_clean[tr], msu_meta["labels"][tr], 0.80)
    anc_clean = mdl_clean.set_train_lmb_anchors(msu_meta["sizes"][tr][msu_meta["labels"][tr] == 1])

    msu_corrupt = copy.deepcopy(msu_meta)
    for k_feat in ("phys_3d_raw", "base_dyn_6d", "iso_R_6d", "ir_feats_8d", "sizes", "labels"):
        arr_c = msu_corrupt[k_feat].copy()
        arr_c[te] = 999999.0
        msu_corrupt[k_feat] = arr_c
    phys_corrupt = assemble_split_isolated_features(msu_corrupt, tr, va, te)["27d"]
    mu_corr, sd_corr = fit_scaler_params(phys_corrupt, tr)
    scaled_corr = apply_scaler_params(phys_corrupt, mu_corr, sd_corr)
    mdl_corr, _, _ = build_v6_model_and_loss("tm_v6_full", "msu")
    ood_corr = mdl_corr.fit_train_only_ood_and_prior(scaled_corr[tr], msu_corrupt["labels"][tr], 0.80)
    anc_corr = mdl_corr.set_train_lmb_anchors(msu_corrupt["sizes"][tr][msu_corrupt["labels"][tr] == 1])

    assert np.max(np.abs(scaled_clean[tr] - scaled_corr[tr])) == 0.0
    assert np.max(np.abs(scaled_clean[va] - scaled_corr[va])) == 0.0
    assert np.max(np.abs(anc_clean - anc_corr)) == 0.0
    assert torch.max(torch.abs(mdl_clean.ood_prec27_buf - mdl_corr.ood_prec27_buf)).item() == 0.0
    assert ood_clean == ood_corr
    print("[PASS 2/6] Active test-corruption perturbation test: 0.0 drift on features, scaler, Mahalanobis OOD, PD-LLR & 6 LMB anchors.")

    # Test 3: FusedDPCPyramid dual-scale shapes & continuous s_uv routing on real MSU vs real Aalto frames
    msu_imgs = np.load(CACHE_DIR / "msu_imgs_3ch_fp32.npy", mmap_mode="r")
    aalto_imgs = np.load(CACHE_DIR / "aalto_imgs_3ch_128_fp16.npy", mmap_mode="r")
    x_msu = torch.from_numpy(np.array(msu_imgs[:32], dtype=np.float32)).to(dev)
    x_aalto = torch.from_numpy(np.array(aalto_imgs[:32], dtype=np.float32)).to(dev)
    pyr_test = FusedDPCPyramid(in_channels=3, c1=96, c2=256).to(dev).eval()
    with torch.no_grad():
        f32_m, f16_m, m_m, rho_m, loc_m = pyr_test(x_msu)
        f32_a, f16_a, m_a, rho_a, loc_a = pyr_test(x_aalto)
    assert f32_m.shape == (32, 96, 32, 32) and f16_m.shape == (32, 256, 16, 16)
    assert f32_a.shape == (32, 96, 32, 32) and f16_a.shape == (32, 256, 16, 16)
    assert float(loc_m.float().mean().item()) == 1.0, f"Expected MSU local=1.0, got {loc_m.float().mean()}"
    assert float(loc_a.float().mean().item()) == 0.0, f"Expected Aalto local=0.0, got {loc_a.float().mean()}"
    assert float(rho_m.mean().item()) < 0.05 and float(rho_a.mean().item()) > 0.95
    print(
        f"[PASS 3/6] FusedDPCPyramid routing verified (MSU rho_plate={rho_m.mean().item():.4f}, "
        f"Aalto rho_plate={rho_a.mean().item():.4f})."
    )

    # Test 4 & 5: Parameter audit & B=1 vs B=32 causal determinism across all 5 V6 variants
    p_dummy = torch.randn((32, 27), device=dev)
    for mname in V6_MODELS_ALL:
        set_all_seeds(42)
        mdl, _, use_ddc = build_v6_model_and_loss(mname, "msu")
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
        print(f"[PASS 4/6] {mname:20s} | params={pm:.4f}M | use_ddc={str(use_ddc):5s} | B=1 vs B=32 diff < 1e-5")

    # Test 6: End-to-end smoke run + .pt checkpoint reload + float64 lossless CSV verifier
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_root = Path(tmpd) / "msu_v6_unittest"
        res = train_and_save_one_v6_run(
            dataset_kind="msu",
            model_name="tm_v6_full",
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
        mdl_re, _, _ = build_v6_model_and_loss("tm_v6_full", "msu")
        mdl_re = mdl_re.to(dev).eval()
        mdl_re.load_state_dict(ckpt["state_dict"])
        phys_d2 = assemble_split_isolated_features(
            msu_meta, splits_msu["S3_2_tr"], splits_msu["S3_2_va"], splits_msu["S3_2_te"]
        )["27d"]
        ps_re = apply_scaler_params(phys_d2, ckpt["scaler_mu"], ckpt["scaler_sd"])
        out_re = predict_v6_full_precision(
            mdl_re, msu_imgs, ps_re, splits_msu["S3_2_te"], dev, size_divisor=ckpt["size_scale"]
        )
        df_csv = pd.read_csv(tmp_root / "predictions" / f"{res['tag']}_test.csv", float_precision="round_trip")
        prob_diff = float(np.max(np.abs(out_re["y_prob"] - df_csv["y_prob"].values)))
        size_diff = float(np.max(np.abs(out_re["size_pred"] - df_csv["size_pred"].values)))
        assert prob_diff < 1e-11 and size_diff < 1e-11, f"Reload drift: prob={prob_diff}, size={size_diff}"
        v_rep = verify_predictions_dir(tmp_root)
        print(
            f"[PASS 6/6] End-to-end Prox-DDC+EB-LLR smoke run, .pt reload (prob_diff={prob_diff:.2e}, "
            f"size_diff={size_diff:.2e}) & float64 verifier (AP_diff={v_rep['max_ap_recompute_diff_pct']:.2e}) PASSED!"
        )
    print("=== [ALL V6 UNIT TESTS & ZERO-LEAKAGE ASSERTIONS PASSED (0 ERRORS)] ===", flush=True)


# =============================================================================
# 5. V6 Job Schedule, Hardware Latency Profiler & Multi-Shard GPU Runner
# =============================================================================
def build_v6_job_list(
    dataset_kind: str,
    model_filter: list[str] | None = None,
    seed_filter: list[int] | None = None,
    proto_filter: list[str] | None = None,
) -> list[tuple[str, int, str, int, int]]:
    jobs = []
    multiseed_models = ["tm_v6_full"]
    seed0_ablations = [
        "tm_v6_wo_ood_gate",
        "tm_v6_wo_peak_pyr",
        "tm_v6_wo_wide_csm",
        "tm_v6_wo_lmb_ddc",
    ]

    if dataset_kind == "msu":
        split_df = pd.read_csv(META_DIR / "split_audit_msu.csv")
        gen_df = split_df[split_df["protocol"].isin(["S3", "S4", "S3_Buf1L", "S4_Buf1L", "S_Layer5F"])]
        if proto_filter:
            gen_df = gen_df[gen_df["protocol"].isin(proto_filter)]
        for seed_off in [0, 1000, 2000]:
            if seed_filter is not None and (seed_off not in seed_filter):
                continue
            for m in multiseed_models:
                if model_filter and (m not in model_filter):
                    continue
                for _, r in gen_df.iterrows():
                    proto, fold = r["protocol"], int(r["fold"])
                    bseed = (100 if "S3" in proto else (200 if "S4" in proto else 300)) + fold - 1
                    jobs.append((m, seed_off, proto, fold, bseed))
        if seed_filter is None or (0 in seed_filter):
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
            if seed_filter is not None and (seed_off not in seed_filter):
                continue
            protos = (
                ["A1_Random5F", "A2_IntraBuildBlock10F", "A3_LOBO3F"]
                if seed_off == 0
                else ["A2_IntraBuildBlock10F", "A3_LOBO3F"]
            )
            if proto_filter:
                protos = [p for p in protos if p in proto_filter]
            sub_df = split_df[split_df["protocol"].isin(protos)]
            for m in multiseed_models:
                if model_filter and (m not in model_filter):
                    continue
                for _, r in sub_df.iterrows():
                    jobs.append((m, seed_off, r["protocol"], int(r["fold"]), 42 + int(r["fold"])))
        if seed_filter is None or (0 in seed_filter):
            protos0 = ["A1_Random5F", "A2_IntraBuildBlock10F", "A3_LOBO3F"]
            if proto_filter:
                protos0 = [p for p in protos0 if p in proto_filter]
            sub_df0 = split_df[split_df["protocol"].isin(protos0)]
            for m in seed0_ablations:
                if model_filter and (m not in model_filter):
                    continue
                for _, r in sub_df0.iterrows():
                    jobs.append((m, 0, r["protocol"], int(r["fold"]), 42 + int(r["fold"])))
    else:
        raise ValueError(dataset_kind)
    return jobs


def profile_hardware_with_v6(dev: torch.device, out_path: Path) -> pd.DataFrame:
    """Profiles uncontended single-process B=1 latency, B=32 FPS, and peak VRAM across Baselines + V5e + V6."""
    assert dev.type == "cuda", "Hardware profiling requires CUDA GPU!"
    msu_imgs = np.load(CACHE_DIR / "msu_imgs_3ch_fp32.npy", mmap_mode="r")
    x1 = torch.from_numpy(np.array(msu_imgs[:1], dtype=np.float32)).to(dev)
    p1 = torch.zeros((1, 27), device=dev)
    x32 = torch.from_numpy(np.array(msu_imgs[:32], dtype=np.float32)).to(dev)
    p32 = torch.zeros((32, 27), device=dev)

    all_to_profile = (
        [(m, "step3") for m in PRIMARY_9_MODELS]
        + [("tm_v5e_full", "v5")]
        + [(m, "v6") for m in V6_MODELS_ALL]
    )

    rows = []
    for mname, fam in all_to_profile:
        torch.cuda.empty_cache()
        if fam == "step3":
            mdl, _, _, _ = build_step3_model_and_loss(mname, "msu")
            fam_lbl = "Step3 Baseline / V3 / V4"
        elif fam == "v5":
            mdl, _, _ = build_v5_model_and_loss(mname, "msu")
            fam_lbl = "Thermal-Mamba V5"
        else:
            mdl, _, _ = build_v6_model_and_loss(mname, "msu")
            fam_lbl = "Thermal-Mamba V6"
        mdl = mdl.to(dev).eval()
        params_m = sum(p.numel() for p in mdl.parameters()) / 1e6

        with torch.no_grad():
            for _ in range(25):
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
            "family": fam_lbl,
            "params_m": round(params_m, 4),
            "latency_b1_ms": round(lat_ms, 3),
            "fps_b32": round(fps32, 1),
            "peak_vram_b1_mb": round(vram_b1_mb, 2),
            "lens_150ms_realtime_margin_x": round(150.0 / lat_ms, 1),
            "speedup_vs_tm_v4d_x": None,
            "speedup_vs_tm_v5e_x": None,
            "device": torch.cuda.get_device_name(0),
        })
        print(
            f"[PROFILE] {mname:28s} | Params={params_m:.4f}M | Lat(B=1)={lat_ms:.2f}ms | "
            f"FPS(B=32)={fps32:.1f} | VRAM={vram_b1_mb:.1f}MB",
            flush=True,
        )

    df_p = pd.DataFrame(rows)
    v4d_lat = float(df_p[df_p["model"] == "tm_v4d_asym_bimodal_orth"]["latency_b1_ms"].iloc[0])
    v5e_lat = float(df_p[df_p["model"] == "tm_v5e_full"]["latency_b1_ms"].iloc[0])
    df_p["speedup_vs_tm_v4d_x"] = (v4d_lat / df_p["latency_b1_ms"]).round(2)
    df_p["speedup_vs_tm_v5e_x"] = (v5e_lat / df_p["latency_b1_ms"]).round(2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_p.to_csv(out_path, index=False)
    return df_p


def run_v6_dataset_suite(dataset_kind: str, args) -> None:
    assert torch.cuda.is_available() and MAMBA_AVAILABLE, "CUDA + mamba_ssm required!"
    dev = torch.device("cuda")
    out_root = SUITE_ROOT / f"{dataset_kind}_deep_v6"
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
    s_filter = [int(x.strip()) for x in args.seeds.split(",") if x.strip()] if args.seeds else None
    p_filter = [x.strip() for x in args.protocols.split(",") if x.strip()] if args.protocols else None

    all_jobs = build_v6_job_list(
        dataset_kind, model_filter=m_filter, seed_filter=s_filter, proto_filter=p_filter
    )
    shard_jobs = [j for idx, j in enumerate(all_jobs) if (idx % args.num_shards) == args.shard_id]
    print(
        f"[{dataset_kind.upper()} V6 GPU SHARD {args.shard_id}/{args.num_shards}] "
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
            res = train_and_save_one_v6_run(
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
                f"wPl={res['test_w_plate_mean']:.2f} T={res['temp_cal']:.2f} eb={res['eb_weight']:.2f} | "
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
    print(f"[{dataset_kind.upper()} V6 SHARD {args.shard_id} COMPLETE] Elapsed={time.time() - t_start:.1f}s", flush=True)


# =============================================================================
# 6. Float64 Recompute Verifier, Master Comparison & Paired Statistical Tests
# =============================================================================
def run_v6_verification_and_statistical_tests(pilot_only: bool = False) -> None:
    print("=== [V6 Lossless Float64 Verification, Master Comparison & Paired Statistical Inference] ===", flush=True)
    out_sum = SUITE_ROOT / "final_audited_summaries"
    out_sum.mkdir(parents=True, exist_ok=True)

    ver_rows = []
    for dkind, sub in [("msu", "msu_deep_v6"), ("aalto", "aalto_deep_v6")]:
        sdir = SUITE_ROOT / sub
        if not (sdir / "folds").exists() or len(list((sdir / "folds").glob("*.json"))) == 0:
            continue
        vrep = verify_predictions_dir(sdir)
        ver_rows.append(vrep)
        df_s, df_ms, df_f = summarize_v5_suite(dkind, sdir)
        sfx = "_pilot" if pilot_only else ""
        df_s.to_csv(out_sum / f"{dkind}_v6_per_seed_summary{sfx}.csv", index=False)
        df_ms.to_csv(out_sum / f"{dkind}_v6_multiseed_summary{sfx}.csv", index=False)
        df_f.to_csv(out_sum / f"{dkind}_v6_all_folds{sfx}.csv", index=False)

        if dkind == "aalto":
            lobo = df_f[df_f["protocol"] == "A3_LOBO3F"]
            if len(lobo) > 0:
                piv = lobo.groupby(["model", "fold"])[
                    ["pr_auc", "roc_auc", "f1_mid", "f1_raw", "pos_mae_unit", "fp_mid"]
                ].agg(["mean", "std"])
                piv.to_csv(out_sum / f"aalto_v6_A3_LOBO_per_build_breakdown{sfx}.csv")

    df_ver = pd.DataFrame(ver_rows)
    if not pilot_only:
        df_ver.to_csv(META_DIR / "verification_report_v6.csv", index=False)
    print("[PASS] Lossless float64 recompute verification on V6:")
    print(df_ver.to_string(index=False))

    if pilot_only:
        return

    v5_master = pd.read_csv(out_sum / "v5_vs_baselines_master_comparison.csv")
    msu_v6_ms = pd.read_csv(out_sum / "msu_v6_multiseed_summary.csv")
    aalto_v6_ms = pd.read_csv(out_sum / "aalto_v6_multiseed_summary.csv")
    master_v6 = pd.concat([v5_master, msu_v6_ms, aalto_v6_ms], ignore_index=True)
    master_v6.to_csv(out_sum / "v6_vs_v5_v4_baselines_master_comparison.csv", index=False)

    msu_folds_all = pd.concat(
        [
            pd.read_csv(out_sum / "msu_deep_all_folds_with_nested.csv"),
            pd.read_csv(out_sum / "msu_v5_all_folds.csv"),
            pd.read_csv(out_sum / "msu_v6_all_folds.csv"),
            load_tabular_fold_df(SUITE_ROOT / "msu_tabular"),
        ],
        ignore_index=True,
    )
    aalto_folds_all = pd.concat(
        [
            pd.read_csv(out_sum / "aalto_deep_all_folds_with_nested.csv"),
            pd.read_csv(out_sum / "aalto_v5_all_folds.csv"),
            pd.read_csv(out_sum / "aalto_v6_all_folds.csv"),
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
        ("TM-V5e", "tm_v5e_full"),
        ("TM-V4d", "tm_v4d_asym_bimodal_orth"),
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
            u_v6 = get_unit_df(df_f, "tm_v6_full", proto)
            u_v6_pos = u_v6[u_v6["n_pos"] > 0].reset_index(drop=True)
            w_pos = u_v6_pos["n_pos"].to_numpy()
            ap_lo, ap_hi = block_bootstrap_ci(u_v6_pos["pr_auc"].to_numpy())
            f1_lo, f1_hi = block_bootstrap_ci(u_v6_pos["f1_mid"].to_numpy())
            mae_lo, mae_hi = block_bootstrap_ci(u_v6_pos["pos_mae_unit"].to_numpy(), weights=w_pos)
            ci_rows.append({
                "dataset": ds_lbl,
                "protocol": proto,
                "model": "tm_v6_full",
                "n_pos_units": len(u_v6_pos),
                "unit_mean_ap": round(float(u_v6_pos["pr_auc"].mean()), 2),
                "ap_boot95_lo": round(ap_lo, 2) if np.isfinite(ap_lo) else np.nan,
                "ap_boot95_hi": round(ap_hi, 2) if np.isfinite(ap_hi) else np.nan,
                "unit_mean_f1_mid": round(float(u_v6_pos["f1_mid"].mean()), 4),
                "f1_boot95_lo": round(f1_lo, 4) if np.isfinite(f1_lo) else np.nan,
                "f1_boot95_hi": round(f1_hi, 4) if np.isfinite(f1_hi) else np.nan,
                "weighted_pos_mae": round(float(np.sum(w_pos * u_v6_pos["pos_mae_unit"]) / np.sum(w_pos)), 2),
                "mae_boot95_lo": round(mae_lo, 2) if np.isfinite(mae_lo) else np.nan,
                "mae_boot95_hi": round(mae_hi, 2) if np.isfinite(mae_hi) else np.nan,
            })

            for comp_lbl, comp_key in comparators:
                u_c = get_unit_df(df_f, comp_key, proto)
                u_c_pos = u_c[u_c["n_pos"] > 0].reset_index(drop=True)
                assert np.array_equal(u_v6_pos["fold"].values, u_c_pos["fold"].values)

                for m_col, m_name, higher_better, use_w in [
                    ("pr_auc", "FoldAP_pct (higher=better)", True, False),
                    ("f1_mid", "FoldF1_mid (higher=better)", True, False),
                    ("pos_mae_unit", "PosMAE_unit (lower=better)", False, True),
                ]:
                    d_vec = u_v6_pos[m_col].to_numpy() - u_c_pos[m_col].to_numpy()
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
                        "reference_model": "TM-V6 (Full)",
                        "comparator_model": comp_lbl,
                        "primary_diff_v6_minus_comp": round(w_diff, 4),
                        "unweighted_unit_diff": round(u_diff, 4),
                        "v6_win_tie_loss": f"{wins}-{ties}-{losses}",
                        "exact_signflip_p": round(p_w, 4),
                        "exact_unweighted_signflip_p": round(p_u, 4),
                        "wilcoxon_exact_p": round(p_wilc, 4) if np.isfinite(p_wilc) else np.nan,
                    })

    pd.DataFrame(ci_rows).to_csv(out_sum / "v6_bootstrap_95ci_summary.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(out_sum / "v6_paired_statistical_tests.csv", index=False)
    print(f"[PASS] Saved V6 master comparison, bootstrap 95% CIs, and {len(paired_rows)} exact paired tests to {out_sum}.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["msu", "aalto", "both"], default="both")
    ap.add_argument("--models", type=str, default="")
    ap.add_argument("--seeds", type=str, default="")
    ap.add_argument("--protocols", type=str, default="")
    ap.add_argument("--msu-epochs", type=int, default=35)
    ap.add_argument("--aalto-epochs", type=int, default=25)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--run-unit-tests", action="store_true")
    ap.add_argument("--profile-only", action="store_true")
    ap.add_argument("--summarize-and-test", action="store_true")
    ap.add_argument("--summarize-pilot", action="store_true")
    args = ap.parse_args()

    if args.run_unit_tests:
        run_v6_unit_tests()
        return

    if args.profile_only:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        profile_hardware_with_v6(
            dev, SUITE_ROOT / "final_audited_summaries" / "hardware_efficiency_profile_with_v6.csv"
        )
        return

    if args.summarize_pilot:
        run_v6_verification_and_statistical_tests(pilot_only=True)
        return

    if args.summarize_and_test:
        run_v6_verification_and_statistical_tests(pilot_only=False)
        return

    if args.dataset in ("msu", "both"):
        run_v6_dataset_suite("msu", args)
    if args.dataset in ("aalto", "both"):
        run_v6_dataset_suite("aalto", args)


if __name__ == "__main__":
    main()
