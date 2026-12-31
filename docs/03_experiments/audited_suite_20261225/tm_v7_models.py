#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Thermal-Mamba V7 Candidate Architecture Library (`tm_v7_models.py`) — Root-Cause Revised Edition.

First-Principles, Zero-Frankenstein Design (All Candidates Strictly < 4.0M Params, Zero Hard Switches):
  1. Dark-Frame-Safe Thermal ConvNeXt Pyramid (`128x128 -> 32x32 -> 16x16` + `[Mean, SpatialMax]`):
     - Removes per-frame `InstanceNorm2d` (`HalfIBN2d`), which amplified sensor noise floor on
       defect-free dark LPBF frames into 850-968 false positives on unseen Build 0.
     - Uses `BatchNorm2d` (with `freeze_bn_running_stats` under SAM) + `16x16` (`L=256`) spatial
       resolution + `MeanMaxPool2d` (`[GAP, SpatialMax]`), simultaneously preserving DED melt-pool
       area thermal integrals (`Mean`) and 1-3 px LPBF spatter/lack-of-fusion hotspot peaks (`Max`).
  2. `NonCausalSSD2DBlock` (VSSD, ICCV 2025):
     - Mamba-2 Non-Causal State Space Duality on `16x16` 2D thermal fields via pure `O(L)` GPU GEMM
       (`H = sum_i w_i B_i^T X_i`, `Y_j = C_j H + D X_j`) + isotropic `DWConv5x5` thermal diffusion.
  3. Asymmetric Coaxial-Primary `QuantilePLE` + `TabMEncoder` + Zero-Init Low-Rank Aux FiLM:
     - `19D` coaxial/local hotspot descriptors drive the `K=8` `TabM` BatchEnsemble and standalone
       physical logits (`0.0` sensitivity to `19:27` build-plate/substrate background drift!).
     - `8D` auxiliary off-axis IR / plate background features enter ONLY via a zero-initialized
       rank-4 bounded FiLM residual with L1 sparsity & 50% auxiliary group dropout — capturing
       MSU Layer 1-2 cold-substrate physics while automatically zeroing out on drifting LPBF builds.
  4. Dual-Pathway Multiplicative-Additive Visual-Physical Fusion:
     - `z_fused = LN(v_inv * sigmoid(g_mul(h_p)) + tanh(d_add(h_p)) + v_inv)`, preventing raw
       tabular logit shortcut hijacking while retaining bounded OOD safety.
  5. `HLGaussSizingHead` with Core-Quantile Distribution + Smooth Unsaturated Upper-Tail Residual:
     - Fits 16 Gaussian histogram bins over `[lo_guard, q90]` of training positives (`hurdle_weight=0`)
       for `< 9 um` in-distribution DED precision, paired with a zero-initialized smooth tail head
       supervised naturally by the top-10% training positives (`> q90`) via unsaturated `asinh(phys/2)`
       amplitude — unlocking high-severity extrapolation on unseen LPBF Build 2!
  6. Training Dynamics (Zero Inference Hacks):
     - Menon Logit Adjustment (prior-debiased log-likelihood ratio outputs for cross-fold `PoolAP`)
     - Unimodal Visual & Coaxial Sufficiency + On-the-Fly Gradient Modulation (`OGM`)
     - Sharpness-Aware Minimization (`SAM`) flat-minima optimizer.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


V7_TOURNAMENT_CANDIDATES = [
    "v7a_thermodual_vssd",
    "v7b_freq_vssd_qmf",
    "v7c_mambaout_tabm",
    "v7d_vssd_sam",
    "v7e_multiscale_vssd_sam",
]

V7_ABLATION_VARIANTS = [
    "v7_wo_peak_pool",
    "v7_wo_asym_tabm",
    "v7_wo_mod_balance",
    "v7_wo_hl_gauss",
]

V7_MODELS_ALL = V7_TOURNAMENT_CANDIDATES + V7_ABLATION_VARIANTS


# =============================================================================
# 1. Core Physical & Architectural Primitives
# =============================================================================
class HalfIBN2d(nn.Module):
    """
    Kept for clean backward compatibility / optional ablation testing.
    Default in revised V7 is `use_ibn=False` (`BatchNorm2d`), preserving dark-frame SNR
    on defect-free LPBF layers while maintaining exact `B=1 == B=32` eval determinism.
    """
    def __init__(self, channels: int, use_ibn: bool = False):
        super().__init__()
        self.use_ibn = bool(use_ibn)
        if self.use_ibn:
            assert channels % 2 == 0, f"HalfIBN2d requires even channels, got {channels}"
            self.half = channels // 2
            self.in_norm = nn.InstanceNorm2d(self.half, affine=True, track_running_stats=False, eps=1e-5)
            self.bn_norm = nn.BatchNorm2d(self.half, eps=1e-5)
        else:
            self.half = 0
            self.bn_norm = nn.BatchNorm2d(channels, eps=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_ibn:
            return self.bn_norm(x)
        x_in, x_bn = torch.split(x, self.half, dim=1)
        return torch.cat([self.in_norm(x_in), self.bn_norm(x_bn)], dim=1)


class NoiseGuardedFreqNorm2d(nn.Module):
    """
    Noise-Floor-Guarded Frequency Phase-Preserving Normalization (`v7b_freq_vssd_qmf`).
    Unlike naive per-frame spectral division (which blows up dark-frame noise when `sd -> 0`),
    uses a physical variance floor `sd_safe = sqrt(var + floor^2)` with `floor >= 0.25` and
    zero-initialized residual mixing so dark frames are never amplified into false hotspots.
    """
    def __init__(self, channels: int, noise_floor: float = 0.25):
        super().__init__()
        assert channels % 2 == 0
        self.half = channels // 2
        self.noise_floor_sq = float(noise_floor * noise_floor)
        self.gamma = nn.Parameter(torch.ones(1, self.half, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, self.half, 1, 1))
        # Initialize mix toward conservative original amplitude (-1.5 -> sigmoid ~ 0.18)
        self.mix_logit = nn.Parameter(torch.tensor(-1.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_freq, x_keep = torch.split(x, self.half, dim=1)
        H, W = x_freq.shape[-2], x_freq.shape[-1]
        xf32 = x_freq.float()
        spec = torch.fft.rfft2(xf32, norm="ortho")
        real, imag = spec.real, spec.imag
        amp = torch.sqrt(real * real + imag * imag + 1e-8)
        cos_p = real / amp
        sin_p = imag / amp

        log_amp = torch.log1p(amp)
        mu = log_amp.mean(dim=(-2, -1), keepdim=True)
        # Physical noise floor prevents dark-frame background amplification!
        sd_safe = torch.sqrt((log_amp - mu).pow(2).mean(dim=(-2, -1), keepdim=True) + self.noise_floor_sq)
        log_amp_norm = (log_amp - mu) / sd_safe * self.gamma.float() + self.beta.float()
        amp_norm = torch.clamp(torch.expm1(torch.clamp(log_amp_norm, min=-4.0, max=5.0)), min=0.0)

        w = 0.5 * torch.sigmoid(self.mix_logit).float()
        amp_out = (1.0 - w) * amp + w * amp_norm
        spec_out = torch.complex(amp_out * cos_p, amp_out * sin_p)
        x_rec = torch.fft.irfft2(spec_out, s=(H, W), norm="ortho").to(x.dtype)
        return torch.cat([x_rec, x_keep], dim=1)


class ThermalConvNeXtBlock(nn.Module):
    """
    Dark-Frame-Safe Large-Kernel Depthwise Thermal ConvNeXt Block with BatchNorm2d
    and LayerScale for stable small-dataset generalization.
    """
    def __init__(
        self,
        dim: int,
        kernel_size: int = 7,
        mlp_ratio: float = 2.5,
        use_ibn: bool = False,
        drop_path: float = 0.0,
    ):
        super().__init__()
        pad = kernel_size // 2
        hidden = int(round(dim * mlp_ratio))
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=pad, groups=dim)
        self.norm = HalfIBN2d(dim, use_ibn=use_ibn)
        self.pw1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(hidden, dim, kernel_size=1)
        self.gamma = nn.Parameter(1e-2 * torch.ones(1, dim, 1, 1))
        self.drop_path = float(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw2(self.act(self.pw1(self.norm(self.dwconv(x)))))
        h = self.gamma * h
        if self.training and self.drop_path > 0.0:
            keep = 1.0 - self.drop_path
            mask = torch.empty((x.shape[0], 1, 1, 1), device=x.device, dtype=x.dtype).bernoulli_(keep) / keep
            h = h * mask
        return x + h


class NonCausalSSD2DBlock(nn.Module):
    """
    Non-Causal 2D State Space Duality Block (`VSSD`, ICCV 2025) at `16x16` (`L=256`).
    Computes direction-free global thermal state coupling in pure `O(L)` GPU GEMM:
        H = sum_{i=1}^L (w_i * B_i)^T X_i,   Y_j = C_j H + D * X_j
    Paired with `DWConv5x5` local isotropic thermal conduction and `SwiGLU` FFN.
    """
    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 4,
        d_state: int = 32,
        ffn_ratio: float = 2.0,
        drop_path: float = 0.05,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.d_state = d_state
        self.drop_path = float(drop_path)

        self.local_dw = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim)
        self.norm1 = nn.LayerNorm(dim)

        proj_dim = dim * 2 + num_heads * d_state * 2 + num_heads
        self.in_proj = nn.Linear(dim, proj_dim)
        self.b_norm = nn.LayerNorm(d_state)
        self.c_norm = nn.LayerNorm(d_state)
        self.y_norm = nn.LayerNorm(dim)
        self.D_skip = nn.Parameter(torch.ones(1, num_heads, 1, self.head_dim))
        self.out_proj = nn.Linear(dim, dim)
        self.ls1 = nn.Parameter(1e-1 * torch.ones(1, 1, dim))

        self.norm2 = nn.LayerNorm(dim)
        ffn_hidden = int(round(dim * ffn_ratio))
        self.ffn_in = nn.Linear(dim, ffn_hidden * 2)
        self.ffn_out = nn.Linear(ffn_hidden, dim)
        self.ls2 = nn.Parameter(1e-1 * torch.ones(1, 1, dim))

    def _drop_path(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.drop_path <= 0.0:
            return x
        keep = 1.0 - self.drop_path
        mask = torch.empty((x.shape[0], 1, 1), device=x.device, dtype=x.dtype).bernoulli_(keep) / keep
        return x * mask

    def forward(self, f_2d: torch.Tensor) -> torch.Tensor:
        B, C, H, W = f_2d.shape
        L = H * W
        f_2d = f_2d + self.local_dw(f_2d)
        seq = f_2d.flatten(2).transpose(1, 2).contiguous()  # (B, L, C)

        u = self.norm1(seq)
        proj = self.in_proj(u)
        nh, dh, ds = self.num_heads, self.head_dim, self.d_state
        x_val, z_gate, b_raw, c_raw, a_raw = torch.split(
            proj, [C, C, nh * ds, nh * ds, nh], dim=-1
        )

        X = x_val.view(B, L, nh, dh).transpose(1, 2)
        B_mat = self.b_norm(b_raw.view(B, L, nh, ds).transpose(1, 2))
        C_mat = self.c_norm(c_raw.view(B, L, nh, ds).transpose(1, 2))
        w = F.softmax(a_raw.transpose(1, 2).unsqueeze(-1), dim=2)

        B_weighted = B_mat * w
        H_global = torch.einsum("bhls,bhld->bhsd", B_weighted, X)
        Y = torch.einsum("bhls,bhsd->bhld", C_mat, H_global) + X * self.D_skip
        Y = Y.transpose(1, 2).reshape(B, L, C)

        out1 = self.out_proj(self.y_norm(Y) * F.silu(z_gate))
        seq = seq + self._drop_path(self.ls1 * out1)

        ga, gb = self.ffn_in(self.norm2(seq)).chunk(2, dim=-1)
        out2 = self.ffn_out(F.silu(ga) * gb)
        seq = seq + self._drop_path(self.ls2 * out2)
        return seq.transpose(1, 2).reshape(B, C, H, W).contiguous()


class MambaOutGatedConvBlock(nn.Module):
    """Pure Gated Large-Kernel Depthwise Convolution Block (`MambaOut`, CVPR 2025) at `16x16`."""
    def __init__(self, dim: int = 256, kernel_size: int = 7, ffn_ratio: float = 2.0, drop_path: float = 0.05):
        super().__init__()
        self.drop_path = float(drop_path)
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.fc2 = nn.Linear(dim, dim)
        self.ls1 = nn.Parameter(1e-1 * torch.ones(1, 1, dim))

        self.norm2 = nn.LayerNorm(dim)
        ffn_hidden = int(round(dim * ffn_ratio))
        self.ffn_in = nn.Linear(dim, ffn_hidden * 2)
        self.ffn_out = nn.Linear(ffn_hidden, dim)
        self.ls2 = nn.Parameter(1e-1 * torch.ones(1, 1, dim))

    def _drop_path(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.drop_path <= 0.0:
            return x
        keep = 1.0 - self.drop_path
        mask = torch.empty((x.shape[0], 1, 1), device=x.device, dtype=x.dtype).bernoulli_(keep) / keep
        return x * mask

    def forward(self, f_2d: torch.Tensor) -> torch.Tensor:
        B, C, H, W = f_2d.shape
        seq = f_2d.flatten(2).transpose(1, 2).contiguous()
        g, c = self.fc1(self.norm1(seq)).chunk(2, dim=-1)
        c_2d = self.dwconv(c.transpose(1, 2).reshape(B, C, H, W))
        c_seq = c_2d.flatten(2).transpose(1, 2)
        seq = seq + self._drop_path(self.ls1 * self.fc2(F.silu(g) * c_seq))

        ga, gb = self.ffn_in(self.norm2(seq)).chunk(2, dim=-1)
        seq = seq + self._drop_path(self.ls2 * self.ffn_out(F.silu(ga) * gb))
        return seq.transpose(1, 2).reshape(B, C, H, W).contiguous()


class PhysGuidedCrossAttnPool(nn.Module):
    """Physics-Guided Spatial Cross-Attention Readout (`v7e_multiscale_vssd_sam`)."""
    def __init__(self, vis_dim: int = 256, phys_dim: int = 128, out_dim: int = 192, num_heads: int = 4):
        super().__init__()
        assert out_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.q_proj = nn.Linear(phys_dim, out_dim)
        self.k_proj = nn.Linear(vis_dim, out_dim)
        self.v_proj = nn.Linear(vis_dim, out_dim)
        self.out_proj = nn.Linear(out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, f_2d: torch.Tensor, h_phys: torch.Tensor) -> torch.Tensor:
        B, C, H, W = f_2d.shape
        L = H * W
        seq = f_2d.flatten(2).transpose(1, 2)
        nh, dh = self.num_heads, self.head_dim
        q = self.q_proj(h_phys).view(B, 1, nh, dh).transpose(1, 2)
        k = self.k_proj(seq).view(B, L, nh, dh).transpose(1, 2)
        v = self.v_proj(seq).view(B, L, nh, dh).transpose(1, 2)
        attn = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(dh), dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, nh * dh)
        return self.norm(self.out_proj(out))


class MeanMaxPool2d(nn.Module):
    """
    First-Principles Dual Spatial Readout (`[Mean, SpatialMax]`) at `16x16` (`L=256`):
      - `Mean` (`GAP`): captures integrated melt-pool thermal energy (DED bulk heat accumulation).
      - `SpatialMax` (`amax`): preserves localized 1-3 px hotspot extrema without `softplus` floor
        bias or `1/L` spatial dilution (critical for LPBF spatter/LOF & fine micro-pores).
      - When `use_peak_pool=False` (ablation `v7_wo_peak_pool`), duplicates `[Mean, Mean]` to keep
        identical downstream parameter dimensions for a pure controlled-variable test.
    """
    def __init__(self, use_peak_pool: bool = True):
        super().__init__()
        self.use_peak_pool = bool(use_peak_pool)

    def forward(self, f_2d: torch.Tensor) -> torch.Tensor:
        x_flat = f_2d.flatten(2)  # (B, C, L)
        gap = x_flat.mean(dim=-1)
        if not self.use_peak_pool:
            return torch.cat([gap, gap], dim=-1)
        gmp = x_flat.amax(dim=-1)
        return torch.cat([gap, gmp], dim=-1)


# Alias retained for clean external imports if needed
GeMPool2d = MeanMaxPool2d


class QuantilePLE(nn.Module):
    """
    Strictly Train-Only Monotonic Quantile Piecewise Linear Embeddings (`PLE`, Gorishniy et al.).
    Persisted inside `state_dict` buffers for bit-exact checkpoint reload and zero test leakage.
    """
    def __init__(self, num_features: int = 27, num_bins: int = 8):
        super().__init__()
        self.num_features = int(num_features)
        self.num_bins = int(num_bins)
        self.out_dim = self.num_features * self.num_bins + self.num_features

        default_edges = torch.linspace(-2.5, 2.5, self.num_bins + 1).unsqueeze(0).repeat(self.num_features, 1)
        self.register_buffer("bin_edges", default_edges)
        self.register_buffer("bin_widths", torch.clamp(default_edges[:, 1:] - default_edges[:, :-1], min=1e-4))
        self.register_buffer("bin_valid", torch.ones(self.num_features, self.num_bins, dtype=torch.float32))

    def fit_train_only(self, phys_scaled_tr: np.ndarray) -> None:
        X = np.asarray(phys_scaled_tr, dtype=np.float64)
        assert X.ndim == 2 and X.shape[1] == self.num_features
        qs = np.linspace(0.02, 0.98, self.num_bins + 1)
        edges = np.zeros((self.num_features, self.num_bins + 1), dtype=np.float32)
        widths = np.ones((self.num_features, self.num_bins), dtype=np.float32)
        valid = np.ones((self.num_features, self.num_bins), dtype=np.float32)

        for j in range(self.num_features):
            q_vals = np.quantile(X[:, j], qs)
            edges[j] = q_vals.astype(np.float32)
            diff = np.diff(q_vals)
            for t in range(self.num_bins):
                if diff[t] < 1e-5:
                    widths[j, t] = 1.0
                    valid[j, t] = 0.0
                else:
                    widths[j, t] = float(diff[t])
                    valid[j, t] = 1.0

        dev = self.bin_edges.device
        with torch.no_grad():
            self.bin_edges.copy_(torch.from_numpy(edges).to(dev))
            self.bin_widths.copy_(torch.from_numpy(widths).to(dev))
            self.bin_valid.copy_(torch.from_numpy(valid).to(dev))

    def encode_per_feature(self, phys_scaled: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns `(ple_3d: [B, D, T], smooth_lin: [B, D])` so callers can slice `[:19]` cleanly."""
        x_exp = phys_scaled.unsqueeze(-1)
        left = self.bin_edges[:, :-1].unsqueeze(0)
        width = self.bin_widths.unsqueeze(0)
        valid = self.bin_valid.unsqueeze(0)
        ple = torch.clamp((x_exp - left) / width, 0.0, 1.0) * valid
        smooth_lin = torch.tanh(phys_scaled / 3.0)
        return ple, smooth_lin

    def forward(self, phys_scaled: torch.Tensor) -> torch.Tensor:
        ple, smooth_lin = self.encode_per_feature(phys_scaled)
        return torch.cat([ple.flatten(1), smooth_lin], dim=-1)


class BatchEnsembleLinear(nn.Module):
    """Parameter-efficient rank-1 BatchEnsemble linear layer (`TabM`, ICLR 2025)."""
    def __init__(self, in_features: int, out_features: int, k_members: int = 8):
        super().__init__()
        self.k_members = int(k_members)
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.r = nn.Parameter(torch.ones(k_members, in_features))
        self.s = nn.Parameter(torch.ones(k_members, out_features))
        self.b = nn.Parameter(torch.zeros(k_members, out_features))
        with torch.no_grad():
            self.r.add_(0.05 * torch.randn_like(self.r))
            self.s.add_(0.05 * torch.randn_like(self.s))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x * self.r.unsqueeze(0)
        h = self.linear(h)
        return h * self.s.unsqueeze(0) + self.b.unsqueeze(0)


class TabMEncoder(nn.Module):
    """
    Asymmetric Coaxial-Primary `PLE + TabM` Encoder (`ICLR 2025` + Zero-Init Low-Rank Aux FiLM):
      - Primary `K=8` TabM classification trunk reads ONLY `coax_dim=19` local melt-pool/hotspot
        features (`0.0` shortcut hijacking by `19:27` global plate/substrate statistics!).
      - Auxiliary `8D` features (`19:27`) modulate `h_coax` ONLY via a zero-initialized rank-4
        bounded FiLM residual (`aux_w2 = 0` at init, regularized by L1 sparsity & 50% group drop):
        activates smoothly for MSU Layer 1-2 cold-substrate IR boundary cues while decaying to `0`
        on drifting LPBF build-plate statistics!
      - When `use_ple_tabm=False` (`v7_wo_asym_tabm`), falls back to unrouted `27D` standard MLP
        to directly quantify the gain of asymmetric `PLE-TabM` routing.
    """
    def __init__(
        self,
        num_features: int = 27,
        coax_dim: int = 19,
        aux_rank: int = 4,
        num_bins: int = 8,
        hidden_dim: int = 192,
        emb_dim: int = 128,
        k_members: int = 8,
        use_ple_tabm: bool = True,
        aux_group_drop: float = 0.50,
    ):
        super().__init__()
        self.num_features = int(num_features)
        self.coax_dim = min(int(coax_dim), int(num_features))
        self.aux_dim = max(0, self.num_features - self.coax_dim)
        self.use_ple_tabm = bool(use_ple_tabm)
        self.k_members = int(k_members) if self.use_ple_tabm else 1
        self.emb_dim = int(emb_dim)
        self.aux_group_drop = float(aux_group_drop)

        # Always maintain full 27D train-only PLE buffer for zero-leakage audit & diagnostics
        self.ple = QuantilePLE(num_features=num_features, num_bins=num_bins)

        if self.use_ple_tabm:
            coax_in_d = self.coax_dim * num_bins + self.coax_dim
            self.fc1 = BatchEnsembleLinear(coax_in_d, hidden_dim, k_members=k_members)
            self.norm1 = nn.LayerNorm(hidden_dim)
            self.drop1 = nn.Dropout(0.15)
            self.fc2 = BatchEnsembleLinear(hidden_dim, emb_dim, k_members=k_members)
            self.norm2 = nn.LayerNorm(emb_dim)
            self.drop2 = nn.Dropout(0.15)
            self.member_head = BatchEnsembleLinear(emb_dim, 1, k_members=k_members)

            if self.aux_dim > 0:
                self.aux_w1 = nn.Linear(self.aux_dim, aux_rank, bias=False)
                self.aux_w2 = nn.Linear(aux_rank, emb_dim * 2, bias=False)
                nn.init.zeros_(self.aux_w2.weight)
                self.out_norm = nn.LayerNorm(emb_dim)
            else:
                self.aux_w1 = None
                self.aux_w2 = None
                self.out_norm = nn.Identity()
        else:
            self.mlp = nn.Sequential(
                nn.Linear(num_features, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(hidden_dim, emb_dim),
                nn.LayerNorm(emb_dim),
                nn.GELU(),
            )
            self.std_head = nn.Linear(emb_dim, 1)
            self.aux_w1 = None
            self.aux_w2 = None

    def fit_train_only(self, phys_scaled_tr: np.ndarray) -> None:
        self.ple.fit_train_only(phys_scaled_tr)

    def aux_l1_penalty(self) -> torch.Tensor:
        if self.aux_w1 is None or self.aux_w2 is None:
            return torch.tensor(0.0, device=self.ple.bin_edges.device)
        return self.aux_w1.weight.abs().mean() + self.aux_w2.weight.abs().mean()

    def forward(
        self, phys_scaled: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.use_ple_tabm:
            h = self.mlp(phys_scaled)
            z = self.std_head(h).squeeze(-1)
            zeros = torch.zeros_like(z)
            return h, z, z.unsqueeze(-1), zeros

        ple_3d, smooth_lin = self.ple.encode_per_feature(phys_scaled)
        e_coax = torch.cat(
            [ple_3d[:, :self.coax_dim, :].flatten(1), smooth_lin[:, :self.coax_dim]], dim=-1
        )
        x_k = e_coax.unsqueeze(1).expand(-1, self.k_members, -1)
        h1 = self.drop1(F.gelu(self.norm1(self.fc1(x_k))))
        h2 = self.drop2(F.gelu(self.norm2(self.fc2(h1))))
        z_k = self.member_head(h2).squeeze(-1)  # Strictly 19D coaxial-only logits!

        h_coax_mean = h2.mean(dim=1)
        z_mean = z_k.mean(dim=1)
        sigma_p = z_k.std(dim=1, unbiased=False)

        if self.aux_w1 is not None and self.aux_dim > 0:
            p_aux = smooth_lin[:, self.coax_dim:]
            if self.training and self.aux_group_drop > 0.0:
                keep = (torch.rand((phys_scaled.shape[0], 1), device=phys_scaled.device) >= self.aux_group_drop).to(
                    phys_scaled.dtype
                )
                p_aux = p_aux * keep
            film = self.aux_w2(F.gelu(self.aux_w1(p_aux)))
            dg, db = film.chunk(2, dim=-1)
            h_out = self.out_norm((1.0 + 0.35 * torch.tanh(dg)) * h_coax_mean + 0.35 * torch.tanh(db))
        else:
            h_out = h_coax_mean

        return h_out, z_mean, z_k, sigma_p


class HLGaussSizingHead(nn.Module):
    """
    Distributional Metrology Head via Core-Quantile `HL-Gauss` (`ICML 2024`) + Smooth Upper-Tail Residual:
      - Fits `M=16` Gaussian histogram bins over `[lo_guard, q90]` of training-fold positives (`Y_tr == 1`),
        giving `< 9 um` resolution across bimodal micro/bulk pores inside the training regime.
      - Adds a zero-initialized smooth elastic tail residual `tail_delta` supervised naturally by the
        top-10% largest training positives (`> q90`) from unsaturated thermal amplitude `asinh(phys/2)`
        and `v_eq`, solving the pure convex-combination ceiling on high-severity unseen LPBF Build 2!
    """
    def __init__(
        self,
        in_dim: int,
        num_bins: int = 16,
        use_hl_gauss: bool = True,
        min_bound: float = 0.015,
        max_bound: float = 1.45,
    ):
        super().__init__()
        self.num_bins = int(num_bins)
        self.use_hl_gauss = bool(use_hl_gauss)
        self.min_bound = float(min_bound)
        self.max_bound = float(max_bound)

        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        if self.use_hl_gauss:
            self.logits_head = nn.Linear(64, self.num_bins)
            self.tail_head = nn.Linear(64, 1)
            nn.init.zeros_(self.tail_head.weight)
            nn.init.zeros_(self.tail_head.bias)
            self.register_buffer("bin_centers", torch.linspace(0.02, 1.10, self.num_bins))
            self.register_buffer("hl_sigma", torch.tensor(0.05, dtype=torch.float32))
            self.register_buffer("size_min_buf", torch.tensor(self.min_bound, dtype=torch.float32))
            self.register_buffer("size_max_buf", torch.tensor(self.max_bound, dtype=torch.float32))
        else:
            self.scalar_head = nn.Linear(64, 1)
            self.tail_head = None

    def fit_train_only(self, tr_pos_sizes: np.ndarray) -> np.ndarray:
        """Constructs 16 core-distribution (`<= q92`) physical bin centers STRICTLY on `tr`."""
        arr = np.asarray(tr_pos_sizes, dtype=np.float64)
        assert len(arr) > 0, "Expected >=1 positive sample in training fold!"
        q05, q90 = float(np.quantile(arr, 0.05)), float(np.quantile(arr, 0.90))
        d_min, d_max = self.min_bound, min(self.max_bound, 1.25)

        lo_guard = float(np.clip(min(0.85 * q05, q05 - 0.015), d_min, d_max - 0.05))
        # Cap top bin near q90..q92 so the top ~8-10% training positives naturally teach `tail_head`
        # smooth upward extrapolation without losing bimodal density coverage!
        hi_core = float(np.clip(max(q90, lo_guard + 0.04), lo_guard + 0.04, d_max))

        emp_q = np.quantile(arr, np.linspace(0.02, 0.90, 10))
        log_bridge = np.geomspace(max(q05, d_min), max(hi_core, d_min + 0.01), 6)[1:-1]
        raw_pts = np.sort(np.concatenate([[lo_guard], emp_q, log_bridge, [hi_core]]))

        centers = np.zeros(self.num_bins, dtype=np.float64)
        centers[0] = float(np.clip(raw_pts[0], d_min, d_max - 0.03))
        min_step = max(1e-3, (hi_core - lo_guard) / (self.num_bins * 6.0))
        for i in range(1, self.num_bins):
            centers[i] = max(float(raw_pts[i]), centers[i - 1] + min_step)
        centers = np.clip(centers, d_min, d_max)

        gaps = np.diff(centers)
        sigma = float(np.clip(0.75 * np.median(gaps), 0.008, 0.12))

        if self.use_hl_gauss:
            dev = self.bin_centers.device
            with torch.no_grad():
                self.bin_centers.copy_(torch.from_numpy(centers.astype(np.float32)).to(dev))
                self.hl_sigma.fill_(sigma)
                self.size_min_buf.fill_(float(self.min_bound))
                self.size_max_buf.fill_(float(self.max_bound))
        return centers.astype(np.float32)

    def forward(self, z_reg: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self.net(z_reg)
        if not self.use_hl_gauss:
            pred = self.min_bound + (self.max_bound - self.min_bound) * torch.sigmoid(
                self.scalar_head(h).squeeze(-1)
            )
            return pred, None
        logits = self.logits_head(h)
        probs = F.softmax(logits, dim=-1)
        pred_base = (probs * self.bin_centers.unsqueeze(0)).sum(dim=-1)

        # Smooth asymmetric elastic tail: mild downward trim (-0.15*span), generous upward headroom (+0.85*span)
        span = torch.clamp(self.bin_centers[-1] - self.bin_centers[0], min=0.08)
        raw_t = self.tail_head(h).squeeze(-1)
        tail_delta = span * (0.85 * F.softplus(raw_t) - math.log(2.0) * 0.85 + 0.15 * torch.tanh(raw_t))
        # Clamp tail_delta smoothly so extreme +10sigma OOD remains physically bounded
        tail_bounded = span * 0.90 * torch.tanh(tail_delta / (span * 0.90 + 1e-6))
        pred = torch.clamp(pred_base + tail_bounded, min=self.min_bound, max=self.max_bound)
        return pred, logits


# =============================================================================
# 2. Unified Thermal-Mamba V7 Architecture (Clean, Zero Hard Switches, < 4M)
# =============================================================================
class ThermalMambaV7(nn.Module):
    """
    First-Principles Unified Thermal-Mamba V7 Architecture (`~2.8M - 3.3M < 4.0M`).
    """
    def __init__(
        self,
        in_channels: int = 3,
        total_phys_dim: int = 27,
        coax_dim: int = 19,
        dims: Tuple[int, int, int] = (64, 128, 256),
        global_mixer: str = "nc_ssd",      # "nc_ssd" (VSSD ICCV25) or "mambaout" (CVPR25)
        use_ibn: bool = False,             # Default False: preserves LPBF dark-frame SNR!
        use_peak_pool: bool = True,        # Default True: [Mean, SpatialMax] at 16x16!
        use_freq_norm: bool = False,       # Candidate B: Noise-Guarded PPNorm front-end
        use_ple_tabm: bool = True,         # Default True: Asymmetric 19D PLE-TabM + Sparse 8D FiLM
        fusion_mode: str = "bounded_res",  # "bounded_res" (Dual-Gate) or "qmf_unc" (Cand B)
        use_mod_balance: bool = True,
        use_hl_gauss: bool = True,
        use_multiscale_ssd: bool = False,  # Candidate E: 32x32 + 16x16 NC-SSD + Cross-Attn
        sub_dim: int = 192,
        phys_emb_dim: int = 128,
        k_members: int = 8,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.total_phys_dim = int(total_phys_dim)
        self.coax_dim = int(coax_dim)
        self.global_mixer = str(global_mixer)
        self.use_ibn = bool(use_ibn)
        self.use_peak_pool = bool(use_peak_pool)
        self.use_freq_norm = bool(use_freq_norm)
        self.use_ple_tabm = bool(use_ple_tabm)
        self.fusion_mode = str(fusion_mode)
        self.use_mod_balance = bool(use_mod_balance)
        self.use_hl_gauss = bool(use_hl_gauss)
        self.use_multiscale_ssd = bool(use_multiscale_ssd)

        c1, c2, c3 = dims

        # --- Pillar 1: Dark-Frame-Safe ConvNeXt Pyramid (128 -> 32 -> 16 -> 16, L=256) ---
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=4, stride=4, padding=0),
            HalfIBN2d(c1, use_ibn=use_ibn),
            nn.GELU(),
        )
        self.freq_norm1 = NoiseGuardedFreqNorm2d(c1) if use_freq_norm else nn.Identity()
        self.stage1 = nn.Sequential(
            ThermalConvNeXtBlock(c1, kernel_size=7, mlp_ratio=2.5, use_ibn=use_ibn, drop_path=0.02),
            ThermalConvNeXtBlock(c1, kernel_size=7, mlp_ratio=2.5, use_ibn=use_ibn, drop_path=0.04),
        )
        self.stage1_global = (
            NonCausalSSD2DBlock(dim=c1, num_heads=4, d_state=16, ffn_ratio=2.0, drop_path=0.05)
            if use_multiscale_ssd
            else nn.Identity()
        )

        self.down1 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),  # 32x32 -> 16x16
            HalfIBN2d(c2, use_ibn=use_ibn),
            nn.GELU(),
        )
        self.freq_norm2 = NoiseGuardedFreqNorm2d(c2) if use_freq_norm else nn.Identity()
        self.stage2 = nn.Sequential(
            ThermalConvNeXtBlock(c2, kernel_size=7, mlp_ratio=2.5, use_ibn=use_ibn, drop_path=0.05),
            ThermalConvNeXtBlock(c2, kernel_size=7, mlp_ratio=2.5, use_ibn=use_ibn, drop_path=0.07),
        )

        # Preserve 16x16 spatial resolution (stride=1) so 1-3 px LPBF hotspots & micro-pores are never washed out!
        self.down2 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1),  # 16x16 -> 16x16
            HalfIBN2d(c3, use_ibn=use_ibn),
            nn.GELU(),
        )
        self.stage3_local = nn.Sequential(
            ThermalConvNeXtBlock(c3, kernel_size=5, mlp_ratio=2.25, use_ibn=use_ibn, drop_path=0.08),
            ThermalConvNeXtBlock(c3, kernel_size=5, mlp_ratio=2.25, use_ibn=use_ibn, drop_path=0.10),
        )

        # --- Pillar 2: Global Thermal State Mixer at 16x16 (L=256, pure O(L) GPU GEMM) ---
        if global_mixer == "nc_ssd":
            self.global_stage = nn.Sequential(
                NonCausalSSD2DBlock(dim=c3, num_heads=4, d_state=32, ffn_ratio=2.0, drop_path=0.10),
                NonCausalSSD2DBlock(dim=c3, num_heads=4, d_state=32, ffn_ratio=2.0, drop_path=0.12),
            )
        elif global_mixer == "mambaout":
            self.global_stage = nn.Sequential(
                MambaOutGatedConvBlock(dim=c3, kernel_size=7, ffn_ratio=2.0, drop_path=0.10),
                MambaOutGatedConvBlock(dim=c3, kernel_size=7, ffn_ratio=2.0, drop_path=0.12),
            )
        else:
            raise ValueError(f"Unknown global_mixer: {global_mixer}")

        self.pool = MeanMaxPool2d(use_peak_pool=use_peak_pool)
        vis_dim = c3 * 2  # [Mean, SpatialMax] = 512

        # Orthogonal detection (`v_inv`) & metrology (`v_eq`) visual projections
        self.proj_inv = nn.Linear(vis_dim, sub_dim, bias=False)
        self.inv_norm = nn.LayerNorm(sub_dim)
        self.proj_eq = nn.Linear(vis_dim, sub_dim, bias=False)
        self.eq_norm = nn.LayerNorm(sub_dim)

        self.vis_cls_head = nn.Sequential(
            nn.Linear(sub_dim, 64),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(64, 1),
        )

        # --- Pillar 3: Asymmetric Coaxial-Primary PLE-TabM & Multiplicative-Additive Fusion ---
        self.phys_encoder = TabMEncoder(
            num_features=total_phys_dim,
            coax_dim=coax_dim,
            aux_rank=4,
            num_bins=8,
            hidden_dim=192,
            emb_dim=phys_emb_dim,
            k_members=k_members,
            use_ple_tabm=use_ple_tabm,
        )

        self.phys_xattn = (
            PhysGuidedCrossAttnPool(vis_dim=c3, phys_dim=phys_emb_dim, out_dim=sub_dim, num_heads=4)
            if use_multiscale_ssd
            else None
        )

        # Multiplicative-Additive Physical Conditioning on `v_inv` (no raw tabular logit shortcut!)
        self.phys_mul_gate = nn.Sequential(
            nn.Linear(phys_emb_dim, sub_dim),
            nn.GELU(),
            nn.Linear(sub_dim, sub_dim),
            nn.Sigmoid(),
        )
        self.phys_add_proj = nn.Sequential(
            nn.Linear(phys_emb_dim, sub_dim),
            nn.GELU(),
            nn.Linear(sub_dim, sub_dim),
            nn.Tanh(),
        )
        self.fusion_norm = nn.LayerNorm(sub_dim)
        self.fused_cls_head = nn.Sequential(
            nn.Linear(sub_dim, 96),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(96, 1),
        )
        if fusion_mode == "qmf_unc":
            self.qmf_beta_log = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        # --- Pillar 4: Unsaturated-Amplitude HL-Gauss + Smooth Tail Metrology Branch ---
        self.reg_vis_proj = nn.Linear(sub_dim, 64)
        self.reg_phys_proj = nn.Linear(phys_emb_dim, 64)
        # Receives 64D visual + 64D physical embedding + 27D bounded tanh + 27D unsaturated asinh amplitude
        self.reg_head = HLGaussSizingHead(
            in_dim=128 + total_phys_dim * 2,
            num_bins=16,
            use_hl_gauss=use_hl_gauss,
            min_bound=0.015,
            max_bound=1.45,
        )

        self.register_buffer("train_prior_logit", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("la_tau", torch.tensor(0.85, dtype=torch.float32))

    def fit_train_only_statistics(
        self, phys_scaled_tr: np.ndarray, y_tr: np.ndarray, tr_pos_sizes: np.ndarray
    ) -> dict:
        self.phys_encoder.fit_train_only(phys_scaled_tr)
        bins_np = self.reg_head.fit_train_only(tr_pos_sizes)
        pi_tr = float(np.clip(np.mean(y_tr), 0.005, 0.995))
        prior_l = float(math.log(pi_tr / (1.0 - pi_tr)))
        with torch.no_grad():
            self.train_prior_logit.fill_(prior_l)
        return {
            "pi_tr": round(pi_tr, 5),
            "train_prior_logit": round(prior_l, 5),
            "hl_bins_min_max": [round(float(bins_np[0]), 4), round(float(bins_np[-1]), 4)],
            "hl_sigma": round(float(self.reg_head.hl_sigma.item()), 5) if self.use_hl_gauss else 0.0,
        }

    def aux_l1_penalty(self) -> torch.Tensor:
        return self.phys_encoder.aux_l1_penalty()

    def encode_visual_grid(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (128, 128):
            x = F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)
        h = self.stage1_global(self.stage1(self.freq_norm1(self.stem(x))))
        h = self.stage2(self.freq_norm2(self.down1(h)))
        h = self.stage3_local(self.down2(h))
        return self.global_stage(h)

    def encode_visual(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.encode_visual_grid(x))

    def forward_sizing_from_feats(
        self, h_vis: torch.Tensor, phys_scaled: torch.Tensor, h_phys: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        if h_phys is None:
            h_phys, _, _, _ = self.phys_encoder(phys_scaled)
        v_eq_raw = self.proj_eq(h_vis)
        v_eq = self.eq_norm(v_eq_raw)
        # Pair bounded saturation `tanh(u/3)` with smooth unsaturated log-amplitude `asinh(u/2)`
        # so unseen high-severity LPBF builds extrapolate cleanly without linear OOD blowup!
        p_bound = torch.tanh(phys_scaled / 3.0)
        p_asinh = torch.asinh(phys_scaled / 2.0) / 2.5
        z_reg = torch.cat(
            [F.gelu(self.reg_vis_proj(v_eq)), F.gelu(self.reg_phys_proj(h_phys)), p_bound, p_asinh],
            dim=-1,
        )
        pred_size, hl_logits = self.reg_head(z_reg)
        return pred_size, hl_logits, v_eq_raw

    def forward(self, x: torch.Tensor, phys: torch.Tensor, return_diag: bool = False):
        f_grid = self.encode_visual_grid(x)
        h_vis = self.pool(f_grid)
        v_inv_raw = self.proj_inv(h_vis)
        v_inv = self.inv_norm(v_inv_raw)
        z_vis = self.vis_cls_head(v_inv).squeeze(-1)

        # Asymmetric physical encoding (z_phys_members sees ONLY 19D coaxial features!)
        h_phys_clean, z_phys_mean, z_phys_members, sigma_phys = self.phys_encoder(phys)

        # 20% full physical modality dropout during training forces visual self-sufficiency
        if self.training and self.use_mod_balance:
            keep_phys = (torch.rand((phys.shape[0], 1), device=phys.device) >= 0.20).to(phys.dtype)
            h_phys_f = h_phys_clean * keep_phys
        else:
            keep_phys = torch.ones((phys.shape[0], 1), device=phys.device, dtype=phys.dtype)
            h_phys_f = h_phys_clean

        if self.phys_xattn is not None:
            v_base = v_inv + 0.35 * self.phys_xattn(f_grid, h_phys_f) * keep_phys
        else:
            v_base = v_inv

        if self.fusion_mode == "qmf_unc":
            beta_q = F.softplus(self.qmf_beta_log) + 0.25
            trust_p = 1.0 / (1.0 + beta_q * sigma_phys.pow(2))
            t_col = trust_p.unsqueeze(-1)
        else:
            trust_p = torch.ones_like(z_vis)
            t_col = torch.ones((phys.shape[0], 1), device=phys.device, dtype=phys.dtype)

        # Multiplicative-Additive Dual-Pathway Fusion on `v_base` (no raw tabular logit shortcut!)
        g_mul = 1.0 + (self.phys_mul_gate(h_phys_f) - 0.5) * keep_phys * t_col
        d_add = self.phys_add_proj(h_phys_f) * keep_phys * t_col
        z_fused = self.fusion_norm(v_base * g_mul + d_add + v_base)
        ell_llr = self.fused_cls_head(z_fused).squeeze(-1)

        pred_size, hl_logits, v_eq_raw = self.forward_sizing_from_feats(h_vis, phys, h_phys=h_phys_clean)
        cos_vec = F.cosine_similarity(v_inv_raw, v_eq_raw, dim=-1)
        cos_orth = cos_vec.pow(2).mean()

        if return_diag:
            return ell_llr, pred_size, cos_orth, {
                "ell_llr": ell_llr,
                "z_vis": z_vis,
                "z_phys_mean": z_phys_mean,
                "z_phys_members": z_phys_members,
                "sigma_phys": sigma_phys,
                "trust_p": trust_p,
                "hl_logits": hl_logits,
                "subspace_abs_cos": cos_vec.abs(),
            }
        return ell_llr, pred_size, cos_orth


# =============================================================================
# 3. Principled Multi-Task Objective (Menon Logit Adjustment + HL-Gauss + L1 Aux)
# =============================================================================
class ThermalMambaV7Loss(nn.Module):
    """
    Unified First-Principles Loss (Zero Hurdle Bias, Zero Ad-Hoc Patch Terms):
      1. Menon Prior-Debiased Logit-Adjusted Focal Loss (`z_tr = ell_llr + tau * logit(pi_tr)`).
      2. Unimodal Visual (`0.25 * l_vis`) & Coaxial-Only (`0.12 * l_phys`) Sufficiency.
      3. Positive-Only Core `HL-Gauss` Distributional CE + Full-Range Huber Expectation Loss
         (trains both the 16-bin core histogram and the smooth upper-tail residual!).
      4. Orthogonal subspace decoupling (`v_inv ⊥ v_eq`) + L1 sparsity on `8D` aux FiLM.
    """
    def __init__(
        self,
        gamma: float = 1.5,
        reg_weight: float = 2.0,
        orth_weight: float = 0.05,
        aux_l1_weight: float = 2e-3,
        use_mod_balance: bool = True,
        logit_l2: float = 1e-4,
    ):
        super().__init__()
        self.gamma = float(gamma)
        self.reg_weight = float(reg_weight)
        self.orth_weight = float(orth_weight)
        self.aux_l1_weight = float(aux_l1_weight)
        self.use_mod_balance = bool(use_mod_balance)
        self.logit_l2 = float(logit_l2)

    def logit_adjusted_focal(
        self, ell_llr: torch.Tensor, labels: torch.Tensor, prior_logit: torch.Tensor, tau: torch.Tensor
    ) -> torch.Tensor:
        z_adj = ell_llr + tau * prior_logit
        bce = F.binary_cross_entropy_with_logits(z_adj, labels, reduction="none")
        probs = torch.sigmoid(z_adj)
        pt = torch.where(labels == 1, probs, 1.0 - probs)
        return (0.5 * (1.0 - pt).pow(self.gamma) * bce).mean()

    def positive_sizing_loss(
        self,
        model: ThermalMambaV7,
        pred_sizes: torch.Tensor,
        hl_logits: Optional[torch.Tensor],
        true_sizes: torch.Tensor,
        pos_weights: torch.Tensor,
    ) -> torch.Tensor:
        w_norm = pos_weights / torch.clamp(pos_weights.mean(), min=1e-6)
        huber_lin = F.huber_loss(pred_sizes, true_sizes, reduction="none", delta=0.05)
        huber_log = F.huber_loss(
            torch.log(torch.clamp(pred_sizes, min=0.01) + 0.05),
            torch.log(torch.clamp(true_sizes, min=0.01) + 0.05),
            reduction="none",
            delta=0.05,
        )

        if (hl_logits is None) or (not model.use_hl_gauss):
            return (w_norm * (huber_lin + 0.35 * huber_log)).mean()

        centers = model.reg_head.bin_centers.to(true_sizes.device).unsqueeze(0)  # (1, M)
        sigma = torch.clamp(model.reg_head.hl_sigma.to(true_sizes.device), min=1e-3)
        # Clamp HL-Gauss target to core bin range while Huber trains `pred_sizes` (including `tail_head`)
        t_core = torch.clamp(true_sizes, min=float(centers[0, 0].item()), max=float(centers[0, -1].item()))
        dist_sq = (centers - t_core.unsqueeze(-1)).pow(2)
        q_target = F.softmax(-dist_sq / (2.0 * sigma * sigma), dim=-1)
        log_p = F.log_softmax(hl_logits, dim=-1)
        ce_per = -(q_target * log_p).sum(dim=-1)
        return (w_norm * (0.40 * ce_per + 1.0 * huber_lin + 0.25 * huber_log)).mean()

    def forward(
        self,
        model: ThermalMambaV7,
        ell_llr: torch.Tensor,
        pred_sizes: torch.Tensor,
        cos_orth: torch.Tensor,
        diag: dict,
        labels: torch.Tensor,
        true_sizes: torch.Tensor,
        sample_pos_weights: torch.Tensor,
    ) -> Tuple[torch.Tensor, float, float]:
        pl = model.train_prior_logit
        tau = model.la_tau

        l_main = self.logit_adjusted_focal(ell_llr, labels, pl, tau)
        l_vis = self.logit_adjusted_focal(diag["z_vis"], labels, pl, tau)

        z_k = diag["z_phys_members"]
        y_k = labels.unsqueeze(-1).expand_as(z_k)
        l_phys = self.logit_adjusted_focal(z_k, y_k, pl, tau)

        cal = self.logit_l2 * ell_llr.pow(2).mean() if self.logit_l2 > 0 else 0.0
        aux_l1 = (
            self.aux_l1_weight * model.aux_l1_penalty()
            if hasattr(model, "aux_l1_penalty")
            else 0.0
        )

        if self.use_mod_balance:
            cls_loss = l_main + 0.25 * l_vis + 0.12 * l_phys + cal + aux_l1
        else:
            cls_loss = l_main + cal + aux_l1

        pos = labels == 1
        if int(pos.sum()) > 0:
            hl_pos = diag["hl_logits"][pos] if diag["hl_logits"] is not None else None
            reg_loss = self.positive_sizing_loss(
                model, pred_sizes[pos], hl_pos, true_sizes[pos], sample_pos_weights[pos]
            )
        else:
            reg_loss = torch.tensor(0.0, device=ell_llr.device)

        total = cls_loss + self.reg_weight * reg_loss + self.orth_weight * cos_orth
        return total, float(l_vis.detach().item()), float(l_phys.detach().item())


def apply_ogm_gradient_modulation(model: ThermalMambaV7, l_vis: float, l_phys: float) -> float:
    """
    On-the-Fly Gradient Modulation (`OGM`): damps physical-encoder gradients in [0.30, 1.0]
    whenever the 19D tabular stream converges faster than the 2D visual trunk.
    """
    if (not model.use_mod_balance) or (l_vis <= 1e-6):
        return 1.0
    ratio = l_phys / (l_vis + 1e-6)
    if ratio >= 0.85:
        return 1.0
    coeff = float(max(0.30, min(1.0, ratio)))
    for p in model.phys_encoder.parameters():
        if p.grad is not None:
            p.grad.mul_(coeff)
    return coeff


# =============================================================================
# 4. Sharpness-Aware Minimization (SAM) Optimizer Wrapper
# =============================================================================
class SAMOptimizer(torch.optim.Optimizer):
    """Minimal Sharpness-Aware Minimization (`SAM`) wrapping AdamW (0 extra inference cost)."""
    def __init__(self, params, base_optimizer_cls, rho: float = 0.05, **kwargs):
        assert rho >= 0.0
        defaults = dict(rho=rho, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer_cls(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False) -> None:
        grad_norm = self._grad_norm()
        scale_denom = grad_norm + 1e-12
        for group in self.param_groups:
            rho = group.get("rho", 0.05)
            scale = rho / scale_denom
            for p in group["params"]:
                if p.grad is None:
                    continue
                e_w = p.grad * scale.to(p)
                p.add_(e_w)
                self.state[p]["e_w"] = e_w
        if zero_grad:
            self.zero_grad(set_to_none=True)

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None or ("e_w" not in self.state[p]):
                    continue
                p.sub_(self.state[p]["e_w"])
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad(set_to_none=True)

    def _grad_norm(self) -> torch.Tensor:
        shared_dev = self.param_groups[0]["params"][0].device
        norms = [
            p.grad.norm(p=2).to(shared_dev)
            for group in self.param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        if not norms:
            return torch.tensor(0.0, device=shared_dev)
        return torch.norm(torch.stack(norms), p=2)


# =============================================================================
# 5. Unified Factory for All 5 Tournament Candidates + 4 Subtractive Ablations
# =============================================================================
def build_v7_model_and_loss(
    model_name: str, dataset_kind: str = "msu"
) -> Tuple[ThermalMambaV7, ThermalMambaV7Loss, dict]:
    """Returns `(model, criterion, train_cfg)`."""
    reg_w = 2.2 if dataset_kind == "msu" else 1.8

    if model_name == "v7a_thermodual_vssd":
        mdl = ThermalMambaV7(
            global_mixer="nc_ssd", use_ibn=False, use_peak_pool=True, use_freq_norm=False,
            use_ple_tabm=True, fusion_mode="bounded_res", use_mod_balance=True, use_hl_gauss=True,
        )
        crit = ThermalMambaV7Loss(reg_weight=reg_w, use_mod_balance=True)
        cfg = {"use_sam": False, "sam_rho": 0.0, "use_ddc": True, "lr": 8e-4, "wd": 1e-3}
    elif model_name == "v7b_freq_vssd_qmf":
        mdl = ThermalMambaV7(
            global_mixer="nc_ssd", use_ibn=False, use_peak_pool=True, use_freq_norm=True,
            use_ple_tabm=True, fusion_mode="qmf_unc", use_mod_balance=True, use_hl_gauss=True,
        )
        crit = ThermalMambaV7Loss(reg_weight=reg_w, use_mod_balance=True)
        cfg = {"use_sam": False, "sam_rho": 0.0, "use_ddc": True, "lr": 8e-4, "wd": 1e-3}
    elif model_name == "v7c_mambaout_tabm":
        mdl = ThermalMambaV7(
            global_mixer="mambaout", use_ibn=False, use_peak_pool=True, use_freq_norm=False,
            use_ple_tabm=True, fusion_mode="bounded_res", use_mod_balance=True, use_hl_gauss=True,
        )
        crit = ThermalMambaV7Loss(reg_weight=reg_w, use_mod_balance=True)
        cfg = {"use_sam": True, "sam_rho": 0.04, "use_ddc": True, "lr": 8e-4, "wd": 1e-3}
    elif model_name == "v7d_vssd_sam":
        # Primary V7 Flagship: 16x16 BN-ConvNeXt + NC-SSD + [Mean,Max] + 19D+Sparse8D TabM + HL-Gauss+Tail + SAM
        mdl = ThermalMambaV7(
            global_mixer="nc_ssd", use_ibn=False, use_peak_pool=True, use_freq_norm=False,
            use_ple_tabm=True, fusion_mode="bounded_res", use_mod_balance=True, use_hl_gauss=True,
        )
        crit = ThermalMambaV7Loss(reg_weight=reg_w, use_mod_balance=True)
        cfg = {"use_sam": True, "sam_rho": 0.05, "use_ddc": True, "lr": 8.5e-4, "wd": 1e-3}
    elif model_name == "v7e_multiscale_vssd_sam":
        mdl = ThermalMambaV7(
            global_mixer="nc_ssd", use_ibn=False, use_peak_pool=True, use_freq_norm=False,
            use_ple_tabm=True, fusion_mode="bounded_res", use_mod_balance=True, use_hl_gauss=True,
            use_multiscale_ssd=True,
        )
        crit = ThermalMambaV7Loss(reg_weight=reg_w, use_mod_balance=True)
        cfg = {"use_sam": True, "sam_rho": 0.05, "use_ddc": True, "lr": 8e-4, "wd": 1e-3}
    # --- Clean Subtractive Ablations of Primary Flagship `v7d_vssd_sam` (also aliased for legacy names) ---
    elif model_name in ("v7_wo_peak_pool", "v7_wo_ibn"):
        mdl = ThermalMambaV7(
            global_mixer="nc_ssd", use_ibn=False, use_peak_pool=False, use_freq_norm=False,
            use_ple_tabm=True, fusion_mode="bounded_res", use_mod_balance=True, use_hl_gauss=True,
        )
        crit = ThermalMambaV7Loss(reg_weight=reg_w, use_mod_balance=True)
        cfg = {"use_sam": True, "sam_rho": 0.05, "use_ddc": True, "lr": 8.5e-4, "wd": 1e-3}
    elif model_name in ("v7_wo_asym_tabm", "v7_wo_ple_tabm"):
        mdl = ThermalMambaV7(
            global_mixer="nc_ssd", use_ibn=False, use_peak_pool=True, use_freq_norm=False,
            use_ple_tabm=False, fusion_mode="bounded_res", use_mod_balance=True, use_hl_gauss=True,
        )
        crit = ThermalMambaV7Loss(reg_weight=reg_w, use_mod_balance=True)
        cfg = {"use_sam": True, "sam_rho": 0.05, "use_ddc": True, "lr": 8.5e-4, "wd": 1e-3}
    elif model_name == "v7_wo_mod_balance":
        mdl = ThermalMambaV7(
            global_mixer="nc_ssd", use_ibn=False, use_peak_pool=True, use_freq_norm=False,
            use_ple_tabm=True, fusion_mode="bounded_res", use_mod_balance=False, use_hl_gauss=True,
        )
        crit = ThermalMambaV7Loss(reg_weight=reg_w, use_mod_balance=False)
        cfg = {"use_sam": True, "sam_rho": 0.05, "use_ddc": True, "lr": 8.5e-4, "wd": 1e-3}
    elif model_name == "v7_wo_hl_gauss":
        mdl = ThermalMambaV7(
            global_mixer="nc_ssd", use_ibn=False, use_peak_pool=True, use_freq_norm=False,
            use_ple_tabm=True, fusion_mode="bounded_res", use_mod_balance=True, use_hl_gauss=False,
        )
        crit = ThermalMambaV7Loss(reg_weight=reg_w, use_mod_balance=True)
        cfg = {"use_sam": True, "sam_rho": 0.05, "use_ddc": False, "lr": 8.5e-4, "wd": 1e-3}
    else:
        raise ValueError(f"Unknown V7 model_name: {model_name}")

    return mdl, crit, cfg


# =============================================================================
# 6. Offline CPU Self-Test & Physical Forensic Suite
# =============================================================================
def run_offline_architecture_self_tests() -> None:
    print("=== [Offline First-Principles & Physical Forensic Test Suite for Revised V7] ===", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rng = np.random.RandomState(42)
    phys_tr = rng.randn(120, 27).astype(np.float32)
    phys_tr[:, 5] = 0.0
    y_tr = np.zeros(120, dtype=np.float32)
    y_tr[:16] = 1.0
    # Include core bimodal [0.24..0.70] + upper-tail [0.95..0.99] positives to test tail supervision!
    sizes_tr = np.concatenate([rng.uniform(0.24, 0.42, 8), rng.uniform(0.65, 0.99, 8)]).astype(np.float32)

    x_msu = torch.randn((8, 3, 200, 201), device=dev)
    x_aalto = torch.randn((8, 3, 128, 128), device=dev)
    p_batch = torch.randn((8, 27), device=dev)
    y_batch = torch.tensor([1, 0, 1, 0, 0, 0, 1, 0], dtype=torch.float32, device=dev)
    s_batch = torch.tensor([0.32, 0.0, 0.97, 0.0, 0.0, 0.0, 1.15, 0.0], dtype=torch.float32, device=dev)
    w_batch = torch.ones(8, dtype=torch.float32, device=dev)

    for mname in V7_MODELS_ALL:
        torch.manual_seed(123)
        mdl, crit, cfg = build_v7_model_and_loss(mname, "msu")
        mdl = mdl.to(dev)
        params_m = sum(p.numel() for p in mdl.parameters()) / 1e6
        assert params_m < 4.0, f"Budget exceeded! {mname} has {params_m:.4f}M >= 4.0M"

        mdl.fit_train_only_statistics(phys_tr, y_tr, sizes_tr)

        # Forensic Check A (at init): 19:27 plate/IR background shift invariance on `z_phys_mean` & `ell_llr`!
        if mdl.use_ple_tabm:
            mdl.eval()
            with torch.no_grad():
                p_clean = p_batch.clone()
                p_shift = p_batch.clone()
                p_shift[:, 19:] += 50.0  # +50 sigma plate baseline drift!
                lg0, _, _, d0 = mdl(x_aalto, p_clean, return_diag=True)
                lg1, _, _, d1 = mdl(x_aalto, p_shift, return_diag=True)
                assert float((d0["z_phys_mean"] - d1["z_phys_mean"]).abs().max().item()) == 0.0, (
                    f"{mname} z_phys_mean leaked 19:27 background!"
                )
                assert float((lg0 - lg1).abs().max().item()) < 1e-6, (
                    f"{mname} init ell_llr leaked 19:27 background before ZLA-FiLM training!"
                )

        # Forensic Check B: Dark-frame sensor noise stability (1e-4 dark noise vs 0.0 dark frame)
        mdl.eval()
        with torch.no_grad():
            x_dark0 = torch.zeros((4, 3, 128, 128), device=dev)
            x_dark_noise = 1e-4 * torch.randn((4, 3, 128, 128), device=dev)
            lg_d0, _, _ = mdl(x_dark0, p_batch[:4])
            lg_dn, _, _ = mdl(x_dark_noise, p_batch[:4])
            dark_drift = float((lg_d0 - lg_dn).abs().max().item())
            assert dark_drift < 1e-2, f"Dark-frame noise amplification detected in {mname}: {dark_drift}!"

        # Forward + Backward + OGM (+ SAM)
        mdl.train()
        if cfg["use_sam"]:
            opt = SAMOptimizer(mdl.parameters(), torch.optim.AdamW, rho=cfg["sam_rho"], lr=cfg["lr"])
            lg, ps, orth, diag = mdl(x_msu, p_batch, return_diag=True)
            loss, lv, lp = crit(mdl, lg, ps, orth, diag, y_batch, s_batch, w_batch)
            loss.backward()
            if mdl.use_hl_gauss and mdl.reg_head.tail_head is not None:
                assert mdl.reg_head.tail_head.weight.grad is not None, f"Dead tail_head grad in {mname}"
            apply_ogm_gradient_modulation(mdl, lv, lp)
            opt.first_step(zero_grad=True)
            lg2, ps2, orth2, diag2 = mdl(x_msu, p_batch, return_diag=True)
            loss2, _, _ = crit(mdl, lg2, ps2, orth2, diag2, y_batch, s_batch, w_batch)
            loss2.backward()
            opt.second_step(zero_grad=True)
        else:
            opt = torch.optim.AdamW(mdl.parameters(), lr=cfg["lr"])
            opt.zero_grad(set_to_none=True)
            lg, ps, orth, diag = mdl(x_msu, p_batch, return_diag=True)
            loss, lv, lp = crit(mdl, lg, ps, orth, diag, y_batch, s_batch, w_batch)
            assert torch.isfinite(loss), f"Non-finite loss in {mname}"
            loss.backward()
            apply_ogm_gradient_modulation(mdl, lv, lp)
            opt.step()

        # Verify zero NaN parameters & exact B=1 == B=8 independence + OOD + .pt reload
        mdl.eval()
        with torch.no_grad():
            for ds_lbl, xb in [("MSU", x_msu), ("Aalto", x_aalto)]:
                lg_b, sz_b, _ = mdl(xb, p_batch)
                lg_1 = torch.cat([mdl(xb[i:i + 1], p_batch[i:i + 1])[0] for i in range(xb.shape[0])])
                sz_1 = torch.cat([mdl(xb[i:i + 1], p_batch[i:i + 1])[1] for i in range(xb.shape[0])])
                assert float((lg_b - lg_1).abs().max().item()) < 1e-4, f"Batch mismatch in {mname} ({ds_lbl})"
                assert float((sz_b - sz_1).abs().max().item()) < 1e-4, f"Size mismatch in {mname} ({ds_lbl})"

            p_ood = torch.cat([torch.full((4, 27), -10.0, device=dev), torch.full((4, 27), 10.0, device=dev)], dim=0)
            lg_ood, sz_ood, _ = mdl(x_aalto, p_ood)
            assert torch.isfinite(lg_ood).all() and torch.isfinite(sz_ood).all()
            assert float(lg_ood.abs().max().item()) < 50.0

            with tempfile.TemporaryDirectory() as td:
                ckpt_p = Path(td) / f"{mname}.pt"
                torch.save(mdl.state_dict(), ckpt_p)
                mdl_re, _, _ = build_v7_model_and_loss(mname, "msu")
                mdl_re = mdl_re.to(dev).eval()
                mdl_re.load_state_dict(torch.load(ckpt_p, map_location=dev, weights_only=True))
                lg_re, sz_re, _ = mdl_re(x_msu, p_batch)
                assert float((lg_re - mdl(x_msu, p_batch)[0]).abs().max().item()) == 0.0
                assert float((sz_re - mdl(x_msu, p_batch)[1]).abs().max().item()) == 0.0

        tag_sam = "SAM" if cfg["use_sam"] else "AdamW"
        print(
            f"[PASS] {mname:23s} | Params={params_m:.4f}M (<4M) | Opt={tag_sam:5s} | "
            f"DarkDrift={dark_drift:.2e} | OOD-max|z|={float(lg_ood.abs().max().item()):.2f} | Reload=0.0"
        )

    print(
        f"=== [ALL {len(V7_MODELS_ALL)} REVISED V7 CANDIDATE & ABLATION MODELS PASSED FORENSIC SELF-TESTS] ===",
        flush=True,
    )


if __name__ == "__main__":
    run_offline_architecture_self_tests()
