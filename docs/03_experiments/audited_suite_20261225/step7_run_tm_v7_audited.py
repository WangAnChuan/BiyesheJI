#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 7 of Audited Experiment Suite (2026-12-29):
Thermal-Mamba V7 Candidate Tournament, Subtractive Ablation, Hardware Profiler,
Lossless Float64 Verification & Paired Nonparametric Statistical Testing.

Supports Two Clean Execution Modes on GPU Server (`/root/autodl-tmp/audited_suite_20261225/`):
  1. `--mode tournament` (Fast ~15-25 min Seed-0 shoot-out across all 7 candidates:
     `v7a_thermodual_vssd`, `v7b_freq_vssd_qmf`, `v7c_mambaout_tabm`, `v7d_vssd_sam`,
     `v7e_multiscale_vssd_sam`, `v7p_proposal_bissd`, `v7p_proposal_bimamba`).
  2. `--mode full` (3-seed `0, 1000, 2000` full matrix for the selected winner + 4 clean
     subtractive ablations `v7_wo_peak_pool`, `v7_wo_asym_tabm`, `v7_wo_mod_balance`, `v7_wo_hl_gauss`
     or the 4 Proposal Page-5 ablations `v7p_wo_phase_ch`, `v7p_wo_bimamba`, `v7p_wo_dual_gate`, `v7p_wo_bounded_head`).

Zero-Leakage Guarantee (100% Identical Protocol to V3/V4/V5/V6 & Baselines):
  - Frozen caches & audited splits (`splits_msu_audited.npz`, `splits_aalto_audited.npz`)
  - Strictly train-only standardization, QuantilePLE bin edges, HL-Gauss centers & prior logit
  - Strictly validation-only model selection & unified threshold selection (`select_val_thresholds_unified`)
  - NO post-hoc threshold hacks (`eb_weight` / `temp_cal` removed completely!)
  - Full-precision float64 CSV artifacts + `0.0` recompute drift verification.
"""

from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "42")
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import argparse
import contextlib
import copy
import json
import sys
import tempfile
import time
import traceback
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
from sklearn.metrics import average_precision_score, mean_absolute_error

from tm_v7_models import (
    SAMOptimizer,
    ThermalMambaV7,
    ThermalMambaV7Loss,
    V7_ABLATION_VARIANTS,
    V7_MODELS_ALL,
    V7_TOURNAMENT_CANDIDATES,
    apply_ogm_gradient_modulation,
    build_v7_model_and_loss as _build_v7_core_model_and_loss,
)
from tm_v7_proposal_models import (
    V7P_MODELS_ALL,
    V7P_PROPOSAL_ABLATIONS,
    V7P_PROPOSAL_CANDIDATES,
    build_v7_proposal_model_and_loss,
)


def build_v7_model_and_loss(model_name: str, dataset_kind: str = "msu"):
    if model_name in V7P_MODELS_ALL:
        return build_v7_proposal_model_and_loss(model_name, dataset_kind)
    return _build_v7_core_model_and_loss(model_name, dataset_kind)


ALL_TOURNAMENT_MODELS = V7_TOURNAMENT_CANDIDATES + V7P_PROPOSAL_CANDIDATES

# Delayed imports from suite steps (all live in the same audited_suite_20261225 directory)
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
    apply_scaler_params,
    build_model_and_loss as build_step3_model_and_loss,
    fetch_img_batch,
    fit_scaler_params,
    set_all_seeds,
)
from step4_verify_and_summarize import verify_predictions_dir
from step5_run_tm_v5_audited import (
    block_bootstrap_ci,
    build_v5_model_and_loss,
    exact_sign_flip_p,
    load_tabular_fold_df,
    summarize_v5_suite,
    wilcoxon_exact_or_safe,
)
from step6_run_tm_v6_audited import build_v6_model_and_loss

warnings.filterwarnings("ignore", category=UserWarning)
torch.set_num_threads(2)


# =============================================================================
# 1. Train-Only Inverse-Density Positive Weights & Prox-DDC Stage B
# =============================================================================
def compute_train_only_pos_weights_v7(
    y_all: np.ndarray, size_train_target: np.ndarray, tr: np.ndarray, bin_centers: np.ndarray
) -> np.ndarray:
    """Inverse-square-root density balancing over training-fold positives ONLY."""
    w_all = np.ones(len(y_all), dtype=np.float32)
    tr_pos_idx = tr[y_all[tr] == 1]
    if len(tr_pos_idx) <= 1:
        return w_all
    d_tr = size_train_target[tr_pos_idx]
    nearest = np.argmin(np.abs(d_tr[:, None] - bin_centers[None, :]), axis=1)
    counts = np.bincount(nearest, minlength=len(bin_centers)).astype(np.float64)
    sample_w = 1.0 / np.sqrt(np.maximum(counts[nearest], 1.0))
    sample_w = sample_w / np.mean(sample_w)
    w_all[tr_pos_idx] = sample_w.astype(np.float32)
    return w_all


@torch.no_grad()
def predict_v7_full_precision(
    model: ThermalMambaV7,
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
    zvis_out = np.zeros(n, dtype=np.float64)
    zphys_out = np.zeros(n, dtype=np.float64)
    sigp_out = np.zeros(n, dtype=np.float64)
    trustp_out = np.zeros(n, dtype=np.float64)
    cos_out = np.zeros(n, dtype=np.float64)

    for s in range(0, n, batch_size):
        b_idx = idx_arr[s:s + batch_size]
        xb = fetch_img_batch(imgs_source, b_idx, dev)
        pb = torch.from_numpy(phys_scaled[b_idx]).to(dev)
        lg, ps, _, diag = model(xb, pb, return_diag=True)
        lg_np = lg.detach().cpu().numpy().astype(np.float64)
        logits_out[s:s + batch_size] = lg_np
        probs_out[s:s + batch_size] = np.clip(expit(lg_np), 1e-7, 1.0 - 1.0e-7)
        sizes_out[s:s + batch_size] = ps.detach().cpu().numpy().astype(np.float64) / size_divisor
        zvis_out[s:s + batch_size] = diag["z_vis"].detach().cpu().numpy().astype(np.float64)
        zphys_out[s:s + batch_size] = diag["z_phys_mean"].detach().cpu().numpy().astype(np.float64)
        sigp_out[s:s + batch_size] = diag["sigma_phys"].detach().cpu().numpy().astype(np.float64)
        trustp_out[s:s + batch_size] = diag["trust_p"].detach().cpu().numpy().astype(np.float64)
        cos_out[s:s + batch_size] = diag["subspace_abs_cos"].detach().cpu().numpy().astype(np.float64)

    return {
        "y_logit": logits_out,
        "y_prob": probs_out,
        "size_pred": sizes_out,
        "z_vis": zvis_out,
        "z_phys": zphys_out,
        "sigma_phys": sigp_out,
        "trust_p": trustp_out,
        "subspace_abs_cos": cos_out,
    }


def run_prox_ddc_stage_b_v7(
    model: ThermalMambaV7,
    criterion: ThermalMambaV7Loss,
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
    Frozen-Trunk Proximal Sizing Refinement (`0.0`-bit classification drift!):
    Precomputes `(h_vis, h_phys, v_inv)` on `tr_pos` and `va_pos`, and micro-refines ONLY
    the compact HL-Gauss metrology head with proximal L2 anchoring toward Stage-A weights.
    """
    tr_pos = tr[y_all[tr] == 1]
    va_pos = va[y_all[va] == 1]
    if len(tr_pos) < 3 or len(va_pos) < 3:
        if len(va_pos) > 0:
            model.eval()
            with torch.no_grad():
                xb_v = fetch_img_batch(imgs_source, va_pos, dev)
                pb_v = torch.from_numpy(phys_scaled[va_pos]).to(dev)
                hv_v = model.encode_visual(xb_v)
                hp_v, _, _, _ = model.phys_encoder(pb_v)
                ps_v0, _, _ = model.forward_sizing_from_feats(hv_v, pb_v, h_phys=hp_v)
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
            hv_l, hp_l, vi_l = [], [], []
            for s in range(0, len(idx_sub), 128):
                b = idx_sub[s:s + 128]
                xb = fetch_img_batch(imgs_source, b, dev)
                pb = torch.from_numpy(phys_scaled[b]).to(dev)
                hv = model.encode_visual(xb)
                hp, _, _, _ = model.phys_encoder(pb)
                vi = model.proj_inv(hv)
                hv_l.append(hv.detach())
                hp_l.append(hp.detach())
                vi_l.append(vi.detach())
            return torch.cat(hv_l, dim=0), torch.cat(hp_l, dim=0), torch.cat(vi_l, dim=0)

        hv_tr, hp_tr, vi_tr = extract_pos_feats(tr_pos)
        hv_va, hp_va, _ = extract_pos_feats(va_pos)
        p_tr = torch.from_numpy(phys_scaled[tr_pos]).to(dev)
        s_tr = torch.from_numpy(size_train_target[tr_pos]).to(dev)
        w_tr = torch.from_numpy(pos_weights_all[tr_pos]).to(dev)
        p_va = torch.from_numpy(phys_scaled[va_pos]).to(dev)
        s_va_np = size_train_target[va_pos].astype(np.float64)

        ps_va0, _, _ = model.forward_sizing_from_feats(hv_va, p_va, h_phys=hp_va)
        best_vmae = float(mean_absolute_error(s_va_np, ps_va0.detach().cpu().numpy().astype(np.float64)))

    reg_modules = [model.proj_eq, model.eq_norm, model.reg_vis_proj, model.reg_phys_proj, model.reg_head]
    reg_params = []
    for m in reg_modules:
        reg_params.extend(list(m.parameters()))
    init_reg = [p.detach().clone() for p in reg_params]

    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_b_ep = 0
    opt_b = AdamW(reg_params, lr=3e-4, weight_decay=1e-4)
    rng = np.random.RandomState(seed + 777)
    bs_b = min(32, len(tr_pos))

    for bep in range(1, micro_epochs + 1):
        for m in reg_modules:
            m.train()
        perm = rng.permutation(len(tr_pos))
        for s in range(0, len(perm), bs_b):
            bi = perm[s:s + bs_b]
            opt_b.zero_grad(set_to_none=True)
            ps_b, hl_b, veq_b = model.forward_sizing_from_feats(hv_tr[bi], p_tr[bi], h_phys=hp_tr[bi])
            orth_b = F.cosine_similarity(vi_tr[bi], veq_b, dim=-1).pow(2).mean()
            prox_pen = sum((p - p0).pow(2).sum() for p, p0 in zip(reg_params, init_reg))
            loss_b = (
                criterion.positive_sizing_loss(model, ps_b, hl_b, s_tr[bi], w_tr[bi])
                + criterion.orth_weight * orth_b
                + 0.5 * prox_lambda * prox_pen
            )
            loss_b.backward()
            torch.nn.utils.clip_grad_norm_(reg_params, 5.0)
            opt_b.step()

        for m in reg_modules:
            m.eval()
        with torch.no_grad():
            ps_va, _, _ = model.forward_sizing_from_feats(hv_va, p_va, h_phys=hp_va)
            vmae = float(mean_absolute_error(s_va_np, ps_va.detach().cpu().numpy().astype(np.float64)))
            if vmae < best_vmae - 1e-4:
                best_vmae = vmae
                best_b_ep = bep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    return best_b_ep, best_vmae


@contextlib.contextmanager
def freeze_bn_running_stats(model: nn.Module):
    """Prevents SAM's perturbed ascent pass from polluting BatchNorm2d running statistics."""
    saved = []
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            saved.append((m, m.momentum))
            m.momentum = 0.0
    try:
        yield
    finally:
        for m, orig_mom in saved:
            m.momentum = orig_mom


# =============================================================================
# 2. Single-Fold End-to-End Trainer (Clean AdamW or SAM + OGM + Unified Val Th)
# =============================================================================
def train_and_save_one_v7_run(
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
    stage_b_epochs: int = 15,
    save_artifacts: bool = True,
) -> dict:
    t0 = time.time()
    sfx = f"_s{seed_offset}"
    tag = f"{model_name}{sfx}_{proto}_{fold}"
    seed = int(base_seed + seed_offset)
    set_all_seeds(seed)

    model, criterion, cfg = build_v7_model_and_loss(model_name, dataset_kind)
    model = model.to(dev)
    params_m = float(sum(p.numel() for p in model.parameters()) / 1e6)
    assert params_m < 4.0, f"{model_name} params={params_m:.4f}M >= 4.0M!"

    # Strictly train-only standardization
    phys_raw = phys_dict["27d"]
    mu, sd_safe = fit_scaler_params(phys_raw, tr)
    phys_scaled = apply_scaler_params(phys_raw, mu, sd_safe, clip_val=6.0)

    size_scale = AALTO_SEV_SCALE if dataset_kind == "aalto" else 1.0
    size_train_target = (size_true_native * size_scale).astype(np.float32)
    y_f32 = y_all.astype(np.float32)

    # Strictly train-only QuantilePLE edges, HL-Gauss bins & prior logit
    tr_pos_sizes = size_train_target[tr][y_all[tr] == 1]
    stat_info = model.fit_train_only_statistics(phys_scaled[tr], y_all[tr], tr_pos_sizes)
    bin_ref = (
        model.reg_head.bin_centers.detach().cpu().numpy()
        if model.use_hl_gauss
        else np.quantile(tr_pos_sizes, np.linspace(0.05, 0.95, 5)).astype(np.float32)
    )
    pos_weights_all = compute_train_only_pos_weights_v7(y_all, size_train_target, tr, bin_ref)

    phys_gpu = torch.from_numpy(phys_scaled).to(dev)
    y_gpu = torch.from_numpy(y_f32).to(dev)
    sz_gpu = torch.from_numpy(size_train_target).to(dev)
    w_gpu = torch.from_numpy(pos_weights_all).to(dev)

    if cfg["use_sam"]:
        opt = SAMOptimizer(model.parameters(), AdamW, rho=cfg["sam_rho"], lr=cfg["lr"], weight_decay=cfg["wd"])
        sched = CosineAnnealingLR(opt.base_optimizer, T_max=epochs, eta_min=1e-6)
    else:
        opt = AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
        sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)

    rng = np.random.RandomState(seed)
    vlb = y_all[va].astype(int)
    vsz_scaled = size_train_target[va].astype(np.float64)
    vpos = vlb == 1
    sign_va = np.where(vlb == 1, 1.0, -1.0).astype(np.float64)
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
        ep_losses, ogm_scales = [], []

        for s in range(0, len(perm), batch_size):
            b_idx = perm[s:s + batch_size]
            if len(b_idx) < 2:
                continue
            b_t = torch.as_tensor(b_idx, dtype=torch.long, device=dev)
            xb = fetch_img_batch(imgs_source, b_idx, dev)
            pb, yb, sb, wb = phys_gpu[b_t], y_gpu[b_t], sz_gpu[b_t], w_gpu[b_t]

            if cfg["use_sam"]:
                opt.zero_grad(set_to_none=True)
                lg, ps, orth, diag = model(xb, pb, return_diag=True)
                loss, lv, lp = criterion(model, lg, ps, orth, diag, yb, sb, wb)
                loss.backward()
                ogm_c = apply_ogm_gradient_modulation(model, lv, lp)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.first_step(zero_grad=True)

                # Freeze BN running-stat updates during SAM perturbed ascent pass (Foret et al. recipe)
                with freeze_bn_running_stats(model):
                    lg2, ps2, orth2, diag2 = model(xb, pb, return_diag=True)
                    loss2, lv2, lp2 = criterion(model, lg2, ps2, orth2, diag2, yb, sb, wb)
                    loss2.backward()
                    apply_ogm_gradient_modulation(model, lv2, lp2)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.second_step(zero_grad=True)
            else:
                opt.zero_grad(set_to_none=True)
                lg, ps, orth, diag = model(xb, pb, return_diag=True)
                loss, lv, lp = criterion(model, lg, ps, orth, diag, yb, sb, wb)
                loss.backward()
                ogm_c = apply_ogm_gradient_modulation(model, lv, lp)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()

            ep_losses.append(float(loss.item()))
            ogm_scales.append(ogm_c)

        cur_lr = float(opt.param_groups[0]["lr"])
        sched.step()

        # Validation evaluation (100% clean prior-free LLR probabilities)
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
        # Balanced LLR NLL tie-breaker (prior-invariant!)
        w_bal = np.where(vlb == 1, 0.5, 0.5)
        vnll = float(np.mean(w_bal * np.log1p(np.exp(np.clip(-sign_va * v_lg_np, -50.0, 50.0)))))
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
            "ogm_scale_mean": round(float(np.mean(ogm_scales)) if ogm_scales else 1.0, 4),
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
    if cfg["use_ddc"] and stage_b_epochs > 0:
        best_reg_b_ep, best_val_mae_scaled = run_prox_ddc_stage_b_v7(
            model, criterion, imgs_source, phys_scaled, y_all, size_train_target,
            pos_weights_all, tr, va, dev, seed=seed, micro_epochs=stage_b_epochs,
        )

    final_best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # 100% unified validation threshold selection (ZERO ad-hoc threshold hacks!)
    val_out = predict_v7_full_precision(model, imgs_source, phys_scaled, va, dev, size_divisor=size_scale)
    th_mid, th_raw = select_val_thresholds_unified(vlb, val_out["y_prob"])

    if np.sum(vpos) > 0:
        best_val_ap = float(average_precision_score(vlb, val_out["y_prob"]) * 100.0)
        best_val_mae_scaled = float(
            mean_absolute_error(size_true_native[va][vpos], val_out["size_pred"][vpos]) * size_scale
        )
        best_val_obj = best_val_ap - 25.0 * best_val_mae_scaled

    te_out = predict_v7_full_precision(model, imgs_source, phys_scaled, te, dev, size_divisor=size_scale)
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
        "train_prior_logit": stat_info["train_prior_logit"],
        "hl_sigma": stat_info["hl_sigma"],
        "test_sigma_phys_mean": round(float(np.mean(te_out["sigma_phys"])), 4),
        "test_trust_p_mean": round(float(np.mean(te_out["trust_p"])), 4),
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
            df_p["z_vis"] = pred_d["z_vis"]
            df_p["z_phys"] = pred_d["z_phys"]
            df_p["sigma_phys"] = pred_d["sigma_phys"]
            df_p["trust_p"] = pred_d["trust_p"]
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
                "stat_info": stat_info,
                "state_dict": final_best_state,
            },
            out_root / "checkpoints" / f"{tag}_best.pt",
        )
        (out_root / "folds" / f"{tag}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics


# =============================================================================
# 3. Server-Side Zero-Leakage Unit-Test Suite (`--run-unit-tests`)
# =============================================================================
def run_v7_server_unit_tests() -> None:
    print("=== [Zero-Leakage & Determinism Unit-Test Suite for Thermal-Mamba V7] ===", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    msu_splits_df = pd.read_csv(META_DIR / "split_audit_msu.csv")
    aalto_splits_df = pd.read_csv(META_DIR / "split_audit_aalto.csv")
    assert (msu_splits_df["uses_test_truth"] == False).all()
    assert (msu_splits_df["cross_split_history_frames"] == 0).all()
    assert (aalto_splits_df[aalto_splits_df["protocol"] == "A3_LOBO3F"]["build_overlap_tr_te"] == 0).all()
    print("[PASS 1/5] Pre-registered zero-leakage split audits verified.")

    # Active test-set corruption perturbation test on QuantilePLE, HL-Gauss bins & prior_logit!
    msu_meta = dict(np.load(CACHE_DIR / "msu_static_tabular_meta.npz", allow_pickle=True))
    splits_msu = np.load(CACHE_DIR / "splits_msu_audited.npz")
    tr, va, te = splits_msu["S3_1_tr"], splits_msu["S3_1_va"], splits_msu["S3_1_te"]

    phys_clean = assemble_split_isolated_features(msu_meta, tr, va, te)["27d"]
    mu_c, sd_c = fit_scaler_params(phys_clean, tr)
    sc_c = apply_scaler_params(phys_clean, mu_c, sd_c)
    m_c, _, _ = build_v7_model_and_loss("v7a_thermodual_vssd", "msu")
    st_c = m_c.fit_train_only_statistics(sc_c[tr], msu_meta["labels"][tr], msu_meta["sizes"][tr][msu_meta["labels"][tr] == 1])

    msu_corr = copy.deepcopy(msu_meta)
    for kf in ("phys_3d_raw", "base_dyn_6d", "iso_R_6d", "ir_feats_8d", "sizes", "labels"):
        a = msu_corr[kf].copy()
        a[te] = 999999.0
        msu_corr[kf] = a
    phys_x = assemble_split_isolated_features(msu_corr, tr, va, te)["27d"]
    mu_x, sd_x = fit_scaler_params(phys_x, tr)
    sc_x = apply_scaler_params(phys_x, mu_x, sd_x)
    m_x, _, _ = build_v7_model_and_loss("v7a_thermodual_vssd", "msu")
    st_x = m_x.fit_train_only_statistics(sc_x[tr], msu_corr["labels"][tr], msu_corr["sizes"][tr][msu_corr["labels"][tr] == 1])

    assert np.max(np.abs(sc_c[tr] - sc_x[tr])) == 0.0
    assert np.max(np.abs(sc_c[va] - sc_x[va])) == 0.0
    assert torch.max(torch.abs(m_c.phys_encoder.ple.bin_edges - m_x.phys_encoder.ple.bin_edges)).item() == 0.0
    assert torch.max(torch.abs(m_c.reg_head.bin_centers - m_x.reg_head.bin_centers)).item() == 0.0
    assert st_c == st_x
    print("[PASS 2/5] Active test-corruption perturbation test: 0.0 drift on scaler, PLE edges, HL-Gauss bins & prior_logit.")

    # Real MSU + Real Aalto B=1 vs B=32 check across all 4 candidates
    msu_imgs = np.load(CACHE_DIR / "msu_imgs_3ch_fp32.npy", mmap_mode="r")
    aalto_imgs = np.load(CACHE_DIR / "aalto_imgs_3ch_128_fp16.npy", mmap_mode="r")
    xm = torch.from_numpy(np.array(msu_imgs[:16], dtype=np.float32)).to(dev)
    xa = torch.from_numpy(np.array(aalto_imgs[:16], dtype=np.float32)).to(dev)
    pdum = torch.randn((16, 27), device=dev)

    for mname in ALL_TOURNAMENT_MODELS:
        set_all_seeds(42)
        mdl, _, _ = build_v7_model_and_loss(mname, "msu")
        mdl = mdl.to(dev).eval()
        pm = sum(p.numel() for p in mdl.parameters()) / 1e6
        assert pm < 4.0
        with torch.no_grad():
            for ds_lbl, xb in [("MSU", xm), ("Aalto", xa)]:
                lb, sb, _ = mdl(xb, pdum)
                l1 = torch.cat([mdl(xb[i:i + 1], pdum[i:i + 1])[0] for i in range(16)])
                s1 = torch.cat([mdl(xb[i:i + 1], pdum[i:i + 1])[1] for i in range(16)])
                assert float((lb - l1).abs().max().item()) < 1e-4
                assert float((sb - s1).abs().max().item()) < 1e-4
        print(f"[PASS 3/5] {mname:22s} | params={pm:.4f}M (<4M) | real MSU+Aalto B=1==B=16 < 1e-4")

    # End-to-end smoke run + .pt reload + float64 lossless verifier
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_root = Path(tmpd) / "msu_v7_unittest"
        res = train_and_save_one_v7_run(
            dataset_kind="msu",
            model_name="v7d_vssd_sam",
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
        mdl_re, _, _ = build_v7_model_and_loss("v7d_vssd_sam", "msu")
        mdl_re = mdl_re.to(dev).eval()
        mdl_re.load_state_dict(ckpt["state_dict"])
        phys_d2 = assemble_split_isolated_features(
            msu_meta, splits_msu["S3_2_tr"], splits_msu["S3_2_va"], splits_msu["S3_2_te"]
        )["27d"]
        ps_re = apply_scaler_params(phys_d2, ckpt["scaler_mu"], ckpt["scaler_sd"])
        out_re = predict_v7_full_precision(
            mdl_re, msu_imgs, ps_re, splits_msu["S3_2_te"], dev, size_divisor=ckpt["size_scale"]
        )
        df_csv = pd.read_csv(tmp_root / "predictions" / f"{res['tag']}_test.csv", float_precision="round_trip")
        pdiff = float(np.max(np.abs(out_re["y_prob"] - df_csv["y_prob"].values)))
        sdiff = float(np.max(np.abs(out_re["size_pred"] - df_csv["size_pred"].values)))
        assert pdiff < 1e-11 and sdiff < 1e-11
        vrep = verify_predictions_dir(tmp_root)
        print(
            f"[PASS 5/5] End-to-end SAM+ProxDDC smoke run, .pt reload (pdiff={pdiff:.2e}, sdiff={sdiff:.2e}) "
            f"& float64 verifier (AP_diff={vrep['max_ap_recompute_diff_pct']:.2e}) PASSED!"
        )
    print("=== [ALL V7 SERVER ZERO-LEAKAGE UNIT TESTS PASSED] ===", flush=True)


# =============================================================================
# 4. Hardware Profiler, Job Scheduler, Runner & Summarizer
# =============================================================================
def profile_hardware_with_v7(dev: torch.device, out_path: Path) -> pd.DataFrame:
    assert dev.type == "cuda", "Hardware profiling requires CUDA GPU!"
    msu_imgs = np.load(CACHE_DIR / "msu_imgs_3ch_fp32.npy", mmap_mode="r")
    x1 = torch.from_numpy(np.array(msu_imgs[:1], dtype=np.float32)).to(dev)
    p1 = torch.zeros((1, 27), device=dev)
    x32 = torch.from_numpy(np.array(msu_imgs[:32], dtype=np.float32)).to(dev)
    p32 = torch.zeros((32, 27), device=dev)

    to_prof = (
        [(m, "step3") for m in PRIMARY_9_MODELS]
        + [("tm_v5e_full", "v5"), ("tm_v6_full", "v6")]
        + [(m, "v7") for m in ALL_TOURNAMENT_MODELS]
    )
    rows = []
    for mname, fam in to_prof:
        torch.cuda.empty_cache()
        try:
            if fam == "step3":
                mdl, _, _, _ = build_step3_model_and_loss(mname, "msu")
                fam_lbl = "Step3 Baseline / V3 / V4"
            elif fam == "v5":
                mdl, _, _ = build_v5_model_and_loss(mname, "msu")
                fam_lbl = "Thermal-Mamba V5"
            elif fam == "v6":
                mdl, _, _ = build_v6_model_and_loss(mname, "msu")
                fam_lbl = "Thermal-Mamba V6"
            else:
                mdl, _, _ = build_v7_model_and_loss(mname, "msu")
                fam_lbl = "Thermal-Mamba V7 Candidate"
        except AssertionError as exc:
            print(f"[PROFILE-SKIP] {mname}: {exc}")
            continue
        mdl = mdl.to(dev).eval()
        pm = sum(p.numel() for p in mdl.parameters()) / 1e6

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
            vram_mb = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)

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
            "params_m": round(pm, 4),
            "latency_b1_ms": round(lat_ms, 3),
            "fps_b32": round(fps32, 1),
            "peak_vram_b1_mb": round(vram_mb, 2),
            "lens_150ms_realtime_margin_x": round(150.0 / lat_ms, 1),
            "device": torch.cuda.get_device_name(0),
        })
        print(
            f"[PROFILE] {mname:28s} | Params={pm:.4f}M | Lat(B=1)={lat_ms:.2f}ms | "
            f"FPS(B=32)={fps32:.1f} | VRAM={vram_mb:.1f}MB",
            flush=True,
        )

    df_p = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_p.to_csv(out_path, index=False)
    return df_p


def build_v7_job_list(
    dataset_kind: str,
    mode: str,
    winner_model: str = "v7a_thermodual_vssd",
    model_filter: list[str] | None = None,
    seed_filter: list[int] | None = None,
    proto_filter: list[str] | None = None,
) -> list[tuple[str, int, str, int, int]]:
    jobs = []
    if mode == "tournament":
        models_seed0 = ALL_TOURNAMENT_MODELS
        multiseed_models = []
        default_msu_protos = ["S3", "S4", "S_Layer5F"]
        default_aalto_protos = ["A2_IntraBuildBlock10F", "A3_LOBO3F"]
    elif mode == "full":
        multiseed_models = [winner_model]
        models_seed0 = V7P_PROPOSAL_ABLATIONS if winner_model in V7P_PROPOSAL_CANDIDATES else V7_ABLATION_VARIANTS
        default_msu_protos = ["S3", "S4", "S3_Buf1L", "S4_Buf1L", "S_Layer5F"]
        default_aalto_protos = ["A1_Random5F", "A2_IntraBuildBlock10F", "A3_LOBO3F"]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if dataset_kind == "msu":
        split_df = pd.read_csv(META_DIR / "split_audit_msu.csv")
        protos_use = proto_filter if proto_filter else default_msu_protos
        gen_df = split_df[split_df["protocol"].isin(protos_use)]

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
            for m in models_seed0:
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
            protos_use = (
                proto_filter
                if proto_filter
                else (default_aalto_protos if seed_off == 0 else ["A2_IntraBuildBlock10F", "A3_LOBO3F"])
            )
            sub_df = split_df[split_df["protocol"].isin(protos_use)]
            for m in multiseed_models:
                if model_filter and (m not in model_filter):
                    continue
                for _, r in sub_df.iterrows():
                    jobs.append((m, seed_off, r["protocol"], int(r["fold"]), 42 + int(r["fold"])))

        if seed_filter is None or (0 in seed_filter):
            protos0 = proto_filter if proto_filter else default_aalto_protos
            sub_df0 = split_df[split_df["protocol"].isin(protos0)]
            for m in models_seed0:
                if model_filter and (m not in model_filter):
                    continue
                for _, r in sub_df0.iterrows():
                    jobs.append((m, 0, r["protocol"], int(r["fold"]), 42 + int(r["fold"])))
    else:
        raise ValueError(dataset_kind)
    return jobs


def run_v7_dataset_suite(dataset_kind: str, args) -> None:
    assert torch.cuda.is_available(), "CUDA GPU required!"
    dev = torch.device("cuda")
    out_root = SUITE_ROOT / f"{dataset_kind}_deep_v7"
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

    all_jobs = build_v7_job_list(
        dataset_kind,
        mode=args.mode,
        winner_model=args.winner_model,
        model_filter=m_filter,
        seed_filter=s_filter,
        proto_filter=p_filter,
    )
    shard_jobs = [j for idx, j in enumerate(all_jobs) if (idx % args.num_shards) == args.shard_id]
    print(
        f"[{dataset_kind.upper()} V7 ({args.mode}) SHARD {args.shard_id}/{args.num_shards}] "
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
            res = train_and_save_one_v7_run(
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
                f"sigP={res['test_sigma_phys_mean']:.2f} | AP={res['pr_auc']} F1m={res['f1_mid']:.4f} "
                f"PosMAE={res['pos_mae_unit']} FPm={res['fp_mid']} ({res['seconds']:.1f}s)",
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
    print(f"[{dataset_kind.upper()} V7 SHARD {args.shard_id} COMPLETE] Elapsed={time.time() - t_start:.1f}s", flush=True)


def run_v7_verification_and_summary(tournament_only: bool = False, winner_model: str = "v7a_thermodual_vssd") -> None:
    print("=== [V7 Lossless Float64 Verification & Comparison Summary] ===", flush=True)
    out_sum = SUITE_ROOT / "final_audited_summaries"
    out_sum.mkdir(parents=True, exist_ok=True)
    sfx = "_tournament" if tournament_only else ""

    ver_rows = []
    for dkind, sub in [("msu", "msu_deep_v7"), ("aalto", "aalto_deep_v7")]:
        sdir = SUITE_ROOT / sub
        if not (sdir / "folds").exists() or len(list((sdir / "folds").glob("*.json"))) == 0:
            continue
        ver_rows.append(verify_predictions_dir(sdir))
        df_s, df_ms, df_f = summarize_v5_suite(dkind, sdir)
        df_s.to_csv(out_sum / f"{dkind}_v7_per_seed_summary{sfx}.csv", index=False)
        df_ms.to_csv(out_sum / f"{dkind}_v7_multiseed_summary{sfx}.csv", index=False)
        df_f.to_csv(out_sum / f"{dkind}_v7_all_folds{sfx}.csv", index=False)

        if dkind == "aalto":
            lobo = df_f[df_f["protocol"] == "A3_LOBO3F"]
            if len(lobo) > 0:
                piv = lobo.groupby(["model", "fold"])[
                    ["pr_auc", "roc_auc", "f1_mid", "f1_raw", "pos_mae_unit", "fp_mid"]
                ].agg(["mean", "std"])
                piv.to_csv(out_sum / f"aalto_v7_A3_LOBO_per_build_breakdown{sfx}.csv")

    df_ver = pd.DataFrame(ver_rows)
    if not tournament_only:
        df_ver.to_csv(META_DIR / "verification_report_v7.csv", index=False)
    print("[PASS] Lossless float64 recompute verification on V7:")
    print(df_ver.to_string(index=False))

    # Print clean side-by-side scoreboard for tournament or full mode
    for dkind in ("msu", "aalto"):
        p_ms = out_sum / f"{dkind}_v7_multiseed_summary{sfx}.csv"
        if p_ms.exists():
            df_show = pd.read_csv(p_ms)
            cols = [
                c for c in [
                    "model", "protocol", "n_seeds", "mean_ap_mean", "pool_ap_mean",
                    "pool_f1_mid_mean", "pool_pos_mae_mean", "bulk12_f1_mid_mean", "bulk12_pos_mae_um_mean"
                ] if c in df_show.columns
            ]
            print(f"\n--- {dkind.upper()} V7 SCOREBOARD ({'TOURNAMENT' if tournament_only else 'FULL'}) ---")
            print(df_show[cols].to_string(index=False))

    if tournament_only:
        return

    # Full master comparison + paired tests against V6, V5e, V4d & all baselines
    v6_master = pd.read_csv(out_sum / "v6_vs_v5_v4_baselines_master_comparison.csv")
    msu_v7_ms = pd.read_csv(out_sum / "msu_v7_multiseed_summary.csv")
    aalto_v7_ms = pd.read_csv(out_sum / "aalto_v7_multiseed_summary.csv")
    pd.concat([v6_master, msu_v7_ms, aalto_v7_ms], ignore_index=True).to_csv(
        out_sum / "v7_vs_all_master_comparison.csv", index=False
    )

    msu_folds_all = pd.concat(
        [
            pd.read_csv(out_sum / "msu_deep_all_folds_with_nested.csv"),
            pd.read_csv(out_sum / "msu_v5_all_folds.csv"),
            pd.read_csv(out_sum / "msu_v6_all_folds.csv"),
            pd.read_csv(out_sum / "msu_v7_all_folds.csv"),
            load_tabular_fold_df(SUITE_ROOT / "msu_tabular"),
        ],
        ignore_index=True,
    )
    aalto_folds_all = pd.concat(
        [
            pd.read_csv(out_sum / "aalto_deep_all_folds_with_nested.csv"),
            pd.read_csv(out_sum / "aalto_v5_all_folds.csv"),
            pd.read_csv(out_sum / "aalto_v6_all_folds.csv"),
            pd.read_csv(out_sum / "aalto_v7_all_folds.csv"),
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
            )
            .sort_values("fold")
            .reset_index(drop=True)
        )

    comparators = [
        ("TM-V6", "tm_v6_full"),
        ("TM-V5e", "tm_v5e_full"),
        ("TM-V4d", "tm_v4d_asym_bimodal_orth"),
        ("TM-V3", "dl_tm_v3_3ch_27d"),
        ("CNN-BiLSTM", "dl_cnn_bilstm_3ch_27d"),
        ("ResNet-18", "dl_resnet18_3ch_27d"),
        ("PyroNet-2D", "dl_pyronet2d_3ch_27d"),
        ("RF-27D", "tab_rf_27d"),
        ("XGB-27D", "tab_xgb_27d"),
    ]

    paired_rows, ci_rows = [], []
    for ds_lbl, df_f, protos in [
        ("MSU_DED", msu_folds_all, ["S3", "S3_Buf1L", "S4", "S4_Buf1L", "S_Layer5F"]),
        ("Aalto_LPBF", aalto_folds_all, ["A1_Random5F", "A2_IntraBuildBlock10F", "A3_LOBO3F"]),
    ]:
        for proto in protos:
            u_v7 = get_unit_df(df_f, winner_model, proto)
            u_v7_pos = u_v7[u_v7["n_pos"] > 0].reset_index(drop=True)
            w_pos = u_v7_pos["n_pos"].to_numpy()
            ap_lo, ap_hi = block_bootstrap_ci(u_v7_pos["pr_auc"].to_numpy())
            f1_lo, f1_hi = block_bootstrap_ci(u_v7_pos["f1_mid"].to_numpy())
            mae_lo, mae_hi = block_bootstrap_ci(u_v7_pos["pos_mae_unit"].to_numpy(), weights=w_pos)
            ci_rows.append({
                "dataset": ds_lbl, "protocol": proto, "model": winner_model, "n_pos_units": len(u_v7_pos),
                "unit_mean_ap": round(float(u_v7_pos["pr_auc"].mean()), 2),
                "ap_boot95_lo": round(ap_lo, 2) if np.isfinite(ap_lo) else np.nan,
                "ap_boot95_hi": round(ap_hi, 2) if np.isfinite(ap_hi) else np.nan,
                "unit_mean_f1_mid": round(float(u_v7_pos["f1_mid"].mean()), 4),
                "f1_boot95_lo": round(f1_lo, 4) if np.isfinite(f1_lo) else np.nan,
                "f1_boot95_hi": round(f1_hi, 4) if np.isfinite(f1_hi) else np.nan,
                "weighted_pos_mae": round(float(np.sum(w_pos * u_v7_pos["pos_mae_unit"]) / np.sum(w_pos)), 2),
                "mae_boot95_lo": round(mae_lo, 2) if np.isfinite(mae_lo) else np.nan,
                "mae_boot95_hi": round(mae_hi, 2) if np.isfinite(mae_hi) else np.nan,
            })

            for comp_lbl, comp_key in comparators:
                u_c = get_unit_df(df_f, comp_key, proto)
                u_c_pos = u_c[u_c["n_pos"] > 0].reset_index(drop=True)
                assert np.array_equal(u_v7_pos["fold"].values, u_c_pos["fold"].values)
                for m_col, m_name, higher_better, use_w in [
                    ("pr_auc", "FoldAP_pct (higher=better)", True, False),
                    ("f1_mid", "FoldF1_mid (higher=better)", True, False),
                    ("pos_mae_unit", "PosMAE_unit (lower=better)", False, True),
                ]:
                    d_vec = u_v7_pos[m_col].to_numpy() - u_c_pos[m_col].to_numpy()
                    w_diff, p_w = exact_sign_flip_p(d_vec, weights=w_pos if use_w else None)
                    u_diff, p_u = exact_sign_flip_p(d_vec, weights=None)
                    _, p_wilc = wilcoxon_exact_or_safe(d_vec)
                    wins = int(np.sum(d_vec > 1e-9)) if higher_better else int(np.sum(d_vec < -1e-9))
                    ties = int(np.sum(np.abs(d_vec) <= 1e-9))
                    losses = int(np.sum(d_vec < -1e-9)) if higher_better else int(np.sum(d_vec > 1e-9))
                    paired_rows.append({
                        "dataset": ds_lbl, "protocol": proto, "metric": m_name,
                        "n_independent_units": len(d_vec), "reference_model": winner_model,
                        "comparator_model": comp_lbl, "primary_diff_v7_minus_comp": round(w_diff, 4),
                        "unweighted_unit_diff": round(u_diff, 4), "v7_win_tie_loss": f"{wins}-{ties}-{losses}",
                        "exact_signflip_p": round(p_w, 4), "exact_unweighted_signflip_p": round(p_u, 4),
                        "wilcoxon_exact_p": round(p_wilc, 4) if np.isfinite(p_wilc) else np.nan,
                    })

    pd.DataFrame(ci_rows).to_csv(out_sum / "v7_bootstrap_95ci_summary.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(out_sum / "v7_paired_statistical_tests.csv", index=False)
    print(f"[PASS] Saved V7 master comparison, bootstrap CIs & {len(paired_rows)} exact paired tests.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tournament", "full"], default="tournament")
    ap.add_argument("--winner-model", type=str, default="v7a_thermodual_vssd")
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
    ap.add_argument("--summarize-tournament", action="store_true")
    ap.add_argument("--summarize-full", action="store_true")
    args = ap.parse_args()

    if args.run_unit_tests:
        run_v7_server_unit_tests()
        return

    if args.profile_only:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        profile_hardware_with_v7(
            dev, SUITE_ROOT / "final_audited_summaries" / "hardware_efficiency_profile_with_v7.csv"
        )
        return

    if args.summarize_tournament:
        run_v7_verification_and_summary(tournament_only=True, winner_model=args.winner_model)
        return

    if args.summarize_full:
        run_v7_verification_and_summary(tournament_only=False, winner_model=args.winner_model)
        return

    if args.dataset in ("msu", "both"):
        run_v7_dataset_suite("msu", args)
    if args.dataset in ("aalto", "both"):
        run_v7_dataset_suite("aalto", args)


if __name__ == "__main__":
    main()
