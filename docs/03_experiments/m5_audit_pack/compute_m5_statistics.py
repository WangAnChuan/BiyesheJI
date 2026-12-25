#!/usr/bin/env python3
"""
SCI-Skills M5 Local Statistical Uncertainty & Paired Nonparametric Testing Suite
Project: biyesheji-thermal-mamba-2026 (Family M, Stage M5)
Policy: Zero-API, 100% Real Verified CSV Inputs, Independent Block/Build Experimental Units.
"""

from __future__ import annotations

import itertools
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats

EXP_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent
RNG_SEED = 20261225
N_BOOT = 10000


def exact_sign_flip_p(diffs: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, float]:
    """
    Exact two-sided sign-flip permutation test over independent experimental units (folds/blocks).
    Respects block-level independence (no frame-level pseudoreplication).
    Returns (observed_stat, exact_two_sided_p).
    """
    d = np.asarray(diffs, dtype=float)
    mask = np.isfinite(d)
    d = d[mask]
    n = len(d)
    if n == 0:
        return np.nan, np.nan
    if weights is not None:
        w = np.asarray(weights, dtype=float)[mask]
        w = w / np.sum(w)
    else:
        w = np.ones(n, dtype=float) / n

    obs = float(np.sum(w * d))
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=float)  # (2^n, n)
    perm_stats = signs @ (w * d)
    # Exact two-sided p-value with floating-point tolerance
    p_val = float(np.mean(np.abs(perm_stats) >= (abs(obs) - 1e-12)))
    return obs, p_val


def wilcoxon_exact_or_safe(diffs: np.ndarray) -> tuple[float, float]:
    """Exact paired Wilcoxon signed-rank two-sided test on non-zero finite differences."""
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    nz = d[np.abs(d) > 1e-12]
    if len(nz) < 2:
        return np.nan, np.nan
    res = stats.wilcoxon(nz, alternative="two-sided", method="exact")
    return float(res.statistic), float(res.pvalue)


def block_bootstrap_ci(
    vals: np.ndarray,
    weights: np.ndarray | None = None,
    n_boot: int = N_BOOT,
    seed: int = RNG_SEED,
) -> tuple[float, float]:
    """Cluster/block bootstrap 95% percentile CI resampling independent blocks with replacement."""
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
        valid = w_sum > 0
        est = np.sum(w_b[valid] * v_b[valid], axis=1) / w_sum[valid]
    else:
        est = np.mean(v_b, axis=1)
    lo, hi = np.percentile(est, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> int:
    print("=== SCI-Skills M5 Statistical Audit & Paired Inference Execution ===")
    print(f"Python: {sys.version.split()[0]} | Platform: {platform.platform()}")
    print(f"numpy: {np.__version__} | pandas: {pd.__version__} | scipy: {scipy.__version__}")
    print(f"Bootstrap resamples: {N_BOOT} | Fixed RNG seed: {RNG_SEED}")

    # 1. Load real verified CSVs
    msu_base_sum = pd.read_csv(EXP_ROOT / "baselines_clean_20261220/summary/master_summary.csv")
    msu_base_folds = pd.read_csv(EXP_ROOT / "baselines_clean_20261220/summary/all_folds_raw.csv")
    msu_fair_cal = pd.read_csv(EXP_ROOT / "baselines_clean_20261220/summary/fair_calibration_diagnostic.csv")
    msu_v4_sum = pd.read_csv(EXP_ROOT / "tm_v4_sci_20261221/summary/v4_master_summary.csv")
    msu_v4_folds = pd.read_csv(EXP_ROOT / "tm_v4_sci_20261221/summary/v4_all_folds_raw.csv")
    aalto_deep_sum = pd.read_csv(EXP_ROOT / "aalto_lpbf_benchmark/summary/aalto_deep_master_summary.csv")
    aalto_deep_folds = pd.read_csv(EXP_ROOT / "aalto_lpbf_benchmark/summary/aalto_deep_folds_raw.csv")
    aalto_tab_sum = pd.read_csv(EXP_ROOT / "aalto_lpbf_benchmark/tabular_results/aalto_tabular_summary.csv")
    aalto_splits = pd.read_csv(EXP_ROOT / "aalto_lpbf_benchmark/split_audit_aalto.csv")

    print("Loaded all 9 verified CSV inputs successfully.")

    # ------------------------------------------------------------------
    # PART A: MSU Ti-6Al-4V DED Summary with Uncertainty Intervals
    # ------------------------------------------------------------------
    msu_models = [
        ("PyroNet-2D", "base", "dl_pyronet2d_3ch_27d", 0),
        ("AnalyserPyro++", "base", "dl_analyserpyropp_3ch_27d", 0),
        ("Res-RCNN (img-only)", "base", "dl_res_rcnn_3ch_imgonly", 0),
        ("ResNet-18", "base", "dl_resnet18_3ch_27d", 0),
        ("CNN-BiLSTM", "base", "dl_cnn_bilstm_3ch_27d", 0),
        ("MFN-Mamba", "base", "dl_mfn_mamba_3ch_27d", 0),
        ("Thermal-Mamba V3", "base", "dl_tm_v3_bounded_3ch_27d", 0),
        ("Thermal-Mamba V4a", "v4", "tm_v4a_meanmax_calib", 0),
        ("Thermal-Mamba V4b", "v4", "tm_v4b_asym_route", 0),
        ("Thermal-Mamba V4c", "v4", "tm_v4c_asym_bimodal", 0),
        ("Thermal-Mamba V4d", "v4", "tm_v4d_asym_bimodal_orth", 0),
    ]

    summary_rows = []
    msu_fold_lookup: dict[tuple[str, str], pd.DataFrame] = {}

    for label, src, key, seed_off in msu_models:
        for proto in ["S2", "S3", "S4", "S3b", "S4b"]:
            if src == "base":
                r = msu_base_sum[(msu_base_sum["model"] == key) & (msu_base_sum["protocol"] == proto)]
                f = msu_base_folds[(msu_base_folds["model"] == key) & (msu_base_folds["protocol"] == proto)].copy()
                cal = msu_fair_cal[(msu_fair_cal["model"] == key) & (msu_fair_cal["protocol"] == proto)]
                thctr_ap = float(cal["valth_centered_pool_ap"].iloc[0]) if len(cal) else np.nan
                f1_main = float(r["pool_f1"].iloc[0])
                f["f1_eval"] = f["f1"]
            else:
                r = msu_v4_sum[
                    (msu_v4_sum["model"] == key)
                    & (msu_v4_sum["seed_offset"] == seed_off)
                    & (msu_v4_sum["protocol"] == proto)
                ]
                f = msu_v4_folds[
                    (msu_v4_folds["model"] == key)
                    & (msu_v4_folds["seed_offset"] == seed_off)
                    & (msu_v4_folds["protocol"] == proto)
                ].copy()
                thctr_ap = float(r["thctr_pool_ap"].iloc[0])
                f1_main = float(r["pool_f1_mid"].iloc[0])
                f["f1_eval"] = f["f1"]

            assert len(r) == 1, f"Expected 1 row for {key} {proto}, got {len(r)}"
            r0 = r.iloc[0]
            f = f.sort_values("fold").reset_index(drop=True)
            f["pos_mae_um"] = f["pos_mae"] * 1000.0
            msu_fold_lookup[(label, proto)] = f

            f_pos = f[f["test_positive"] > 0]
            fold_ap_med = float(f_pos["pr_auc"].median())
            fold_ap_iqr = float(f_pos["pr_auc"].quantile(0.75) - f_pos["pr_auc"].quantile(0.25))
            fold_mae_mean = float(f_pos["pos_mae_um"].mean())
            fold_mae_sd = float(f_pos["pos_mae_um"].std(ddof=1)) if len(f_pos) > 1 else np.nan
            fold_mae_med = float(f_pos["pos_mae_um"].median())
            fold_mae_iqr = float(f_pos["pos_mae_um"].quantile(0.75) - f_pos["pos_mae_um"].quantile(0.25))
            fold_f1_mean = float(f_pos["f1_eval"].mean())
            fold_f1_sd = float(f_pos["f1_eval"].std(ddof=1)) if len(f_pos) > 1 else np.nan

            # Verify exact pooled PosMAE matches weighted fold average within rounding
            weighted_mae = float(np.sum(f_pos["test_positive"] * f_pos["pos_mae_um"]) / np.sum(f_pos["test_positive"]))
            assert abs(weighted_mae - float(r0["pool_pos_mae_um"])) < 0.06, (
                f"Traceability mismatch {label} {proto}: {weighted_mae:.2f} vs {r0['pool_pos_mae_um']}"
            )

            summary_rows.append(
                {
                    "dataset": "MSU_DED",
                    "protocol": proto,
                    "model_label": label,
                    "model_key": key,
                    "params_m": float(r0["params_m"]),
                    "n_total_folds": int(r0["n_folds"]),
                    "n_pos_folds": int(r0["n_pos_folds"]),
                    "mean_ap": float(r0["mean_ap"]),
                    "std_ap": float(r0["std_ap"]),
                    "fold_ap_median": round(fold_ap_med, 2),
                    "fold_ap_iqr": round(fold_ap_iqr, 2),
                    "pool_ap": float(r0["pool_ap"]),
                    "thctr_ap": thctr_ap,
                    "ap_boot95_lo": float(r0["ap_ci_lo"]),
                    "ap_boot95_hi": float(r0["ap_ci_hi"]),
                    "pool_f1": f1_main,
                    "fold_f1_mean": round(fold_f1_mean, 4),
                    "fold_f1_sd": round(fold_f1_sd, 4),
                    "pool_pos_mae": float(r0["pool_pos_mae_um"]),
                    "med_ae": float(r0["med_ae_um"]),
                    "max_ae": float(r0["max_ae_um"]),
                    "mae_boot95_lo": float(r0["mae_ci_lo"]),
                    "mae_boot95_hi": float(r0["mae_ci_hi"]),
                    "fold_mae_mean": round(fold_mae_mean, 2),
                    "fold_mae_sd": round(fold_mae_sd, 2),
                    "fold_mae_median": round(fold_mae_med, 2),
                    "fold_mae_iqr": round(fold_mae_iqr, 2),
                    "b1_mae_um": float(r0["b1_mae_um"]) if pd.notna(r0.get("b1_mae_um", np.nan)) else np.nan,
                    "bulk13_ap": float(r0["bulk13_ap"]) if pd.notna(r0.get("bulk13_ap", np.nan)) else np.nan,
                    "bulk13_f1": float(r0["bulk13_f1"]) if pd.notna(r0.get("bulk13_f1", np.nan)) else np.nan,
                    "bulk13_mae_um": float(r0["bulk13_mae_um"]) if pd.notna(r0.get("bulk13_mae_um", np.nan)) else np.nan,
                }
            )

    # ------------------------------------------------------------------
    # PART B: Aalto ADDLAB LPBF Summary with Fold Stats & Cluster Bootstrap CIs
    # ------------------------------------------------------------------
    aalto_models = [
        ("PyroNet-2D", "dl_pyronet2d_3ch_27d"),
        ("AnalyserPyro++", "dl_analyser_pp_3ch_27d"),
        ("Res-RCNN (img-only)", "dl_res_rcnn_3ch_imgonly"),
        ("ResNet-18", "dl_resnet18_3ch_27d"),
        ("CNN-BiLSTM", "dl_cnn_bilstm_3ch_27d"),
        ("MFN-Mamba", "dl_mfn_mamba_3ch_27d"),
        ("Thermal-Mamba V3", "dl_thermal_mamba_v3_3ch_27d"),
        ("Thermal-Mamba V4c", "tm_v4c_asym_bimodal"),
        ("Thermal-Mamba V4d", "tm_v4d_asym_bimodal_orth"),
    ]
    aalto_fold_lookup: dict[tuple[str, str], pd.DataFrame] = {}

    for label, key in aalto_models:
        for proto in ["A1_Random5F", "A2_Block10F", "A3_LOBO3F"]:
            r = aalto_deep_sum[(aalto_deep_sum["Model"] == key) & (aalto_deep_sum["Protocol"] == proto)]
            assert len(r) == 1
            r0 = r.iloc[0]
            f = aalto_deep_folds[(aalto_deep_folds["model"] == key) & (aalto_deep_folds["protocol"] == proto)].copy()
            f = f.merge(aalto_splits[["protocol", "fold", "n_te", "pos_te"]], on=["protocol", "fold"], how="left")
            f = f.sort_values("fold").reset_index(drop=True)
            aalto_fold_lookup[(label, proto)] = f

            f_pos = f[f["pos_te"] > 0]
            # Verify weighted PosMAE traceability
            w_mae = float(np.sum(f_pos["pos_te"] * f_pos["pos_mae_milli"]) / np.sum(f_pos["pos_te"]))
            assert abs(w_mae - float(r0["PosMAE_milli"])) < 0.06, (
                f"Aalto PosMAE mismatch {label} {proto}: {w_mae:.2f} vs {r0['PosMAE_milli']}"
            )

            ap_lo, ap_hi = block_bootstrap_ci(f_pos["pr_auc"].to_numpy(), seed=RNG_SEED)
            mae_lo, mae_hi = block_bootstrap_ci(
                f_pos["pos_mae_milli"].to_numpy(), weights=f_pos["pos_te"].to_numpy(), seed=RNG_SEED
            )

            summary_rows.append(
                {
                    "dataset": "Aalto_LPBF",
                    "protocol": proto,
                    "model_label": label,
                    "model_key": key,
                    "params_m": float(r0["Params_M"]),
                    "n_total_folds": int(r0["Folds"]),
                    "n_pos_folds": int(len(f_pos)),
                    "mean_ap": float(r0["MeanAP"]),
                    "std_ap": round(float(f_pos["pr_auc"].std(ddof=1)), 2) if len(f_pos) > 1 else np.nan,
                    "fold_ap_median": round(float(f_pos["pr_auc"].median()), 2),
                    "fold_ap_iqr": round(float(f_pos["pr_auc"].quantile(0.75) - f_pos["pr_auc"].quantile(0.25)), 2),
                    "pool_ap": float(r0["PoolAP"]),
                    "thctr_ap": float(r0["ThCtrAP"]),
                    "ap_boot95_lo": round(ap_lo, 2) if np.isfinite(ap_lo) else np.nan,
                    "ap_boot95_hi": round(ap_hi, 2) if np.isfinite(ap_hi) else np.nan,
                    "pool_f1": float(r0["F1_mid"]),
                    "fold_f1_mean": round(float(f_pos["f1_mid"].mean()), 4),
                    "fold_f1_sd": round(float(f_pos["f1_mid"].std(ddof=1)), 4) if len(f_pos) > 1 else np.nan,
                    "pool_pos_mae": float(r0["PosMAE_milli"]),
                    "med_ae": round(float(f_pos["pos_mae_milli"].median()), 2),
                    "max_ae": round(float(f_pos["pos_mae_milli"].max()), 2),
                    "mae_boot95_lo": round(mae_lo, 2) if np.isfinite(mae_lo) else np.nan,
                    "mae_boot95_hi": round(mae_hi, 2) if np.isfinite(mae_hi) else np.nan,
                    "fold_mae_mean": round(float(f_pos["pos_mae_milli"].mean()), 2),
                    "fold_mae_sd": round(float(f_pos["pos_mae_milli"].std(ddof=1)), 2) if len(f_pos) > 1 else np.nan,
                    "fold_mae_median": round(float(f_pos["pos_mae_milli"].median()), 2),
                    "fold_mae_iqr": round(
                        float(f_pos["pos_mae_milli"].quantile(0.75) - f_pos["pos_mae_milli"].quantile(0.25)), 2
                    ),
                    "b1_mae_um": np.nan,
                    "bulk13_ap": np.nan,
                    "bulk13_f1": np.nan,
                    "bulk13_mae_um": np.nan,
                }
            )

    df_summary = pd.DataFrame(summary_rows)
    out_sum_path = OUT_DIR / "m5_statistical_audit_summary.csv"
    df_summary.to_csv(out_sum_path, index=False)

    # ------------------------------------------------------------------
    # PART C: Paired Fold-Level Nonparametric Contrasts (V4d vs Baselines)
    # ------------------------------------------------------------------
    paired_rows = []

    # 1) MSU S3 (n=9 positive 6-layer blocks) & S4 (n=5 positive forward blocks)
    msu_comp_targets = [
        "PyroNet-2D",
        "AnalyserPyro++",
        "Res-RCNN (img-only)",
        "ResNet-18",
        "CNN-BiLSTM",
        "MFN-Mamba",
        "Thermal-Mamba V3",
        "Thermal-Mamba V4c",
    ]
    for proto in ["S3", "S4"]:
        f_v4d = msu_fold_lookup[("Thermal-Mamba V4d", proto)]
        f_v4d_pos = f_v4d[f_v4d["test_positive"] > 0].reset_index(drop=True)
        for base_lbl in msu_comp_targets:
            f_b = msu_fold_lookup[(base_lbl, proto)]
            f_b_pos = f_b[f_b["test_positive"] > 0].reset_index(drop=True)
            assert np.array_equal(f_v4d_pos["fold"].to_numpy(), f_b_pos["fold"].to_numpy())

            w = f_v4d_pos["test_positive"].to_numpy()
            # Metric 1: PosMAE (um), negative diff = V4d reduces error
            d_mae = f_v4d_pos["pos_mae_um"].to_numpy() - f_b_pos["pos_mae_um"].to_numpy()
            w_diff_mae, p_perm_w_mae = exact_sign_flip_p(d_mae, weights=w)
            u_diff_mae, p_perm_u_mae = exact_sign_flip_p(d_mae, weights=None)
            w_stat_mae, p_wilc_mae = wilcoxon_exact_or_safe(d_mae)
            wins_mae = int(np.sum(d_mae < -1e-9))
            ties_mae = int(np.sum(np.abs(d_mae) <= 1e-9))
            loss_mae = int(np.sum(d_mae > 1e-9))

            paired_rows.append(
                {
                    "dataset": "MSU_DED",
                    "protocol": proto,
                    "metric": "PosMAE_um (lower=better)",
                    "n_paired_units": len(d_mae),
                    "unit_definition": "Independent 6-layer block with >=1 XCT pore",
                    "reference_model": "Thermal-Mamba V4d",
                    "comparator_model": base_lbl,
                    "weighted_pool_diff": round(w_diff_mae, 2),
                    "unweighted_fold_mean_diff": round(u_diff_mae, 2),
                    "fold_median_diff": round(float(np.median(d_mae)), 2),
                    "win_tie_loss": f"{wins_mae}-{ties_mae}-{loss_mae}",
                    "exact_weighted_signflip_p": round(p_perm_w_mae, 4),
                    "exact_unweighted_signflip_p": round(p_perm_u_mae, 4),
                    "wilcoxon_exact_p": round(p_wilc_mae, 4) if np.isfinite(p_wilc_mae) else np.nan,
                }
            )

            # Metric 2: Fold PR-AUC (%), positive diff = V4d improves AP
            d_ap = f_v4d_pos["pr_auc"].to_numpy() - f_b_pos["pr_auc"].to_numpy()
            _, p_perm_u_ap = exact_sign_flip_p(d_ap, weights=None)
            _, p_wilc_ap = wilcoxon_exact_or_safe(d_ap)
            wins_ap = int(np.sum(d_ap > 1e-9))
            ties_ap = int(np.sum(np.abs(d_ap) <= 1e-9))
            loss_ap = int(np.sum(d_ap < -1e-9))
            paired_rows.append(
                {
                    "dataset": "MSU_DED",
                    "protocol": proto,
                    "metric": "Fold_PR_AUC_pct (higher=better)",
                    "n_paired_units": len(d_ap),
                    "unit_definition": "Independent 6-layer block with >=1 XCT pore",
                    "reference_model": "Thermal-Mamba V4d",
                    "comparator_model": base_lbl,
                    "weighted_pool_diff": round(float(np.sum(w * d_ap) / np.sum(w)), 2),
                    "unweighted_fold_mean_diff": round(float(np.mean(d_ap)), 2),
                    "fold_median_diff": round(float(np.median(d_ap)), 2),
                    "win_tie_loss": f"{wins_ap}-{ties_ap}-{loss_ap}",
                    "exact_weighted_signflip_p": np.nan,
                    "exact_unweighted_signflip_p": round(p_perm_u_ap, 4),
                    "wilcoxon_exact_p": round(p_wilc_ap, 4) if np.isfinite(p_wilc_ap) else np.nan,
                }
            )

    # 2) Aalto A2_Block10F (n=9 positive blocks) & A3_LOBO3F (n=3 independent print builds)
    aalto_comp_targets = [
        "PyroNet-2D",
        "AnalyserPyro++",
        "Res-RCNN (img-only)",
        "ResNet-18",
        "CNN-BiLSTM",
        "MFN-Mamba",
        "Thermal-Mamba V3",
        "Thermal-Mamba V4c",
    ]
    for proto, unit_desc in [
        ("A2_Block10F", "Contiguous layer block with >=1 OT defect (n=9)"),
        ("A3_LOBO3F", "Independent LPBF print build (n=3; min exact 2-sided p=0.25)"),
    ]:
        f_v4d = aalto_fold_lookup[("Thermal-Mamba V4d", proto)]
        f_v4d_pos = f_v4d[f_v4d["pos_te"] > 0].reset_index(drop=True)
        for base_lbl in aalto_comp_targets:
            f_b = aalto_fold_lookup[(base_lbl, proto)]
            f_b_pos = f_b[f_b["pos_te"] > 0].reset_index(drop=True)
            assert np.array_equal(f_v4d_pos["fold"].to_numpy(), f_b_pos["fold"].to_numpy())
            w = f_v4d_pos["pos_te"].to_numpy()

            # PR-AUC
            d_ap = f_v4d_pos["pr_auc"].to_numpy() - f_b_pos["pr_auc"].to_numpy()
            _, p_perm_u_ap = exact_sign_flip_p(d_ap, weights=None)
            _, p_wilc_ap = wilcoxon_exact_or_safe(d_ap)
            paired_rows.append(
                {
                    "dataset": "Aalto_LPBF",
                    "protocol": proto,
                    "metric": "Fold_PR_AUC_pct (higher=better)",
                    "n_paired_units": len(d_ap),
                    "unit_definition": unit_desc,
                    "reference_model": "Thermal-Mamba V4d",
                    "comparator_model": base_lbl,
                    "weighted_pool_diff": round(float(np.sum(w * d_ap) / np.sum(w)), 2),
                    "unweighted_fold_mean_diff": round(float(np.mean(d_ap)), 2),
                    "fold_median_diff": round(float(np.median(d_ap)), 2),
                    "win_tie_loss": f"{int(np.sum(d_ap > 1e-9))}-{int(np.sum(np.abs(d_ap) <= 1e-9))}-{int(np.sum(d_ap < -1e-9))}",
                    "exact_weighted_signflip_p": np.nan,
                    "exact_unweighted_signflip_p": round(p_perm_u_ap, 4),
                    "wilcoxon_exact_p": round(p_wilc_ap, 4) if np.isfinite(p_wilc_ap) else np.nan,
                }
            )

            # F1_mid
            d_f1 = f_v4d_pos["f1_mid"].to_numpy() - f_b_pos["f1_mid"].to_numpy()
            _, p_perm_u_f1 = exact_sign_flip_p(d_f1, weights=None)
            _, p_wilc_f1 = wilcoxon_exact_or_safe(d_f1)
            paired_rows.append(
                {
                    "dataset": "Aalto_LPBF",
                    "protocol": proto,
                    "metric": "Fold_F1_mid (higher=better)",
                    "n_paired_units": len(d_f1),
                    "unit_definition": unit_desc,
                    "reference_model": "Thermal-Mamba V4d",
                    "comparator_model": base_lbl,
                    "weighted_pool_diff": round(float(np.sum(w * d_f1) / np.sum(w)), 4),
                    "unweighted_fold_mean_diff": round(float(np.mean(d_f1)), 4),
                    "fold_median_diff": round(float(np.median(d_f1)), 4),
                    "win_tie_loss": f"{int(np.sum(d_f1 > 1e-9))}-{int(np.sum(np.abs(d_f1) <= 1e-9))}-{int(np.sum(d_f1 < -1e-9))}",
                    "exact_weighted_signflip_p": np.nan,
                    "exact_unweighted_signflip_p": round(p_perm_u_f1, 4),
                    "wilcoxon_exact_p": round(p_wilc_f1, 4) if np.isfinite(p_wilc_f1) else np.nan,
                }
            )

            # PosMAE_milli
            d_mae = f_v4d_pos["pos_mae_milli"].to_numpy() - f_b_pos["pos_mae_milli"].to_numpy()
            w_diff_mae, p_perm_w_mae = exact_sign_flip_p(d_mae, weights=w)
            u_diff_mae, p_perm_u_mae = exact_sign_flip_p(d_mae, weights=None)
            _, p_wilc_mae = wilcoxon_exact_or_safe(d_mae)
            paired_rows.append(
                {
                    "dataset": "Aalto_LPBF",
                    "protocol": proto,
                    "metric": "PosMAE_milli (lower=better)",
                    "n_paired_units": len(d_mae),
                    "unit_definition": unit_desc,
                    "reference_model": "Thermal-Mamba V4d",
                    "comparator_model": base_lbl,
                    "weighted_pool_diff": round(w_diff_mae, 2),
                    "unweighted_fold_mean_diff": round(u_diff_mae, 2),
                    "fold_median_diff": round(float(np.median(d_mae)), 2),
                    "win_tie_loss": f"{int(np.sum(d_mae < -1e-9))}-{int(np.sum(np.abs(d_mae) <= 1e-9))}-{int(np.sum(d_mae > 1e-9))}",
                    "exact_weighted_signflip_p": round(p_perm_w_mae, 4),
                    "exact_unweighted_signflip_p": round(p_perm_u_mae, 4),
                    "wilcoxon_exact_p": round(p_wilc_mae, 4) if np.isfinite(p_wilc_mae) else np.nan,
                }
            )

    df_paired = pd.DataFrame(paired_rows)
    out_paired_path = OUT_DIR / "m5_paired_tests.csv"
    df_paired.to_csv(out_paired_path, index=False)

    # ------------------------------------------------------------------
    # PART D: Print Key Audit Findings for Traceable Log
    # ------------------------------------------------------------------
    print("\n--- [1] MSU DED S3 & S4 Uncertainty Summary (95% Bootstrap CI & Fold Mean±SD) ---")
    s3_sub = df_summary[(df_summary["dataset"] == "MSU_DED") & (df_summary["protocol"] == "S3")][
        ["model_label", "pool_pos_mae", "mae_boot95_lo", "mae_boot95_hi", "fold_mae_mean", "fold_mae_sd", "b1_mae_um", "bulk13_f1", "bulk13_mae_um"]
    ]
    print(s3_sub.to_string(index=False))

    s4_sub = df_summary[(df_summary["dataset"] == "MSU_DED") & (df_summary["protocol"] == "S4")][
        ["model_label", "mean_ap", "std_ap", "pool_ap", "ap_boot95_lo", "ap_boot95_hi", "thctr_ap", "pool_f1", "pool_pos_mae", "med_ae"]
    ]
    print("\nMSU S4:")
    print(s4_sub.to_string(index=False))

    print("\n--- [2] Aalto LPBF A2 & A3_LOBO Uncertainty Summary ---")
    a2_sub = df_summary[(df_summary["dataset"] == "Aalto_LPBF") & (df_summary["protocol"].isin(["A2_Block10F", "A3_LOBO3F"]))][
        ["protocol", "model_label", "mean_ap", "std_ap", "pool_ap", "thctr_ap", "ap_boot95_lo", "ap_boot95_hi", "pool_f1", "fold_f1_mean", "fold_f1_sd", "pool_pos_mae", "med_ae", "mae_boot95_lo", "mae_boot95_hi"]
    ]
    print(a2_sub.to_string(index=False))

    print("\n--- [3] Key Paired Nonparametric Contrasts (V4d vs Competing Models) ---")
    key_p = df_paired[
        ((df_paired["dataset"] == "MSU_DED") & (df_paired["protocol"] == "S3") & (df_paired["metric"].str.startswith("PosMAE")))
        | ((df_paired["dataset"] == "Aalto_LPBF") & (df_paired["protocol"] == "A2_Block10F"))
        | ((df_paired["dataset"] == "Aalto_LPBF") & (df_paired["protocol"] == "A3_LOBO3F") & (df_paired["metric"].str.startswith("Fold_F1")))
    ]
    print(key_p.to_string(index=False))

    # Multi-seed stability check on MSU S3 (V4c vs CNN-BiLSTM vs PyroNet-2D)
    print("\n--- [4] Multi-Seed Stability Check (Seeds 0, 1000, 2000 on MSU S3 PosMAE) ---")
    for m_lbl, m_key, base_s0 in [
        ("CNN-BiLSTM", "dl_cnn_bilstm_3ch_27d", True),
        ("PyroNet-2D", "dl_pyronet2d_3ch_27d", True),
        ("Thermal-Mamba V4c", "tm_v4c_asym_bimodal", False),
    ]:
        vals = []
        if base_s0:
            v0 = msu_base_sum[(msu_base_sum["model"] == m_key) & (msu_base_sum["protocol"] == "S3")]["pool_pos_mae_um"].iloc[0]
            vals.append(float(v0))
        v_rest = msu_v4_sum[(msu_v4_sum["model"] == m_key) & (msu_v4_sum["protocol"] == "S3")]["pool_pos_mae_um"].tolist()
        vals.extend([float(x) for x in v_rest])
        print(f"  {m_lbl:20s}: seeds={vals} -> Mean={np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f} um")

    # Per-build A3_LOBO breakdown for full transparency
    print("\n--- [5] Aalto A3_LOBO Per-Build Exact Breakdown (Folds 0, 1, 2) ---")
    lobo_piv = aalto_deep_folds[aalto_deep_folds["protocol"] == "A3_LOBO3F"].pivot(
        index="model", columns="fold", values=["pr_auc", "f1_mid", "pos_mae_milli"]
    )
    print(lobo_piv.to_string())

    print(f"\nSaved: {out_sum_path}")
    print(f"Saved: {out_paired_path}")
    print("=== M5 STATISTICAL AUDIT EXECUTION COMPLETE (0 ERRORS) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
