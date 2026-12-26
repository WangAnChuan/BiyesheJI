#!/usr/bin/env python3
"""
SCI-Skills M5 Local Statistical Uncertainty & Paired Nonparametric Testing Suite (Audited 3-Seed Edition)
Project: biyesheji-thermal-mamba-2026 (Family M, Stage M5)
Source of Truth: docs/03_experiments/audited_suite_20261225/ (3,339 verified zero-drift runs)
Policy: Zero-API, 100% Real Verified CSV Inputs, Independent Block/LayerGroup/Build Experimental Units.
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
AUD_ROOT = EXP_ROOT / "audited_suite_20261225"
OUT_DIR = Path(__file__).resolve().parent
RNG_SEED = 20261226
N_BOOT = 10000


def exact_sign_flip_p(diffs: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, float]:
    """Exact two-sided sign-flip permutation test over independent experimental units (blocks/builds)."""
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
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=float)
    perm_stats = signs @ (w * d)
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
    """Cluster/block bootstrap 95% percentile CI resampling independent blocks/builds with replacement."""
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
    print("=== SCI-Skills M5 Audited 3-Seed Statistical Inference Execution ===")
    print(f"Python: {sys.version.split()[0]} | Platform: {platform.platform()}")
    print(f"numpy: {np.__version__} | pandas: {pd.__version__} | scipy: {scipy.__version__}")
    print(f"Bootstrap resamples: {N_BOOT} | Fixed RNG seed: {RNG_SEED}")

    msu_ms = pd.read_csv(AUD_ROOT / "final_audited_summaries/msu_deep_multiseed_summary.csv")
    msu_folds = pd.read_csv(AUD_ROOT / "final_audited_summaries/msu_deep_all_folds_with_nested.csv")
    aalto_ms = pd.read_csv(AUD_ROOT / "final_audited_summaries/aalto_deep_multiseed_summary.csv")
    aalto_folds = pd.read_csv(AUD_ROOT / "final_audited_summaries/aalto_deep_all_folds_with_nested.csv")
    msu_tab = pd.read_csv(AUD_ROOT / "msu_tabular/msu_tabular_master_summary.csv")
    aalto_tab = pd.read_csv(AUD_ROOT / "aalto_tabular/aalto_tabular_master_summary.csv")
    ver_rep = pd.read_csv(AUD_ROOT / "metadata/verification_report_full.csv")

    assert (ver_rep["max_ap_recompute_diff_pct"] == 0.0).all(), "Non-zero AP drift in verification report!"
    print(f"Verified 0.0% AP/F1 recompute drift across {int(ver_rep['verified_csvs'].sum())} prediction CSVs.")

    model_labels_msu = [
        ("PyroNet-2D", "dl_pyronet2d_3ch_27d"),
        ("AnalyserPyro++", "dl_analyserpyropp_3ch_27d"),
        ("Res-RCNN (img-only)", "dl_res_rcnn_3ch_imgonly"),
        ("ResNet-18", "dl_resnet18_3ch_27d"),
        ("CNN-BiLSTM", "dl_cnn_bilstm_3ch_27d"),
        ("MFN-Mamba", "dl_mfn_mamba_3ch_27d"),
        ("Thermal-Mamba V3", "dl_tm_v3_3ch_27d"),
        ("Thermal-Mamba V4a", "tm_v4a_meanmax_calib"),
        ("Thermal-Mamba V4b", "tm_v4b_asym_route"),
        ("Thermal-Mamba V4c", "tm_v4c_asym_bimodal"),
        ("Thermal-Mamba V4d", "tm_v4d_asym_bimodal_orth"),
        ("TM-Nested-Auto", "tm_nested_val_auto"),
    ]
    model_labels_aalto = [m for m in model_labels_msu if m[1] not in ("tm_v4a_meanmax_calib", "tm_v4b_asym_route")]

    summary_rows = []
    unit_lookup: dict[tuple[str, str, str], pd.DataFrame] = {}

    # 1) Build independent experimental-unit summaries (averaging over seeds within each block/build first!)
    for ds_name, ms_df, folds_df, m_list, protos in [
        ("MSU_DED", msu_ms, msu_folds, model_labels_msu, ["S3", "S3_Buf1L", "S4", "S4_Buf1L", "S_Layer5F"]),
        ("Aalto_LPBF", aalto_ms, aalto_folds, model_labels_aalto, ["A1_Random5F", "A2_IntraBuildBlock10F", "A3_LOBO3F"]),
    ]:
        for lbl, key in m_list:
            for proto in protos:
                r = ms_df[(ms_df["model"] == key) & (ms_df["protocol"] == proto)]
                if len(r) == 0:
                    continue
                r0 = r.iloc[0]
                f_sub = folds_df[(folds_df["model"] == key) & (folds_df["protocol"] == proto)].copy()
                # Collapse across seeds per independent fold/block/build so seeds NEVER inflate sample size n!
                f_unit = (
                    f_sub.groupby("fold", as_index=False)
                    .agg(
                        n_samples=("n_samples", "first"),
                        n_pos=("n_pos", "first"),
                        params_m=("params_m", "mean"),
                        pr_auc=("pr_auc", "mean"),
                        f1_mid=("f1_mid", "mean"),
                        f1_raw=("f1_raw", "mean"),
                        pos_mae_unit=("pos_mae_unit", "mean"),
                        pos_maxae_unit=("pos_maxae_unit", "mean"),
                        fp_mid=("fp_mid", "mean"),
                        far_mid_pct=("far_mid_pct", "mean"),
                    )
                    .sort_values("fold")
                    .reset_index(drop=True)
                )
                unit_lookup[(ds_name, lbl, proto)] = f_unit

                f_pos = f_unit[f_unit["n_pos"] > 0]
                ap_lo, ap_hi = block_bootstrap_ci(f_pos["pr_auc"].to_numpy(), seed=RNG_SEED)
                mae_lo, mae_hi = block_bootstrap_ci(
                    f_pos["pos_mae_unit"].to_numpy(), weights=f_pos["n_pos"].to_numpy(), seed=RNG_SEED
                )

                summary_rows.append(
                    {
                        "dataset": ds_name,
                        "protocol": proto,
                        "model_label": lbl,
                        "model_key": key,
                        "n_seeds": int(r0["n_seeds"]),
                        "params_m": round(float(f_unit["params_m"].mean()), 4),
                        "n_total_units": int(len(f_unit)),
                        "n_pos_units": int(len(f_pos)),
                        "mean_ap": float(r0["mean_ap_mean"]),
                        "seed_sd_mean_ap": float(r0["mean_ap_sd"]),
                        "unit_ap_sd": round(float(f_pos["pr_auc"].std(ddof=1)), 2) if len(f_pos) > 1 else 0.0,
                        "ap_boot95_lo": round(ap_lo, 2) if np.isfinite(ap_lo) else np.nan,
                        "ap_boot95_hi": round(ap_hi, 2) if np.isfinite(ap_hi) else np.nan,
                        "pool_ap": float(r0["pool_ap_mean"]),
                        "seed_sd_pool_ap": float(r0["pool_ap_sd"]),
                        "thctr_ap": float(r0["thctr_ap_mean"]),
                        "seed_sd_thctr_ap": float(r0["thctr_ap_sd"]),
                        "pool_f1_mid": float(r0["pool_f1_mid_mean"]),
                        "seed_sd_f1_mid": float(r0["pool_f1_mid_sd"]),
                        "pool_f1_raw": float(r0["pool_f1_raw_mean"]),
                        "pool_pos_mae": float(r0["pool_pos_mae_mean"]),
                        "seed_sd_pos_mae": float(r0["pool_pos_mae_sd"]),
                        "pool_pos_medae": float(r0["pool_pos_medae_mean"]),
                        "max_ae": round(float(f_pos["pos_maxae_unit"].max()), 2),
                        "mae_boot95_lo": round(mae_lo, 2) if np.isfinite(mae_lo) else np.nan,
                        "mae_boot95_hi": round(mae_hi, 2) if np.isfinite(mae_hi) else np.nan,
                        "b1_mae_um": float(r0["b1_pos_mae_um_mean"]) if "b1_pos_mae_um_mean" in r0 and pd.notna(r0["b1_pos_mae_um_mean"]) else np.nan,
                        "bulk12_f1": float(r0["bulk12_f1_mid_mean"]) if "bulk12_f1_mid_mean" in r0 and pd.notna(r0["bulk12_f1_mid_mean"]) else np.nan,
                        "bulk12_mae_um": float(r0["bulk12_pos_mae_um_mean"]) if "bulk12_pos_mae_um_mean" in r0 and pd.notna(r0["bulk12_pos_mae_um_mean"]) else np.nan,
                        "zero_pos_fold_far_pct": float(r0["zero_pos_fold_far_pct_mean"]) if "zero_pos_fold_far_pct_mean" in r0 and pd.notna(r0["zero_pos_fold_far_pct_mean"]) else np.nan,
                    }
                )

    df_summary = pd.DataFrame(summary_rows)
    out_sum_path = OUT_DIR / "m5_statistical_audit_summary.csv"
    df_summary.to_csv(out_sum_path, index=False)

    # 2) Paired Nonparametric Tests over Independent Experimental Units (3-seed unit averages)
    paired_rows = []
    comparators = [
        "PyroNet-2D",
        "AnalyserPyro++",
        "Res-RCNN (img-only)",
        "ResNet-18",
        "CNN-BiLSTM",
        "MFN-Mamba",
        "Thermal-Mamba V3",
        "Thermal-Mamba V4c",
    ]

    for ref_lbl in ["Thermal-Mamba V4d", "TM-Nested-Auto"]:
        # MSU paired protocols
        for proto, u_desc in [
            ("S3", "Independent 6-layer block with >=1 XCT pore (n=9, 3-seed avg)"),
            ("S3_Buf1L", "1-layer buffered 6-layer block with >=1 XCT pore (n=9, 3-seed avg)"),
            ("S4", "Forward chronological 6-layer block with >=1 XCT pore (n=5, 3-seed avg)"),
            ("S_Layer5F", "Whole-layer grouped fold (n=5, 3-seed avg)"),
        ]:
            f_ref = unit_lookup[("MSU_DED", ref_lbl, proto)]
            f_ref_p = f_ref[f_ref["n_pos"] > 0].reset_index(drop=True)
            for comp_lbl in comparators:
                f_c = unit_lookup[("MSU_DED", comp_lbl, proto)]
                f_c_p = f_c[f_c["n_pos"] > 0].reset_index(drop=True)
                w = f_ref_p["n_pos"].to_numpy()

                d_mae = f_ref_p["pos_mae_unit"].to_numpy() - f_c_p["pos_mae_unit"].to_numpy()
                w_diff, p_w = exact_sign_flip_p(d_mae, weights=w)
                u_diff, p_u = exact_sign_flip_p(d_mae, weights=None)
                _, p_wilc = wilcoxon_exact_or_safe(d_mae)
                paired_rows.append(
                    {
                        "dataset": "MSU_DED",
                        "protocol": proto,
                        "metric": "PosMAE_um (lower=better)",
                        "n_paired_units": len(d_mae),
                        "unit_definition": u_desc,
                        "reference_model": ref_lbl,
                        "comparator_model": comp_lbl,
                        "weighted_pool_diff": round(w_diff, 2),
                        "unweighted_unit_mean_diff": round(u_diff, 2),
                        "win_tie_loss": f"{int(np.sum(d_mae < -1e-9))}-{int(np.sum(np.abs(d_mae) <= 1e-9))}-{int(np.sum(d_mae > 1e-9))}",
                        "exact_weighted_signflip_p": round(p_w, 4),
                        "exact_unweighted_signflip_p": round(p_u, 4),
                        "wilcoxon_exact_p": round(p_wilc, 4) if np.isfinite(p_wilc) else np.nan,
                    }
                )

        # Aalto paired protocols
        for proto, u_desc in [
            ("A2_IntraBuildBlock10F", "Intra-build contiguous layer block with >=1 OT defect (n=9, 3-seed avg)"),
            ("A3_LOBO3F", "Independent LPBF print build (n=3, 3-seed avg; min exact 2-sided p=0.25)"),
        ]:
            f_ref = unit_lookup[("Aalto_LPBF", ref_lbl, proto)]
            f_ref_p = f_ref[f_ref["n_pos"] > 0].reset_index(drop=True)
            for comp_lbl in comparators:
                f_c = unit_lookup[("Aalto_LPBF", comp_lbl, proto)]
                f_c_p = f_c[f_c["n_pos"] > 0].reset_index(drop=True)
                w = f_ref_p["n_pos"].to_numpy()

                for m_name, col, higher_better in [
                    ("Fold_PR_AUC_pct (higher=better)", "pr_auc", True),
                    ("Fold_F1_mid (higher=better)", "f1_mid", True),
                    ("PosMAE_milli (lower=better)", "pos_mae_unit", False),
                ]:
                    d = f_ref_p[col].to_numpy() - f_c_p[col].to_numpy()
                    w_diff, p_w = exact_sign_flip_p(d, weights=w)
                    u_diff, p_u = exact_sign_flip_p(d, weights=None)
                    _, p_wilc = wilcoxon_exact_or_safe(d)
                    wins = int(np.sum(d > 1e-9)) if higher_better else int(np.sum(d < -1e-9))
                    losses = int(np.sum(d < -1e-9)) if higher_better else int(np.sum(d > 1e-9))
                    ties = int(np.sum(np.abs(d) <= 1e-9))
                    paired_rows.append(
                        {
                            "dataset": "Aalto_LPBF",
                            "protocol": proto,
                            "metric": m_name,
                            "n_paired_units": len(d),
                            "unit_definition": u_desc,
                            "reference_model": ref_lbl,
                            "comparator_model": comp_lbl,
                            "weighted_pool_diff": round(w_diff, 4 if "F1" in m_name else 2),
                            "unweighted_unit_mean_diff": round(u_diff, 4 if "F1" in m_name else 2),
                            "win_tie_loss": f"{wins}-{ties}-{losses}",
                            "exact_weighted_signflip_p": round(p_w, 4),
                            "exact_unweighted_signflip_p": round(p_u, 4),
                            "wilcoxon_exact_p": round(p_wilc, 4) if np.isfinite(p_wilc) else np.nan,
                        }
                    )

    df_paired = pd.DataFrame(paired_rows)
    out_paired_path = OUT_DIR / "m5_paired_tests.csv"
    df_paired.to_csv(out_paired_path, index=False)

    print("\n--- [1] MSU 3-Seed Summary (S3, S3_Buf1L, S_Layer5F, S4) ---")
    print(
        df_summary[(df_summary["dataset"] == "MSU_DED") & (df_summary["protocol"].isin(["S3", "S3_Buf1L", "S_Layer5F", "S4"]))][
            ["protocol", "model_label", "mean_ap", "seed_sd_mean_ap", "pool_ap", "thctr_ap", "pool_f1_mid", "pool_pos_mae", "seed_sd_pos_mae", "mae_boot95_lo", "mae_boot95_hi", "b1_mae_um", "bulk12_mae_um", "zero_pos_fold_far_pct"]
        ].to_string(index=False)
    )

    print("\n--- [2] Aalto 3-Seed Summary (A2_IntraBuildBlock10F & A3_LOBO3F) ---")
    print(
        df_summary[(df_summary["dataset"] == "Aalto_LPBF") & (df_summary["protocol"].isin(["A2_IntraBuildBlock10F", "A3_LOBO3F"]))][
            ["protocol", "model_label", "mean_ap", "seed_sd_mean_ap", "ap_boot95_lo", "ap_boot95_hi", "pool_ap", "thctr_ap", "pool_f1_mid", "pool_pos_mae", "mae_boot95_lo", "mae_boot95_hi"]
        ].to_string(index=False)
    )

    print("\n--- [3] Key Paired Nonparametric Contrasts (Thermal-Mamba V4d vs Baselines) ---")
    print(
        df_paired[
            (df_paired["reference_model"] == "Thermal-Mamba V4d")
            & (
                ((df_paired["dataset"] == "MSU_DED") & (df_paired["protocol"].isin(["S3", "S3_Buf1L", "S_Layer5F"])))
                | ((df_paired["dataset"] == "Aalto_LPBF") & (df_paired["protocol"].isin(["A2_IntraBuildBlock10F", "A3_LOBO3F"])))
            )
        ].to_string(index=False)
    )

    print(f"\nSaved: {out_sum_path}")
    print(f"Saved: {out_paired_path}")
    print("=== M5 AUDITED 3-SEED STATISTICAL EXECUTION COMPLETE (0 ERRORS) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
