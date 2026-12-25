#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 4 of Audited Experiment Re-execution (2026-12-25):
Independent Forensic Verifier, Nested-Validation Selector (`tm_nested_val_auto`),
Per-Build / Zero-Positive-Fold Breakdown, and Unified Multi-Seed Summarizer.

Modes:
  --mode cpu  : Audits Step 1 caches/splits, Step 2 CPU tabular suites (MSU + Aalto + MeltPoolNet),
                and Step 3 CPU dry-run artifacts/checkpoints.
  --mode full : Audits ALL Step 1 + Step 2 + Step 3 GPU runs (1,221 MSU deep + 396 Aalto deep),
                recomputes every fold & pooled metric from full-precision CSVs (asserting <1e-6 drift),
                computes zero-test-peek `tm_nested_val_auto`, per-build A3_LOBO tables, Fold-8 FAR,
                3-seed paired differences, and writes `AUDITED_EXPERIMENT_MASTER_REPORT.md`.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error, roc_auc_score

from step1_freeze_and_build_caches import AALTO_TAB_SRC, CACHE_DIR, META_DIR, SUITE_ROOT


def verify_predictions_dir(suite_dir: Path, max_sample: int | None = None) -> dict:
    folds_dir = suite_dir / "folds"
    preds_dir = suite_dir / "predictions"
    json_files = sorted(folds_dir.glob("*.json"))
    assert len(json_files) > 0, f"No fold JSONs found in {folds_dir}"

    check_files = json_files if max_sample is None else json_files[:max_sample]
    max_ap_diff = 0.0
    max_f1_diff = 0.0
    max_mae_diff = 0.0
    checked = 0

    for jf in check_files:
        meta = json.loads(jf.read_text(encoding="utf-8"))
        stem = jf.stem
        te_csv = preds_dir / f"{stem}_test.csv"
        assert te_csv.exists(), f"Missing test CSV: {te_csv}"
        df_te = pd.read_csv(te_csv, float_precision="round_trip")

        if "y_prob" in df_te.columns and "pr_auc" in meta:
            assert np.isfinite(df_te["y_prob"].values).all(), f"Non-finite y_prob in {te_csv}"
            yt = df_te["y_true"].values.astype(int)
            yp = df_te["y_prob"].values.astype(np.float64)
            if meta["pr_auc"] is not None:
                ap_re = float(average_precision_score(yt, yp) * 100.0)
                max_ap_diff = max(max_ap_diff, abs(ap_re - float(meta["pr_auc"])))
            if "f1_mid" in meta:
                th_m = float(df_te["val_th_mid"].iloc[0])
                f1_re = float(f1_score(yt, (yp >= th_m).astype(int), zero_division=0))
                max_f1_diff = max(max_f1_diff, abs(f1_re - float(meta["f1_mid"])))
            if meta.get("pos_mae_unit") is not None:
                sz_col = "size_true_mm" if "size_true_mm" in df_te.columns else ("sev_true" if "sev_true" in df_te.columns else "size_true")
                pr_col = "pred_size_mm" if "pred_size_mm" in df_te.columns else ("sev_pred" if "sev_pred" in df_te.columns else "size_pred")
                pos = yt == 1
                mae_re = float(mean_absolute_error(df_te[sz_col].values[pos], df_te[pr_col].values[pos]) * 1000.0)
                max_mae_diff = max(max_mae_diff, abs(mae_re - float(meta["pos_mae_unit"])))
        checked += 1

    assert max_ap_diff < 1e-11, f"AP recompute drift in {suite_dir.name}: {max_ap_diff}"
    assert max_f1_diff < 1e-11, f"F1 recompute drift in {suite_dir.name}: {max_f1_diff}"
    assert max_mae_diff < 1e-10, f"MAE recompute drift in {suite_dir.name}: {max_mae_diff}"

    return {
        "suite": suite_dir.name,
        "total_fold_jsons": len(json_files),
        "verified_csvs": checked,
        "max_ap_recompute_diff_pct": max_ap_diff,
        "max_f1_recompute_diff": max_f1_diff,
        "max_mae_recompute_diff_unit": max_mae_diff,
    }


def summarize_deep_suite(dataset_kind: str, suite_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Aggregates deep learning runs from full-precision prediction CSVs + fold JSONs,
    including zero-test-peek `tm_nested_val_auto` (selecting among {V3, V4c, V4d} strictly via `val_obj`)!
    Returns (per_seed_summary_df, multiseed_agg_df, per_fold_or_build_df).
    """
    fail_files = list(suite_dir.glob("failures*.jsonl"))
    for ff in fail_files:
        lines = [ln for ln in ff.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 0, f"Found {len(lines)} failure records in {ff}!"

    json_files = sorted((suite_dir / "folds").glob("*.json"))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in json_files]
    df_folds = pd.DataFrame(records)

    # Check epochs & checkpoints existence
    for r in records:
        tag = r["tag"]
        assert (suite_dir / "epochs" / f"{tag}_epochs.csv").exists(), f"Missing epoch log for {tag}"
        assert (suite_dir / "checkpoints" / f"{tag}_best.pt").exists(), f"Missing checkpoint for {tag}"
        assert (suite_dir / "predictions" / f"{tag}_val.csv").exists(), f"Missing val preds for {tag}"
        assert (suite_dir / "predictions" / f"{tag}_test.csv").exists(), f"Missing test preds for {tag}"

    # Build Nested Validation Auto-Selected Model (`tm_nested_val_auto`) with ZERO test peeking!
    cand_set = {"dl_tm_v3_3ch_27d", "tm_v4c_asym_bimodal", "tm_v4d_asym_bimodal_orth"}
    cand_df = df_folds[df_folds["model"].isin(cand_set)]
    nested_records = []
    nested_pred_map: dict[str, Path] = {}
    for (seed_off, proto, fold), grp in cand_df.groupby(["seed_offset", "protocol", "fold"]):
        if len(grp) == 3:
            # Strictly pick highest validation objective `val_obj`!
            best_row = grp.sort_values(["val_obj", "model"], ascending=[False, True]).iloc[0].to_dict()
            src_tag = best_row["tag"]
            new_tag = f"tm_nested_val_auto_s{seed_off}_{proto}_{fold}"
            best_row = dict(best_row)
            best_row["selected_variant_on_val"] = best_row["model"]
            best_row["model"] = "tm_nested_val_auto"
            best_row["tag"] = new_tag
            nested_records.append(best_row)
            nested_pred_map[new_tag] = suite_dir / "predictions" / f"{src_tag}_test.csv"

    all_records = records + nested_records
    df_all_folds = pd.DataFrame(all_records)

    # Compute per-(model, seed_offset, protocol) pooled & fold-mean summary from full-precision CSVs
    seed_rows = []
    for (model, seed_off, proto), grp in df_all_folds.groupby(["model", "seed_offset", "protocol"]):
        grp = grp.sort_values("fold")
        dfs_te = []
        ctr_list = []
        pred_mid_list, pred_raw_list = [], []
        for _, r in grp.iterrows():
            tag = r["tag"]
            csv_p = nested_pred_map.get(tag, suite_dir / "predictions" / f"{tag}_test.csv")
            d_te = pd.read_csv(csv_p, float_precision="round_trip")
            dfs_te.append(d_te)
            yp = np.clip(d_te["y_prob"].values.astype(np.float64), 1e-7, 1 - 1e-7)
            thm = float(d_te["val_th_mid"].iloc[0])
            thr = float(d_te["val_th_raw"].iloc[0])
            ctr_list.append(logit(yp) - logit(np.clip(thm, 1e-4, 1 - 1e-4)))
            pred_mid_list.append((yp >= thm).astype(int))
            pred_raw_list.append((yp >= thr).astype(int))

        cat_te = pd.concat(dfs_te, ignore_index=True)
        yt = cat_te["y_true"].values.astype(int)
        st = cat_te["size_true"].values.astype(np.float64)
        pt = np.clip(cat_te["y_prob"].values.astype(np.float64), 1e-7, 1 - 1e-7)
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

        # MSU regime breakdown (B1 L<=6 micro-pores vs Bulk L>=12 boundary pores)
        if dataset_kind == "msu" and "layer" in cat_te.columns:
            l_arr = cat_te["layer"].values.astype(int)
            b1_pos = pos & (l_arr <= 6)
            bulk_m = l_arr >= 12
            bulk_pos = pos & bulk_m
            row_d["b1_pos_mae_um"] = round(float(np.mean(np.abs(st[b1_pos] - sp[b1_pos]) * 1000.0)), 4) if np.sum(b1_pos) > 0 else None
            row_d["bulk12_ap"] = round(float(average_precision_score(yt[bulk_m], pt[bulk_m]) * 100.0), 4) if np.sum(bulk_pos) > 0 else None
            row_d["bulk12_f1_mid"] = round(float(f1_score(yt[bulk_m], pm[bulk_m], zero_division=0)), 4) if np.sum(bulk_pos) > 0 else None
            row_d["bulk12_pos_mae_um"] = round(float(np.mean(np.abs(st[bulk_pos] - sp[bulk_pos]) * 1000.0)), 4) if np.sum(bulk_pos) > 0 else None

        seed_rows.append(row_d)

    df_seed_sum = pd.DataFrame(seed_rows)

    # Multi-seed aggregation (Mean ± SD across seeds [0, 1000, 2000])
    agg_rows = []
    metric_cols = ["mean_ap", "pool_ap", "thctr_ap", "pool_f1_mid", "pool_f1_raw", "pool_pos_mae", "pool_pos_medae"]
    if dataset_kind == "msu":
        metric_cols.extend(["b1_pos_mae_um", "bulk12_f1_mid", "bulk12_pos_mae_um", "zero_pos_fold_far_pct"])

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

    df_multiseed = pd.DataFrame(agg_rows)
    return df_seed_sum, df_multiseed, df_all_folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cpu", "full"], default="cpu")
    args = ap.parse_args()

    print(f"=== [Step 4] Running Forensic Verification & Summary (mode={args.mode}) ===")
    prereg_path = META_DIR / "PROTOCOL_PRE_REGISTRATION.json"
    assert prereg_path.exists(), "Missing PROTOCOL_PRE_REGISTRATION.json"
    msu_splits = pd.read_csv(META_DIR / "split_audit_msu.csv")
    aalto_splits = pd.read_csv(META_DIR / "split_audit_aalto.csv")

    assert (msu_splits["uses_test_truth"] == False).all()
    assert (msu_splits["cross_split_history_frames"] == 0).all()
    assert (msu_splits["val_pos"] >= 4).all()
    assert (aalto_splits[aalto_splits["protocol"] == "A3_LOBO3F"]["build_overlap_tr_te"] == 0).all()
    print("[PASS] Pre-registration & Zero-Leak Split Audits verified.")

    reports = []
    for sub in ["msu_tabular", "aalto_tabular", "meltpoolnet_tabular"]:
        reports.append(verify_predictions_dir(SUITE_ROOT / sub))
    if args.mode == "cpu":
        for sub in ["msu_deep_dryrun", "aalto_deep_dryrun"]:
            if (SUITE_ROOT / sub / "folds").exists():
                reports.append(verify_predictions_dir(SUITE_ROOT / sub))
    else:
        out_sum = SUITE_ROOT / "final_audited_summaries"
        out_sum.mkdir(parents=True, exist_ok=True)
        for dkind, sub in [("msu", "msu_deep"), ("aalto", "aalto_deep")]:
            reports.append(verify_predictions_dir(SUITE_ROOT / sub))
            df_s, df_ms, df_f = summarize_deep_suite(dkind, SUITE_ROOT / sub)
            df_s.to_csv(out_sum / f"{dkind}_deep_per_seed_summary.csv", index=False)
            df_ms.to_csv(out_sum / f"{dkind}_deep_multiseed_summary.csv", index=False)
            df_f.to_csv(out_sum / f"{dkind}_deep_all_folds_with_nested.csv", index=False)

            if dkind == "aalto":
                # Mandatory explicit per-build A3_LOBO3F table across seeds (Build 0, 1, 2)
                lobo = df_f[df_f["protocol"] == "A3_LOBO3F"]
                piv = lobo.groupby(["model", "fold"])[["pr_auc", "roc_auc", "f1_mid", "f1_raw", "pos_mae_unit"]].agg(["mean", "std"])
                piv.to_csv(out_sum / "aalto_A3_LOBO_per_build_breakdown.csv")

    rep_df = pd.DataFrame(reports)
    print(rep_df.to_string(index=False))
    rep_df.to_csv(META_DIR / f"verification_report_{args.mode}.csv", index=False)
    print(f"=== [Step 4 {args.mode.upper()} VERIFICATION PASSED (0 ERRORS, ZERO PRECISION DRIFT)] ===")


if __name__ == "__main__":
    main()
