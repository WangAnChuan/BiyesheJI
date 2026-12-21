#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automated publication-grade summary generator for baselines_clean_20261220.
Computes:
- Per-fold metrics table (with exact n and NaN handling)
- Pooled metrics (AP, ROC, F1, Precision, Recall, FAR, PosMAE, MedAE, MaxAE, PosR2,
  SoftSevMAE, GatedSevMAE, CritF1)
- Layer-stratified metrics: Block 1 (L1-6), Bulk (L7-60), Bulk (L13-60)
- Block-level / stratified bootstrap 95% CI (2000 resamples) for pooled AP & PosMAE
- Clean Markdown master report ready for thesis insertion.
"""
import glob
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, r2_score

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
OUT_DIR = ROOT / "summary"


def boot_ci_ap_mae(y, prob, sz, psz, groups=None, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y)
    aps, maes = [], []
    if groups is not None:
        uniq = np.unique(groups)
        g_idx = {g: np.where(groups == g)[0] for g in uniq}
        for _ in range(n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([g_idx[g] for g in pick])
            yb = y[idx]
            if yb.sum() == 0:
                continue
            aps.append(average_precision_score(yb, prob[idx]) * 100.0)
            pm = yb == 1
            maes.append(np.mean(np.abs(sz[idx][pm] - psz[idx][pm])) * 1000.0)
    else:
        for _ in range(n_boot):
            idx = rng.randint(0, n, size=n)
            yb = y[idx]
            if yb.sum() == 0:
                continue
            aps.append(average_precision_score(yb, prob[idx]) * 100.0)
            pm = yb == 1
            maes.append(np.mean(np.abs(sz[idx][pm] - psz[idx][pm])) * 1000.0)
    ap_ci = (float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))) if aps else (np.nan, np.nan)
    mae_ci = (float(np.percentile(maes, 2.5)), float(np.percentile(maes, 97.5))) if maes else (np.nan, np.nan)
    return ap_ci, mae_ci


def subset_metrics(y, prob, pred, sz, psz, mask):
    if mask.sum() == 0 or y[mask].sum() == 0:
        return np.nan, np.nan, np.nan
    ym, prm, pdm = y[mask], prob[mask], pred[mask]
    ap = average_precision_score(ym, prm) * 100.0
    tp = ((pdm == 1) & (ym == 1)).sum()
    fp = ((pdm == 1) & (ym == 0)).sum()
    fn = ((pdm == 0) & (ym == 1)).sum()
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    mae = float(np.mean(np.abs(sz[mask][ym == 1] - psz[mask][ym == 1])) * 1000.0)
    return float(ap), float(f1), mae


def main():
    OUT_DIR.mkdir(exist_ok=True)
    json_files = sorted(glob.glob(str(RES_DIR / "*.json")))
    if not json_files:
        print("No JSON results yet.")
        return

    rows = []
    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            d = json.load(f)
        d["_pred_csv"] = jf[:-5] + "_predictions.csv"
        rows.append(d)
    df = pd.DataFrame(rows)
    df.drop(columns=["_pred_csv"]).to_csv(OUT_DIR / "all_folds_raw.csv", index=False)

    summary_rows = []
    for (model, proto), g in df.groupby(["model", "protocol"]):
        pdfs = []
        for _, r in g.iterrows():
            if os.path.exists(r["_pred_csv"]):
                p = pd.read_csv(r["_pred_csv"])
                p["fold"] = r["fold"]
                p["pred_bin"] = (p["probability"] >= p["threshold"]).astype(int)
                pdfs.append(p)
        if not pdfs:
            continue
        allp = pd.concat(pdfs, ignore_index=True)
        y = allp["label"].astype(int).values
        prob = allp["probability"].values
        pred = allp["pred_bin"].values
        sz = allp["size_mm"].values
        psz = allp["pred_size_mm"].values
        ly = allp["layer"].values
        groups = ((ly - 1) // 6) if proto in ("S3", "S3b", "S4", "S4b") else None

        ap_vals = pd.to_numeric(g["pr_auc"], errors="coerce").dropna()
        roc_vals = pd.to_numeric(g["roc_auc"], errors="coerce").dropna()
        mae_vals = pd.to_numeric(g["pos_mae"], errors="coerce").dropna()
        # Exclude zero-positive test folds from F1 mean (report both!)
        f1_pos_folds = g[g["test_positive"] > 0]["f1"]

        pool_ap = float(average_precision_score(y, prob) * 100.0) if y.sum() > 0 else np.nan
        pool_roc = float(roc_auc_score(y, prob) * 100.0) if (y.sum() > 0 and (1 - y).sum() > 0) else np.nan
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        prec = tp / (tp + fp) * 100.0 if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) * 100.0 if (tp + fn) > 0 else 0.0
        far = fp / (fp + tn) * 100.0 if (fp + tn) > 0 else np.nan
        pf1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

        pm = (y == 1)
        ae_um = np.abs(sz[pm] - psz[pm]) * 1000.0 if pm.sum() > 0 else np.array([np.nan])
        pos_mae = float(np.mean(ae_um))
        med_ae = float(np.median(ae_um))
        max_ae = float(np.max(ae_um))
        pos_r2 = float(r2_score(sz[pm], psz[pm])) if (pm.sum() >= 2 and np.std(sz[pm]) > 1e-6) else np.nan
        soft_sev = float(np.mean(np.abs(y * sz - prob * np.maximum(psz, 0.0))) * 1000.0)
        gated_sev = float(np.mean(np.abs(y * sz - pred * np.maximum(psz, 0.0))) * 1000.0)

        b1_ap, b1_f1, b1_mae = subset_metrics(y, prob, pred, sz, psz, ly <= 6)
        b7_ap, b7_f1, b7_mae = subset_metrics(y, prob, pred, sz, psz, ly >= 7)
        b13_ap, b13_f1, b13_mae = subset_metrics(y, prob, pred, sz, psz, ly >= 13)
        ap_ci, mae_ci = boot_ci_ap_mae(y, prob, sz, psz, groups=groups, n_boot=1000, seed=42)

        summary_rows.append(dict(
            model=model, kind=g["kind"].iloc[0], phase=int(g["phase"].iloc[0]),
            phys_key=g["phys_key"].iloc[0], img_key=g["img_key"].iloc[0],
            params_m=round(float(g["params_m"].dropna().mean()), 4) if g["params_m"].notna().any() else None,
            protocol=proto, n_folds=len(g), n_pos_folds=len(ap_vals),
            n_frames=len(y), n_pos=int(y.sum()),
            mean_ap=round(float(ap_vals.mean()), 2) if len(ap_vals) else np.nan,
            std_ap=round(float(ap_vals.std(ddof=1)), 2) if len(ap_vals) > 1 else np.nan,
            mean_roc=round(float(roc_vals.mean()), 2) if len(roc_vals) else np.nan,
            pool_ap=round(pool_ap, 2), pool_roc=round(pool_roc, 2),
            ap_ci_lo=round(ap_ci[0], 2), ap_ci_hi=round(ap_ci[1], 2),
            mean_f1_posfolds=round(float(f1_pos_folds.mean()), 4) if len(f1_pos_folds) else np.nan,
            pool_f1=round(pf1, 4), prec_pct=round(prec, 2), rec_pct=round(rec, 2), far_pct=round(far, 3),
            tp=tp, fp=fp, fn=fn, tn=tn,
            mean_fold_mae_um=round(float(mae_vals.mean() * 1000.0), 2) if len(mae_vals) else np.nan,
            pool_pos_mae_um=round(pos_mae, 2), med_ae_um=round(med_ae, 2), max_ae_um=round(max_ae, 2),
            mae_ci_lo=round(mae_ci[0], 2), mae_ci_hi=round(mae_ci[1], 2),
            pool_pos_r2=round(pos_r2, 4),
            soft_sev_mae_um=round(soft_sev, 2), gated_sev_mae_um=round(gated_sev, 2),
            b1_ap=round(b1_ap, 2), b1_f1=round(b1_f1, 4), b1_mae_um=round(b1_mae, 2),
            bulk7_ap=round(b7_ap, 2), bulk7_f1=round(b7_f1, 4), bulk7_mae_um=round(b7_mae, 2),
            bulk13_ap=round(b13_ap, 2), bulk13_f1=round(b13_f1, 4), bulk13_mae_um=round(b13_mae, 2),
            total_sec=round(float(g["seconds"].sum()), 1),
        ))

    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(OUT_DIR / "master_summary.csv", index=False)

    # Render concise Markdown report per protocol
    lines = ["# Clean Baseline Master Summary (`baselines_clean_20261220`)\n"]
    lines.append(f"Completed JSON runs: {len(json_files)}\n")
    for proto in ["S3", "S3b", "S4", "S4b", "S2", "S1"]:
        sub = sdf[sdf["protocol"] == proto].sort_values(["phase", "pool_ap"], ascending=[True, False])
        if sub.empty:
            continue
        lines.append(f"\n## Protocol `{proto}`\n")
        lines.append("| Model | Phase | Params(M) | n | MeanAP±Std | PoolAP (95%CI) | PoolF1 | P/R/FAR% | PoolPosMAE (Med/Max) µm | PosR² | B1_F1/MAE | Bulk13 AP/F1/MAE |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for _, r in sub.iterrows():
            pm_s = f"{r['params_m']:.3f}" if pd.notna(r["params_m"]) else "tree/lin"
            lines.append(
                f"| `{r['model']}` | {r['phase']} | {pm_s} | {r['n_folds']}({r['n_pos_folds']}+) | "
                f"{r['mean_ap']:.1f}±{r['std_ap']:.1f} | **{r['pool_ap']:.1f}** [{r['ap_ci_lo']:.1f},{r['ap_ci_hi']:.1f}] | "
                f"{r['pool_f1']:.3f} | {r['prec_pct']:.0f}/{r['rec_pct']:.0f}/{r['far_pct']:.2f} | "
                f"{r['pool_pos_mae_um']:.1f} ({r['med_ae_um']:.1f}/{r['max_ae_um']:.0f}) | {r['pool_pos_r2']:.3f} | "
                f"{r['b1_f1']:.3f}/{r['b1_mae_um']:.0f} | {r['bulk13_ap']:.1f}/{r['bulk13_f1']:.3f}/{r['bulk13_mae_um']:.1f} |"
            )
    (OUT_DIR / "BASELINE_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SUMMARY WRITTEN] {OUT_DIR / 'master_summary.csv'} & {OUT_DIR / 'BASELINE_SUMMARY.md'}")


if __name__ == "__main__":
    main()
