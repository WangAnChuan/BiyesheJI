#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Auto-summarizer for tm_v4_sci_20261221 (ablation ladder + 3-seed stability + hardware profile).
Computes Pooled, Fold-Mean, Block 1 vs Bulk L13-60, Margin-Midpoint F1 vs Raw F1,
ValTh-Centered PoolAP, and Block Bootstrap 95% CI.
"""
import glob
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import average_precision_score, roc_auc_score, r2_score

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
OUT_DIR = ROOT / "summary"


def boot_ci(y, prob, sz, psz, groups=None, n_boot=1000, seed=42):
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
    return (
        (float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))) if aps else (np.nan, np.nan),
        (float(np.percentile(maes, 2.5)), float(np.percentile(maes, 97.5))) if maes else (np.nan, np.nan),
    )


def subset_stats(y, prob, pred, sz, psz, mask):
    if mask.sum() == 0 or y[mask].sum() == 0:
        return np.nan, np.nan, np.nan
    ym, prm, pdm = y[mask], prob[mask], pred[mask]
    ap = float(average_precision_score(ym, prm) * 100.0)
    tp = ((pdm == 1) & (ym == 1)).sum()
    fp = ((pdm == 1) & (ym == 0)).sum()
    fn = ((pdm == 0) & (ym == 1)).sum()
    f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    mae = float(np.mean(np.abs(sz[mask][ym == 1] - psz[mask][ym == 1])) * 1000.0)
    return ap, f1, mae


def main():
    OUT_DIR.mkdir(exist_ok=True)
    jfiles = sorted(glob.glob(str(RES_DIR / "*.json")))
    if not jfiles:
        print("No JSONs yet.")
        return
    rows = []
    for jf in jfiles:
        d = json.load(open(jf, "r", encoding="utf-8"))
        d["_pred"] = jf[:-5] + "_predictions.csv"
        rows.append(d)
    df = pd.DataFrame(rows)
    df.drop(columns=["_pred"]).to_csv(OUT_DIR / "v4_all_folds_raw.csv", index=False)

    sum_rows = []
    for (model, soff, proto), g in df.groupby(["model", "seed_offset", "protocol"]):
        pdfs = []
        for _, r in g.iterrows():
            if os.path.exists(r["_pred"]):
                p = pd.read_csv(r["_pred"])
                p["fold"] = r["fold"]
                pdfs.append(p)
        if not pdfs:
            continue
        allp = pd.concat(pdfs, ignore_index=True)
        y = allp["label"].astype(int).values
        pr = np.clip(allp["probability"].values, 1e-6, 1.0 - 1e-6)
        th_mid = np.clip(allp["threshold"].values, 1e-6, 1.0 - 1e-6)
        th_raw = np.clip(allp["threshold_raw"].values, 1e-6, 1.0 - 1e-6)
        pred_mid = (pr >= th_mid).astype(int)
        pred_raw = (pr >= th_raw).astype(int)
        pred_05 = (pr >= 0.5).astype(int)
        lc = logit(pr) - logit(th_mid)
        sz = allp["size_mm"].values
        psz = allp["pred_size_mm"].values
        ly = allp["layer"].values
        groups = ((ly - 1) // 6) if proto in ("S3", "S3b", "S4", "S4b") else None

        ap_vals = pd.to_numeric(g["pr_auc"], errors="coerce").dropna()
        pool_ap = float(average_precision_score(y, pr) * 100.0) if y.sum() > 0 else np.nan
        ctr_ap = float(average_precision_score(y, lc) * 100.0) if y.sum() > 0 else np.nan
        pool_roc = float(roc_auc_score(y, pr) * 100.0) if (y.sum() > 0 and (1 - y).sum() > 0) else np.nan

        def f1_stats(pb):
            tp = int(((pb == 1) & (y == 1)).sum())
            fp = int(((pb == 1) & (y == 0)).sum())
            fn = int(((pb == 0) & (y == 1)).sum())
            tn = int(((pb == 0) & (y == 0)).sum())
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            far = fp / (fp + tn) * 100.0 if (fp + tn) > 0 else np.nan
            prec = tp / (tp + fp) * 100.0 if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) * 100.0 if (tp + fn) > 0 else 0.0
            return f1, prec, rec, far

        f1_m, p_m, r_m, far_m = f1_stats(pred_mid)
        f1_r, _, _, _ = f1_stats(pred_raw)
        f1_05, _, _, _ = f1_stats(pred_05)

        pm = (y == 1)
        ae = np.abs(sz[pm] - psz[pm]) * 1000.0 if pm.sum() > 0 else np.array([np.nan])
        pos_mae = float(np.mean(ae))
        med_ae = float(np.median(ae))
        max_ae = float(np.max(ae))
        pos_r2 = float(r2_score(sz[pm], psz[pm])) if (pm.sum() >= 2 and np.std(sz[pm]) > 1e-6) else np.nan

        b1_ap, b1_f1, b1_mae = subset_stats(y, pr, pred_mid, sz, psz, ly <= 6)
        b13_ap, b13_f1, b13_mae = subset_stats(y, pr, pred_mid, sz, psz, ly >= 13)
        ap_ci, mae_ci = boot_ci(y, pr, sz, psz, groups=groups, n_boot=1000, seed=42)

        sum_rows.append(dict(
            model=model, seed_offset=int(soff), protocol=proto,
            params_m=round(float(g["params_m"].mean()), 4),
            n_folds=len(g), n_pos_folds=len(ap_vals),
            mean_ap=round(float(ap_vals.mean()), 2) if len(ap_vals) else np.nan,
            std_ap=round(float(ap_vals.std(ddof=1)), 2) if len(ap_vals) > 1 else np.nan,
            pool_ap=round(pool_ap, 2), thctr_pool_ap=round(ctr_ap, 2),
            ap_ci_lo=round(ap_ci[0], 2), ap_ci_hi=round(ap_ci[1], 2),
            pool_roc=round(pool_roc, 2),
            pool_f1_mid=round(f1_m, 4), pool_f1_raw=round(f1_r, 4), pool_f1_05=round(f1_05, 4),
            prec_pct=round(p_m, 2), rec_pct=round(r_m, 2), far_pct=round(far_m, 3),
            pool_pos_mae_um=round(pos_mae, 2), med_ae_um=round(med_ae, 2), max_ae_um=round(max_ae, 2),
            mae_ci_lo=round(mae_ci[0], 2), mae_ci_hi=round(mae_ci[1], 2),
            pool_pos_r2=round(pos_r2, 4),
            b1_f1=round(b1_f1, 4), b1_mae_um=round(b1_mae, 2),
            bulk13_ap=round(b13_ap, 2), bulk13_f1=round(b13_f1, 4), bulk13_mae_um=round(b13_mae, 2),
        ))

    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(OUT_DIR / "v4_master_summary.csv", index=False)

    # Render Markdown
    lines = ["# Thermal-Mamba V4 SCI Suite Summary (`tm_v4_sci_20261221`)\n"]
    lines.append(f"Completed JSON runs: {len(jfiles)}\n")
    s0 = sdf[sdf["seed_offset"] == 0]
    for proto in ["S3", "S3b", "S4", "S4b", "S2"]:
        sub = s0[s0["protocol"] == proto].sort_values("pool_pos_mae_um")
        if sub.empty:
            continue
        lines.append(f"\n## Ablation Ladder — Protocol `{proto}` (seed_offset=0)\n")
        lines.append("| Model | Params | MeanAP±Std | PoolAP | ThCtrAP | F1(mid) / F1(raw) / F1(0.5) | PosMAE (Med/Max) µm | B1_MAE | Bk13 AP/F1/MAE |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for _, r in sub.iterrows():
            lines.append(
                f"| `{r['model']}` | {r['params_m']:.3f} | {r['mean_ap']:.1f}±{r['std_ap']:.1f} | "
                f"**{r['pool_ap']:.1f}** | {r['thctr_pool_ap']:.1f} | "
                f"**{r['pool_f1_mid']:.3f}** / {r['pool_f1_raw']:.3f} / {r['pool_f1_05']:.3f} | "
                f"**{r['pool_pos_mae_um']:.1f}** ({r['med_ae_um']:.1f}/{r['max_ae_um']:.0f}) | "
                f"{r['b1_mae_um']:.0f} | {r['bulk13_ap']:.1f}/{r['bulk13_f1']:.3f}/{r['bulk13_mae_um']:.1f} |"
            )

    # Multi-seed stability summary (combining seed_offset 0, 1000, 2000)
    ms_sub = sdf[sdf["protocol"].isin(["S3", "S4", "S4b"])]
    ms_counts = ms_sub.groupby(["model", "protocol"])["seed_offset"].nunique()
    multi_keys = ms_counts[ms_counts >= 2].index.tolist()
    if multi_keys:
        lines.append("\n## Multi-Seed Stability Summary\n")
        lines.append("| Model | Protocol | Seeds | PoolAP (Mean±Std) | ThCtrAP (Mean±Std) | F1_mid (Mean±Std) | PosMAE µm (Mean±Std) | Bk13MAE µm (Mean±Std) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m, p in multi_keys:
            g = ms_sub[(ms_sub["model"] == m) & (ms_sub["protocol"] == p)]
            lines.append(
                f"| `{m}` | {p} | {len(g)} | "
                f"{g['pool_ap'].mean():.2f}±{g['pool_ap'].std(ddof=1):.2f} | "
                f"{g['thctr_pool_ap'].mean():.2f}±{g['thctr_pool_ap'].std(ddof=1):.2f} | "
                f"{g['pool_f1_mid'].mean():.4f}±{g['pool_f1_mid'].std(ddof=1):.4f} | "
                f"{g['pool_pos_mae_um'].mean():.1f}±{g['pool_pos_mae_um'].std(ddof=1):.1f} | "
                f"{g['bulk13_mae_um'].mean():.1f}±{g['bulk13_mae_um'].std(ddof=1):.1f} |"
            )

    hw_csv = RES_DIR / "hardware_efficiency_profile.csv"
    if hw_csv.exists():
        hw = pd.read_csv(hw_csv)
        lines.append("\n## Hardware Efficiency & Real-Time Deployment Profile (RTX 3090)\n")
        lines.append(hw.to_markdown(index=False))

    (OUT_DIR / "V4_SCI_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SUMMARY WRITTEN] {OUT_DIR / 'v4_master_summary.csv'} & {OUT_DIR / 'V4_SCI_SUMMARY.md'}")


if __name__ == "__main__":
    main()
