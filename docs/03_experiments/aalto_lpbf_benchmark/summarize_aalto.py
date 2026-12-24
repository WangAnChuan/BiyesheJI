#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarize Aalto LPBF Deep Learning + Tabular Benchmark Results."""

import glob, json, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, mean_absolute_error

ROOT = Path("/root/autodl-tmp/aalto_lpbf_benchmark")
RES_DIR = ROOT / "deep_results"
SUM_DIR = ROOT / "summary"
SUM_DIR.mkdir(parents=True, exist_ok=True)


def main():
    files = sorted(glob.glob(str(RES_DIR / "*.json")))
    if not files:
        print("No deep result JSONs found.")
        return

    by_mp = {}
    fold_rows = []
    for f in files:
        d = json.load(open(f))
        by_mp.setdefault((d["protocol"], d["model"]), []).append(d)
        fold_rows.append({k: v for k, v in d.items() if k not in ("y_true", "y_prob", "sev_true", "sev_pred")})

    pd.DataFrame(fold_rows).to_csv(SUM_DIR / "aalto_deep_folds_raw.csv", index=False)

    rows = []
    for (proto, model), items in sorted(by_mp.items()):
        yt = np.concatenate([np.asarray(x["y_true"]) for x in items])
        pt = np.concatenate([np.clip(np.asarray(x["y_prob"]), 1e-6, 1 - 1e-6) for x in items])
        st = np.concatenate([np.asarray(x["sev_true"]) for x in items])
        sp = np.concatenate([np.asarray(x["sev_pred"]) for x in items])
        ctr = np.concatenate([
            logit(np.clip(np.asarray(x["y_prob"]), 1e-6, 1 - 1e-6)) - logit(np.clip(x["val_th_mid"], 1e-4, 1 - 1e-4))
            for x in items
        ])
        pred_mid = np.concatenate([(np.asarray(x["y_prob"]) >= x["val_th_mid"]).astype(int) for x in items])
        pred_05 = (pt >= 0.5).astype(int)

        aps = [x["pr_auc"] for x in items if x["pr_auc"] is not None]
        pos = yt == 1
        rows.append({
            "Protocol": proto, "Model": model, "Folds": len(items),
            "Params_M": items[0]["params_m"],
            "MeanAP": round(float(np.mean(aps)), 2),
            "PoolAP": round(float(average_precision_score(yt, pt) * 100), 2),
            "ThCtrAP": round(float(average_precision_score(yt, ctr) * 100), 2),
            "ROC_AUC": round(float(roc_auc_score(yt, pt) * 100), 2),
            "F1_mid": round(float(f1_score(yt, pred_mid, zero_division=0)), 4),
            "F1_05": round(float(f1_score(yt, pred_05, zero_division=0)), 4),
            "PosMAE_milli": round(float(mean_absolute_error(st[pos], sp[pos]) * 1000.0), 2),
        })

    df = pd.DataFrame(rows)
    df.to_csv(SUM_DIR / "aalto_deep_master_summary.csv", index=False)

    md = [f"# Aalto LPBF OT+PB Deep Learning Benchmark Summary ({len(files)} runs)\n"]
    for proto in ["A1_Random5F", "A2_Block10F", "A3_LOBO3F"]:
        sub = df[df["Protocol"] == proto].sort_values("PoolAP", ascending=False)
        if len(sub):
            md.append(f"\n## Protocol `{proto}`\n")
            md.append(sub.to_markdown(index=False))
    (SUM_DIR / "AALTO_DEEP_SUMMARY.md").write_text("\n".join(md) + "\n")
    print(f"[SUMMARY WRITTEN] {SUM_DIR / 'AALTO_DEEP_SUMMARY.md'}")


if __name__ == "__main__":
    main()
