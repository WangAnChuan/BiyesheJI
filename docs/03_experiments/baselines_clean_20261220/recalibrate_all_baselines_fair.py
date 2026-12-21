#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero-leakage fair post-hoc threshold/calibration diagnostic across ALL 7 Phase 2 baselines.
Compares:
  1. Original val_th (PR-curve upper edge)
  2. Fixed th=0.5 (zero tuning)
  3. Validation-only logit-centered PoolAP (logit(p) - logit(val_th))
Run on CPU directly against /root/autodl-tmp/baselines_clean_20261220/results/.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import average_precision_score, f1_score

RES_DIR = Path("/root/autodl-tmp/baselines_clean_20261220/results")
PHASE2 = [
    "dl_tm_v3_bounded_3ch_27d",
    "dl_cnn_bilstm_3ch_27d",
    "dl_pyronet2d_3ch_27d",
    "dl_resnet18_3ch_27d",
    "dl_analyserpyropp_3ch_27d",
    "dl_mfn_mamba_3ch_27d",
    "dl_res_rcnn_3ch_imgonly",
]


def main():
    rows = []
    for proto, folds in [("S3", range(1, 11)), ("S3b", range(1, 11)), ("S4", range(5, 11)), ("S4b", range(5, 11))]:
        for m in PHASE2:
            ys, prs, lcs, pb_raw, pb_05, aps = [], [], [], [], [], []
            for f in folds:
                d = json.loads((RES_DIR / f"{m}_{proto}_{f}.json").read_text())
                if d["pr_auc"] is not None:
                    aps.append(d["pr_auc"])
                p = pd.read_csv(RES_DIR / f"{m}_{proto}_{f}_predictions.csv")
                pr = np.clip(p["probability"].values, 1e-6, 1.0 - 1e-6)
                th = float(np.clip(d["val_th"], 1e-6, 1.0 - 1e-6))
                ys.append(p["label"].astype(int).values)
                prs.append(pr)
                lcs.append(logit(pr) - logit(th))
                pb_raw.append((pr >= th).astype(int))
                pb_05.append((pr >= 0.5).astype(int))
            y = np.concatenate(ys)
            rows.append(dict(
                protocol=proto, model=m,
                mean_ap=round(float(np.mean(aps)), 2),
                raw_pool_ap=round(float(average_precision_score(y, np.concatenate(prs)) * 100.0), 2),
                valth_centered_pool_ap=round(float(average_precision_score(y, np.concatenate(lcs)) * 100.0), 2),
                raw_valth_f1=round(float(f1_score(y, np.concatenate(pb_raw))), 4),
                fixed05_f1=round(float(f1_score(y, np.concatenate(pb_05))), 4),
            ))
    df = pd.DataFrame(rows)
    out = RES_DIR.parent / "summary" / "fair_calibration_diagnostic.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"\n[SAVED] {out}")


if __name__ == "__main__":
    main()
