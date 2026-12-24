#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aalto LPBF OT+PB Zero-Leakage Tabular Baselines (CPU)
Protocols:
  - A1: Random Stratified 5-Fold CV (optimistic reference)
  - A2: Contiguous Layer-Block 10-Fold CV (cross-layer generalization)
  - A3: Leave-One-Build-Out 3-Fold CV (cross-build generalization)
Feature sets:
  - 3d  : [ot_mean, ot_std, ot_max]
  - 19d : coordinate-free OT thermal-field descriptors
  - 27d : 19D OT + 8D PB multimodal descriptors
Models: LR, RF, HGB, XGB, LGB, CatBoost
Zero leakage: train-only scaling, val-only midpoint threshold (val_th_mid) & val-only logit centering (ThCtrAP).
"""

import os, time, json, warnings
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_recall_curve, mean_absolute_error
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor

warnings.filterwarnings("ignore")

ROOT = "/root/autodl-tmp/aalto_lpbf_benchmark"
TAB_CSV = os.path.join(ROOT, "aalto_tabular_27d.csv")
OUT_DIR = os.path.join(ROOT, "tabular_results")
os.makedirs(OUT_DIR, exist_ok=True)


def select_val_th_midpoint(y_val, p_val):
    if np.sum(y_val == 1) == 0:
        return 0.5, 0.5
    prec, rec, th = precision_recall_curve(y_val, p_val)
    if len(th) == 0:
        return 0.5, 0.5
    f1s = 2.0 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    bi = int(np.nanargmax(f1s))
    th_raw = float(np.clip(th[bi], 0.05, 0.95))
    below = p_val[p_val < th[bi]]
    if len(below) > 0:
        neg_edge = float(np.clip(np.max(below), 1e-4, 1.0 - 1e-4))
        pos_edge = float(np.clip(th[bi], 1e-4, 1.0 - 1e-4))
        th_mid = float(np.clip(expit(0.5 * (logit(pos_edge) + logit(neg_edge))), 0.05, 0.95))
    else:
        th_mid = th_raw
    return th_mid, th_raw


def build_aalto_splits(df):
    y = df["y"].values
    blk = df["block_id"].values
    bld = df["build_idx"].values
    tasks = []

    # A1: Random Stratified 5-Fold CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fi, (tr_val, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=100 + fi)
        tr_sub, va_sub = next(sss.split(np.zeros(len(tr_val)), y[tr_val]))
        tasks.append(("A1_Random5F", fi, tr_val[tr_sub], tr_val[va_sub], te))

    # A2: Contiguous Layer-Block 10-Fold CV
    for k in range(10):
        te = np.where(blk == k)[0]
        # Pick next block with >=1 positive as val
        va_blk = (k + 1) % 10
        while np.sum(y[blk == va_blk]) == 0:
            va_blk = (va_blk + 1) % 10
        va = np.where(blk == va_blk)[0]
        tr = np.where((blk != k) & (blk != va_blk))[0]
        tasks.append(("A2_Block10F", k, tr, va, te))

    # A3: Leave-One-Build-Out (LOBO, 3 folds)
    for b in range(3):
        te = np.where(bld == b)[0]
        rem_blks = sorted(list(set(blk[bld != b])))
        # Pick the last contiguous block from remaining builds that has >=1 pos and >=1 neg
        va_blk = None
        for cand in reversed(rem_blks):
            yc = y[blk == cand]
            if np.sum(yc == 1) >= 5 and np.sum(yc == 0) >= 5:
                va_blk = cand
                break
        if va_blk is None:
            va_blk = rem_blks[-1]
        va = np.where(blk == va_blk)[0]
        tr = np.where((bld != b) & (blk != va_blk))[0]
        tasks.append(("A3_LOBO3F", b, tr, va, te))

    return tasks


def main():
    t0 = time.time()
    df = pd.read_csv(TAB_CSV)
    feat_cols = [c for c in df.columns if c.startswith("ot_") or c.startswith("pb_")]
    assert len(feat_cols) == 27, f"Expected 27 features, got {len(feat_cols)}"

    X_all = df[feat_cols].values.astype(np.float32)
    y_all = df["y"].values.astype(np.int64)
    sev_all = df["y_sev"].values.astype(np.float32)

    tasks = build_aalto_splits(df)

    # Save split audit table
    audit_rows = []
    for proto, fold, tr, va, te in tasks:
        assert len(set(tr) & set(te)) == 0 and len(set(va) & set(te)) == 0 and len(set(tr) & set(va)) == 0
        bld_overlap = len(set(df["build_idx"].values[tr]) & set(df["build_idx"].values[te]))
        blk_overlap = len(set(df["block_id"].values[tr]) & set(df["block_id"].values[te]))
        audit_rows.append({
            "protocol": proto, "fold": fold,
            "n_tr": len(tr), "pos_tr": int(y_all[tr].sum()),
            "n_va": len(va), "pos_va": int(y_all[va].sum()),
            "n_te": len(te), "pos_te": int(y_all[te].sum()),
            "build_overlap_tr_te": bld_overlap,
            "block_overlap_tr_te": blk_overlap,
        })
    pd.DataFrame(audit_rows).to_csv(os.path.join(ROOT, "split_audit_aalto.csv"), index=False)

    feat_sets = {"3d": slice(0, 3), "19d": slice(0, 19), "27d": slice(0, 27)}
    clf_specs = {
        "LR": lambda: LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=42),
        "RF": lambda: RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=2),
        "HGB": lambda: HistGradientBoostingClassifier(max_iter=200, random_state=42),
        "XGB": lambda: xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=42, n_jobs=2),
        "LGB": lambda: lgb.LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, class_weight="balanced", random_state=42, verbose=-1, n_jobs=2),
        "CatBoost": lambda: CatBoostClassifier(iterations=200, depth=5, learning_rate=0.05, auto_class_weights="Balanced", random_seed=42, verbose=0, thread_count=2),
    }
    reg_specs = {
        "LR": lambda: Ridge(alpha=1.0),
        "RF": lambda: RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=2),
        "HGB": lambda: HistGradientBoostingRegressor(max_iter=200, random_state=42),
        "XGB": lambda: xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=2),
        "LGB": lambda: lgb.LGBMRegressor(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=2),
        "CatBoost": lambda: CatBoostRegressor(iterations=200, depth=5, learning_rate=0.05, random_seed=42, verbose=0, thread_count=2),
    }

    summary_rows = []
    for fs_name, sl in feat_sets.items():
        for mname in clf_specs:
            by_proto = {}
            for proto, fold, tr, va, te in tasks:
                sc = StandardScaler()
                X_tr = np.clip(sc.fit_transform(X_all[tr, sl]), -6.0, 6.0)
                X_va = np.clip(sc.transform(X_all[va, sl]), -6.0, 6.0)
                X_te = np.clip(sc.transform(X_all[te, sl]), -6.0, 6.0)

                clf = clf_specs[mname]()
                clf.fit(X_tr, y_all[tr])
                p_va = np.clip(clf.predict_proba(X_va)[:, 1], 1e-6, 1.0 - 1e-6)
                p_te = np.clip(clf.predict_proba(X_te)[:, 1], 1e-6, 1.0 - 1e-6)
                th_mid, th_raw = select_val_th_midpoint(y_all[va], p_va)

                # Conditional severity regressor on positive train frames only (Two-Part Hurdle)
                pos_tr = y_all[tr] == 1
                reg = reg_specs[mname]()
                reg.fit(X_tr[pos_tr], sev_all[tr][pos_tr])
                sev_pred = np.clip(reg.predict(X_te), 0.004, 0.35)

                by_proto.setdefault(proto, []).append({
                    "y_true": y_all[te], "p_te": p_te,
                    "th_mid": th_mid, "th_raw": th_raw,
                    "sev_true": sev_all[te], "sev_pred": sev_pred,
                    "fold_ap": average_precision_score(y_all[te], p_te) * 100 if y_all[te].sum() > 0 else np.nan,
                })

            for proto, items in by_proto.items():
                yt = np.concatenate([x["y_true"] for x in items])
                pt = np.concatenate([x["p_te"] for x in items])
                st = np.concatenate([x["sev_true"] for x in items])
                sp = np.concatenate([x["sev_pred"] for x in items])
                ctr_scores = np.concatenate([logit(x["p_te"]) - logit(np.clip(x["th_mid"], 1e-4, 1 - 1e-4)) for x in items])
                pred_mid = np.concatenate([(x["p_te"] >= x["th_mid"]).astype(int) for x in items])
                pred_05 = (pt >= 0.5).astype(int)

                pool_ap = average_precision_score(yt, pt) * 100
                ctr_ap = average_precision_score(yt, ctr_scores) * 100
                mean_ap = float(np.nanmean([x["fold_ap"] for x in items]))
                roc = roc_auc_score(yt, pt) * 100
                f1_mid = f1_score(yt, pred_mid, zero_division=0)
                f1_05 = f1_score(yt, pred_05, zero_division=0)
                pos = yt == 1
                pos_mae = float(mean_absolute_error(st[pos], sp[pos])) * 1000.0  # in milli-units (0..1000)

                summary_rows.append({
                    "Protocol": proto, "Features": fs_name, "Model": f"tab_{mname.lower()}_{fs_name}",
                    "MeanAP": round(mean_ap, 2), "PoolAP": round(pool_ap, 2), "ThCtrAP": round(ctr_ap, 2),
                    "ROC_AUC": round(roc, 2), "F1_mid": round(f1_mid, 4), "F1_05": round(f1_05, 4),
                    "PosMAE_milli": round(pos_mae, 2),
                })

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(os.path.join(OUT_DIR, "aalto_tabular_summary.csv"), index=False)

    md = [f"# Aalto LPBF OT+PB Zero-Leakage Tabular Baselines ({time.time()-t0:.1f}s)\n"]
    for proto in ["A1_Random5F", "A2_Block10F", "A3_LOBO3F"]:
        md.append(f"\n## Protocol `{proto}`\n")
        sub = res_df[res_df["Protocol"] == proto].sort_values("PoolAP", ascending=False)
        md.append(sub.to_markdown(index=False))
    out_md = os.path.join(OUT_DIR, "AALTO_TABULAR_SUMMARY.md")
    with open(out_md, "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
