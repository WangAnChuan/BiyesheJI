#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 2 of Audited Experiment Re-execution (2026-12-25):
Runs ALL CPU Tabular Baselines across MSU DED, Aalto LPBF, and MeltPoolNet on 112-core server CPU,
producing 100% full-precision (float64) validation & test per-sample prediction CSVs (with primary IDs),
complete per-fold JSON logs, Frame-44 annotation sensitivity audit, Fold-8 false-alarm audit, and
zero-duplicate ConditionGroup / PaperID / Material GroupKFold evaluations on MeltPoolNet.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.special import expit, logit
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

from step1_freeze_and_build_caches import (
    AALTO_TAB_SRC,
    CACHE_DIR,
    META_DIR,
    MP_DIR,
    SUITE_ROOT,
    assemble_split_isolated_features,
)

warnings.filterwarnings("ignore")


# =============================================================================
# Shared Unified Threshold & Metric Functions (Full Float64 Precision)
# =============================================================================
def select_val_thresholds_unified(y_val: np.ndarray, p_val: np.ndarray) -> tuple[float, float]:
    """
    Strictly validation-only threshold selection returning (val_th_mid, val_th_raw)
    in full float64 precision.
    """
    yv = np.asarray(y_val, dtype=int)
    pv = np.clip(np.asarray(p_val, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if np.sum(yv == 1) == 0:
        return 0.5, 0.5
    prec, rec, th = precision_recall_curve(yv, pv)
    if len(th) == 0:
        return 0.5, 0.5
    f1s = 2.0 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    bi = int(np.nanargmax(f1s))
    th_raw = float(np.clip(th[bi], 0.05, 0.95))
    below = pv[pv < th[bi]]
    if len(below) > 0:
        neg_edge = float(np.clip(np.max(below), 1e-4, 1.0 - 1e-4))
        pos_edge = float(np.clip(th[bi], 1e-4, 1.0 - 1e-4))
        th_mid = float(np.clip(expit(0.5 * (logit(pos_edge) + logit(neg_edge))), 0.05, 0.95))
    else:
        th_mid = th_raw
    return th_mid, th_raw


def evaluate_binary_and_reg(
    y_true: np.ndarray,
    size_true: np.ndarray,
    y_prob: np.ndarray,
    size_pred: np.ndarray,
    th_mid: float,
    th_raw: float,
    scale_to_unit: float = 1000.0,
) -> dict:
    """Computes full-precision detection + positive-only sizing + false-alarm metrics."""
    yt = np.asarray(y_true, dtype=int)
    st = np.asarray(size_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    sp = np.asarray(size_pred, dtype=np.float64)

    n_pos = int(np.sum(yt == 1))
    ap = float(average_precision_score(yt, yp) * 100.0) if n_pos > 0 else None
    roc = float(roc_auc_score(yt, yp) * 100.0) if (0 < n_pos < len(yt)) else None

    out = {
        "n_samples": int(len(yt)),
        "n_pos": n_pos,
        "pr_auc": ap,
        "roc_auc": roc,
        "val_th_mid": float(th_mid),
        "val_th_raw": float(th_raw),
    }

    for tag, th in [("mid", th_mid), ("raw", th_raw), ("05", 0.5)]:
        pred = (yp >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
        far = float(fp / (tn + fp) * 100.0) if (tn + fp) > 0 else None
        out[f"f1_{tag}"] = float(f1_score(yt, pred, zero_division=0))
        out[f"prec_{tag}_pct"] = float(precision_score(yt, pred, zero_division=0) * 100.0)
        out[f"rec_{tag}_pct"] = float(recall_score(yt, pred, zero_division=0) * 100.0)
        out[f"far_{tag}_pct"] = far
        out[f"tp_{tag}"] = int(tp)
        out[f"fp_{tag}"] = int(fp)
        out[f"fn_{tag}"] = int(fn)
        out[f"tn_{tag}"] = int(tn)

    if n_pos > 0:
        ae = np.abs(st[yt == 1] - sp[yt == 1]) * scale_to_unit
        out["pos_mae_unit"] = float(np.mean(ae))
        out["pos_medae_unit"] = float(np.median(ae))
        out["pos_maxae_unit"] = float(np.max(ae))
    else:
        out["pos_mae_unit"] = None
        out["pos_medae_unit"] = None
        out["pos_maxae_unit"] = None
    return out


def make_tabular_pair(mname: str, seed: int = 42):
    clfs = {
        "lr": lambda: LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=seed),
        "rf": lambda: RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=1),
        "hgb": lambda: HistGradientBoostingClassifier(max_iter=200, random_state=seed),
        "xgb": lambda: xgb.XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", random_state=seed, n_jobs=1
        ),
        "lgb": lambda: lgb.LGBMClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05, class_weight="balanced",
            random_state=seed, verbose=-1, n_jobs=1
        ),
        "cat": lambda: CatBoostClassifier(
            iterations=200, depth=5, learning_rate=0.05, auto_class_weights="Balanced",
            random_seed=seed, verbose=0, thread_count=1, allow_writing_files=False
        ),
    }
    regs = {
        "lr": lambda: Ridge(alpha=1.0),
        "rf": lambda: RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1),
        "hgb": lambda: HistGradientBoostingRegressor(max_iter=200, random_state=seed),
        "xgb": lambda: xgb.XGBRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, random_state=seed, n_jobs=1
        ),
        "lgb": lambda: lgb.LGBMRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.05, random_state=seed, verbose=-1, n_jobs=1
        ),
        "cat": lambda: CatBoostRegressor(
            iterations=200, depth=5, learning_rate=0.05, random_seed=seed,
            verbose=0, thread_count=1, allow_writing_files=False
        ),
    }
    return clfs[mname](), regs[mname]()


def fit_scale_train_only(X_raw: np.ndarray, tr: np.ndarray, va: np.ndarray, te: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(X_raw[tr], axis=0, keepdims=True)
    sd = np.std(X_raw[tr], axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    X_tr = np.clip(np.nan_to_num((X_raw[tr] - mu) / sd), -6.0, 6.0).astype(np.float64)
    X_va = np.clip(np.nan_to_num((X_raw[va] - mu) / sd), -6.0, 6.0).astype(np.float64)
    X_te = np.clip(np.nan_to_num((X_raw[te] - mu) / sd), -6.0, 6.0).astype(np.float64)
    return X_tr, X_va, X_te


# =============================================================================
# PART 1: MSU Ti-6Al-4V DED Audited Tabular Suite + Frame 44 Sensitivity
# =============================================================================
def _msu_worker(job: tuple) -> dict:
    mname, feat_key, proto, fold, seed, tr, va, te, X_raw, y_all, sz_all, frames, layers, out_base, save_files = job
    model_id = f"tab_{mname}_{feat_key}"
    tag = f"{model_id}_{proto}_{fold}"
    if save_files:
        f_json = out_base / "folds" / f"{tag}.json"
        te_csv = out_base / "predictions" / f"{tag}_test.csv"
        va_csv = out_base / "predictions" / f"{tag}_val.csv"
        if f_json.exists() and te_csv.exists() and va_csv.exists():
            try:
                res = json.loads(f_json.read_text(encoding="utf-8"))
                df_te = pd.read_csv(te_csv, float_precision="round_trip")
                if len(df_te) == len(te):
                    res["_te_idx"] = te
                    res["_p_te"] = df_te["y_prob"].values.astype(np.float64)
                    res["_s_te"] = df_te["pred_size_mm"].values.astype(np.float64)
                    return res
            except Exception:
                pass
    t0 = time.time()
    X_tr, X_va, X_te = fit_scale_train_only(X_raw, tr, va, te)
    clf, reg = make_tabular_pair(mname, seed=seed)
    clf.fit(X_tr, y_all[tr].astype(int))
    p_va = np.clip(clf.predict_proba(X_va)[:, 1].astype(np.float64), 1e-7, 1.0 - 1e-7)
    p_te = np.clip(clf.predict_proba(X_te)[:, 1].astype(np.float64), 1e-7, 1.0 - 1e-7)
    th_mid, th_raw = select_val_thresholds_unified(y_all[va], p_va)

    pos_tr = y_all[tr] == 1
    reg.fit(X_tr[pos_tr], sz_all[tr][pos_tr].astype(np.float64))
    s_va = np.clip(reg.predict(X_va).astype(np.float64), 0.02, 1.20)
    s_te = np.clip(reg.predict(X_te).astype(np.float64), 0.02, 1.20)

    res = evaluate_binary_and_reg(y_all[te], sz_all[te], p_te, s_te, th_mid, th_raw, scale_to_unit=1000.0)
    model_id = f"tab_{mname}_{feat_key}"
    tag = f"{model_id}_{proto}_{fold}"
    res.update({
        "model": model_id,
        "learner": mname,
        "features": feat_key,
        "contains_coordinates": bool(feat_key == "jim21_coord_ref"),
        "protocol": proto,
        "fold": int(fold),
        "seed": int(seed),
        "seconds": round(time.time() - t0, 3),
    })

    if save_files:
        p_dir = out_base / "predictions"
        f_dir = out_base / "folds"
        pd.DataFrame({
            "sample_idx": va, "frame": frames[va], "layer": layers[va],
            "y_true": y_all[va].astype(int), "size_true_mm": sz_all[va],
            "y_prob": p_va, "pred_size_mm": s_va,
            "val_th_mid": th_mid, "val_th_raw": th_raw,
        }).to_csv(p_dir / f"{tag}_val.csv", index=False)

        pd.DataFrame({
            "sample_idx": te, "frame": frames[te], "layer": layers[te],
            "y_true": y_all[te].astype(int), "size_true_mm": sz_all[te],
            "y_prob": p_te, "pred_size_mm": s_te,
            "val_th_mid": th_mid, "val_th_raw": th_raw,
        }).to_csv(p_dir / f"{tag}_test.csv", index=False)

        (f_dir / f"{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["_te_idx"] = te
    res["_p_te"] = p_te
    res["_s_te"] = s_te
    return res


def summarize_pooled_runs(records: list[dict], y_all: np.ndarray, sz_all: np.ndarray, scale_to_unit: float = 1000.0) -> pd.DataFrame:
    df_r = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in records])
    grouped = {}
    for r in records:
        grouped.setdefault((r["model"], r["features"], r["contains_coordinates"], r["protocol"]), []).append(r)

    sum_rows = []
    for (model_id, feat_key, has_coord, proto), items in sorted(grouped.items()):
        items = sorted(items, key=lambda x: x["fold"])
        te_all = np.concatenate([x["_te_idx"] for x in items])
        yt = y_all[te_all].astype(int)
        st = sz_all[te_all].astype(np.float64)
        pt = np.concatenate([x["_p_te"] for x in items])
        sp = np.concatenate([x["_s_te"] for x in items])
        ctr_scores = np.concatenate([
            logit(np.clip(x["_p_te"], 1e-7, 1 - 1e-7)) - logit(np.clip(x["val_th_mid"], 1e-4, 1 - 1e-4))
            for x in items
        ])
        pred_mid = np.concatenate([(x["_p_te"] >= x["val_th_mid"]).astype(int) for x in items])
        pred_raw = np.concatenate([(x["_p_te"] >= x["val_th_raw"]).astype(int) for x in items])
        pred_05 = (pt >= 0.5).astype(int)

        ap_folds = [x["pr_auc"] for x in items if x["pr_auc"] is not None]
        zero_pos_folds = [x for x in items if x["n_pos"] == 0]
        fold8_fp = sum(x["fp_mid"] for x in zero_pos_folds) if zero_pos_folds else None
        fold8_tn = sum(x["tn_mid"] for x in zero_pos_folds) if zero_pos_folds else None
        fold8_far = round(fold8_fp / (fold8_fp + fold8_tn) * 100.0, 3) if (zero_pos_folds and (fold8_fp + fold8_tn) > 0) else None

        pos = yt == 1
        ae = np.abs(st[pos] - sp[pos]) * scale_to_unit
        sum_rows.append({
            "model": model_id,
            "features": feat_key,
            "contains_coordinates": has_coord,
            "protocol": proto,
            "n_folds": len(items),
            "n_pos_folds": len(ap_folds),
            "n_eval_samples": len(yt),
            "n_eval_pos": int(pos.sum()),
            "mean_ap": round(float(np.mean(ap_folds)), 4),
            "std_ap": round(float(np.std(ap_folds, ddof=1)), 4) if len(ap_folds) > 1 else 0.0,
            "pool_ap": round(float(average_precision_score(yt, pt) * 100.0), 4),
            "thctr_ap": round(float(average_precision_score(yt, ctr_scores) * 100.0), 4),
            "pool_roc": round(float(roc_auc_score(yt, pt) * 100.0), 4),
            "pool_f1_mid": round(float(f1_score(yt, pred_mid, zero_division=0)), 4),
            "pool_f1_raw": round(float(f1_score(yt, pred_raw, zero_division=0)), 4),
            "pool_f1_05": round(float(f1_score(yt, pred_05, zero_division=0)), 4),
            "pool_pos_mae": round(float(np.mean(ae)), 4),
            "pool_pos_medae": round(float(np.median(ae)), 4),
            "pool_pos_maxae": round(float(np.max(ae)), 4),
            "zero_pos_fold_fp_mid": fold8_fp,
            "zero_pos_fold_tn_mid": fold8_tn,
            "zero_pos_fold_far_pct": fold8_far,
        })
    return pd.DataFrame(sum_rows), df_r


def run_msu_tabular_suite() -> None:
    t0 = time.time()
    out_base = SUITE_ROOT / "msu_tabular"
    (out_base / "predictions").mkdir(parents=True, exist_ok=True)
    (out_base / "folds").mkdir(parents=True, exist_ok=True)

    cache = dict(np.load(CACHE_DIR / "msu_static_tabular_meta.npz", allow_pickle=True))
    splits_npz = np.load(CACHE_DIR / "splits_msu_audited.npz")
    split_df = pd.read_csv(META_DIR / "split_audit_msu.csv")

    y_all = cache["labels"].astype(np.float64)
    sz_all = cache["sizes"].astype(np.float64)
    frames = cache["frames"].astype(int)
    layers = cache["layers"].astype(int)

    jobs = []
    learners = ["lr", "rf", "hgb", "xgb", "lgb", "cat"]

    for _, row in split_df.iterrows():
        proto = row["protocol"]
        fold = int(row["fold"])
        k = f"{proto}_{fold}"
        tr, va, te = splits_npz[f"{k}_tr"], splits_npz[f"{k}_va"], splits_npz[f"{k}_te"]
        feats_iso = assemble_split_isolated_features(cache, tr, va, te)
        feats_map = {
            "3d": feats_iso["3d"],
            "bala16": cache["bala_16d_raw"],
            "19d": feats_iso["19d"],
            "27d": feats_iso["27d"],
        }
        for fk, X_mat in feats_map.items():
            for mname in learners:
                jobs.append((mname, fk, proto, fold, 42 + fold, tr, va, te, X_mat, y_all, sz_all, frames, layers, out_base, True))

        # Single coordinate-bearing reference ONLY on random-frame fold (NEVER duplicated across S1/S2!)
        if proto == "S2_RandSplitIsolated":
            for mname in learners:
                jobs.append((mname, "jim21_coord_ref", "S1_CoordRef_NotCoordFree", fold, 42 + fold, tr, va, te, cache["jim21_with_coords"], y_all, sz_all, frames, layers, out_base, True))

    print(f"[MSU Tabular] Launching {len(jobs)} zero-cross-history jobs across memory-safe 2-worker CPU pool (resumable)...", flush=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        records = list(ex.map(_msu_worker, jobs, chunksize=8))

    sum_df, folds_df = summarize_pooled_runs(records, y_all, sz_all, scale_to_unit=1000.0)
    sum_df.to_csv(out_base / "msu_tabular_master_summary.csv", index=False)
    folds_df.to_csv(out_base / "msu_tabular_folds_raw.csv", index=False)

    # Recompute audit assertion: verify ALL saved CSV predictions reproduce logged pr_auc within 1e-11!
    max_ap_diff = 0.0
    for r in records:
        if r["pr_auc"] is None:
            continue
        tag = f"{r['model']}_{r['protocol']}_{r['fold']}"
        df_p = pd.read_csv(out_base / "predictions" / f"{tag}_test.csv", float_precision="round_trip")
        ap_re = float(average_precision_score(df_p["y_true"], df_p["y_prob"]) * 100.0)
        max_ap_diff = max(max_ap_diff, abs(ap_re - r["pr_auc"]))
    assert max_ap_diff < 1e-11, f"MSU precision drift detected: {max_ap_diff}"

    # Frame 44 Annotation Sensitivity Audit (index=43: Label=0, raw Size=0.237275)
    sens_jobs = []
    for variant in ["primary_label0_size0", "exclude_frame44", "flip_frame44_positive"]:
        y_v = y_all.copy()
        sz_v = sz_all.copy()
        if variant == "flip_frame44_positive":
            y_v[43] = 1.0
            sz_v[43] = float(cache["sizes_raw_uncleaned"][43])
        for _, row in split_df[split_df["protocol"].isin(["S3", "S_Layer5F"])].iterrows():
            proto, fold = row["protocol"], int(row["fold"])
            k = f"{proto}_{fold}"
            tr, va, te = splits_npz[f"{k}_tr"], splits_npz[f"{k}_va"], splits_npz[f"{k}_te"]
            if variant == "exclude_frame44":
                tr = tr[tr != 43]
                va = va[va != 43]
                te = te[te != 43]
            X_27 = assemble_split_isolated_features(cache, tr, va, te)["27d"]
            for mname in ["lr", "rf", "hgb", "xgb"]:
                sens_jobs.append((variant, mname, proto, fold, tr, va, te, X_27, y_v, sz_v))

    sens_rows = []
    for variant, mname, proto, fold, tr, va, te, X_27, y_v, sz_v in sens_jobs:
        r = _msu_worker((mname, "27d", proto, fold, 42 + fold, tr, va, te, X_27, y_v, sz_v, frames, layers, out_base, False))
        r["frame44_treatment"] = variant
        sens_rows.append(r)

    sens_summary = []
    for (variant, proto, mname), grp in pd.DataFrame([{k: v for k, v in x.items() if not k.startswith("_")} for x in sens_rows]).groupby(["frame44_treatment", "protocol", "learner"]):
        sub_recs = [x for x in sens_rows if x["frame44_treatment"] == variant and x["protocol"] == proto and x["learner"] == mname]
        # Note: for flip_frame44_positive use modified y_v/sz_v
        yv_ref = y_all.copy()
        sz_ref = sz_all.copy()
        if variant == "flip_frame44_positive":
            yv_ref[43] = 1.0
            sz_ref[43] = float(cache["sizes_raw_uncleaned"][43])
        te_cat = np.concatenate([x["_te_idx"] for x in sub_recs])
        pt_cat = np.concatenate([x["_p_te"] for x in sub_recs])
        sp_cat = np.concatenate([x["_s_te"] for x in sub_recs])
        pos_m = yv_ref[te_cat] == 1
        sens_summary.append({
            "frame44_treatment": variant,
            "protocol": proto,
            "learner": mname,
            "mean_ap": round(float(grp["pr_auc"].dropna().mean()), 3),
            "pool_ap": round(float(average_precision_score(yv_ref[te_cat].astype(int), pt_cat) * 100.0), 3),
            "pool_pos_mae_um": round(float(np.mean(np.abs(sz_ref[te_cat][pos_m] - sp_cat[pos_m])) * 1000.0), 2),
        })
    pd.DataFrame(sens_summary).to_csv(out_base / "msu_frame44_sensitivity.csv", index=False)
    print(f"[MSU Tabular] Completed {len(records)} runs + Frame-44 sensitivity in {time.time()-t0:.1f}s (max_ap_recompute_diff={max_ap_diff:.2e}).")


# =============================================================================
# PART 2: Aalto ADDLAB LPBF Audited Tabular Suite (324 Runs + Full-Precision CSVs)
# =============================================================================
def _aalto_worker(job: tuple) -> dict:
    mname, feat_key, proto, fold, seed, tr, va, te, X_raw, y_all, sev_all, bnames, bidxs, layers, blks, out_base = job
    model_id = f"tab_{mname}_{feat_key}"
    tag = f"{model_id}_{proto}_{fold}"
    f_json = out_base / "folds" / f"{tag}.json"
    te_csv = out_base / "predictions" / f"{tag}_test.csv"
    va_csv = out_base / "predictions" / f"{tag}_val.csv"
    if f_json.exists() and te_csv.exists() and va_csv.exists():
        try:
            res = json.loads(f_json.read_text(encoding="utf-8"))
            df_te = pd.read_csv(te_csv, float_precision="round_trip")
            if len(df_te) == len(te):
                res["_te_idx"] = te
                res["_p_te"] = df_te["y_prob"].values.astype(np.float64)
                res["_s_te"] = df_te["sev_pred"].values.astype(np.float64)
                return res
        except Exception:
            pass
    t0 = time.time()
    X_tr, X_va, X_te = fit_scale_train_only(X_raw, tr, va, te)
    clf, reg = make_tabular_pair(mname, seed=seed)
    clf.fit(X_tr, y_all[tr].astype(int))
    p_va = np.clip(clf.predict_proba(X_va)[:, 1].astype(np.float64), 1e-7, 1.0 - 1e-7)
    p_te = np.clip(clf.predict_proba(X_te)[:, 1].astype(np.float64), 1e-7, 1.0 - 1e-7)
    th_mid, th_raw = select_val_thresholds_unified(y_all[va], p_va)

    pos_tr = y_all[tr] == 1
    reg.fit(X_tr[pos_tr], sev_all[tr][pos_tr].astype(np.float64))
    s_va = np.clip(reg.predict(X_va).astype(np.float64), 0.004, 0.35)
    s_te = np.clip(reg.predict(X_te).astype(np.float64), 0.004, 0.35)

    res = evaluate_binary_and_reg(y_all[te], sev_all[te], p_te, s_te, th_mid, th_raw, scale_to_unit=1000.0)
    model_id = f"tab_{mname}_{feat_key}"
    tag = f"{model_id}_{proto}_{fold}"
    res.update({
        "model": model_id,
        "learner": mname,
        "features": feat_key,
        "contains_coordinates": False,
        "protocol": proto,
        "fold": int(fold),
        "seed": int(seed),
        "seconds": round(time.time() - t0, 3),
    })

    pd.DataFrame({
        "sample_idx": va, "build_name": bnames[va], "build_idx": bidxs[va],
        "layer": layers[va], "block_id": blks[va],
        "y_true": y_all[va].astype(int), "sev_true": sev_all[va],
        "y_prob": p_va, "sev_pred": s_va,
        "val_th_mid": th_mid, "val_th_raw": th_raw,
    }).to_csv(out_base / "predictions" / f"{tag}_val.csv", index=False)

    pd.DataFrame({
        "sample_idx": te, "build_name": bnames[te], "build_idx": bidxs[te],
        "layer": layers[te], "block_id": blks[te],
        "y_true": y_all[te].astype(int), "sev_true": sev_all[te],
        "y_prob": p_te, "sev_pred": s_te,
        "val_th_mid": th_mid, "val_th_raw": th_raw,
    }).to_csv(out_base / "predictions" / f"{tag}_test.csv", index=False)

    (out_base / "folds" / f"{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    res["_te_idx"] = te
    res["_p_te"] = p_te
    res["_s_te"] = s_te
    return res


def run_aalto_tabular_suite() -> None:
    t0 = time.time()
    out_base = SUITE_ROOT / "aalto_tabular"
    (out_base / "predictions").mkdir(parents=True, exist_ok=True)
    (out_base / "folds").mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(AALTO_TAB_SRC)
    feat_cols = [c for c in df.columns if c.startswith("ot_") or c.startswith("pb_")]
    assert len(feat_cols) == 27
    X_27 = df[feat_cols].values.astype(np.float64)
    y_all = df["y"].values.astype(np.float64)
    sev_all = df["y_sev"].values.astype(np.float64)
    bnames = df["build_name"].values
    bidxs = df["build_idx"].values.astype(int)
    layers = df["layer"].values.astype(int)
    blks = df["block_id"].values.astype(int)

    splits_npz = np.load(CACHE_DIR / "splits_aalto_audited.npz")
    split_df = pd.read_csv(META_DIR / "split_audit_aalto.csv")

    feat_slices = {"3d": X_27[:, :3], "19d": X_27[:, :19], "27d": X_27}
    learners = ["lr", "rf", "hgb", "xgb", "lgb", "cat"]
    jobs = []
    for _, row in split_df.iterrows():
        proto, fold = row["protocol"], int(row["fold"])
        k = f"{proto}_{fold}"
        tr, va, te = splits_npz[f"{k}_tr"], splits_npz[f"{k}_va"], splits_npz[f"{k}_te"]
        for fk, X_mat in feat_slices.items():
            for mname in learners:
                jobs.append((mname, fk, proto, fold, 42 + fold, tr, va, te, X_mat, y_all, sev_all, bnames, bidxs, layers, blks, out_base))

    print(f"[Aalto Tabular] Launching {len(jobs)} jobs with full-precision CSVs & sample IDs (2 workers, resumable)...", flush=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        records = list(ex.map(_aalto_worker, jobs, chunksize=8))

    sum_df, folds_df = summarize_pooled_runs(records, y_all, sev_all, scale_to_unit=1000.0)
    sum_df.to_csv(out_base / "aalto_tabular_master_summary.csv", index=False)
    folds_df.to_csv(out_base / "aalto_tabular_folds_raw.csv", index=False)

    # Verify ZERO rounding discrepancy across ALL 324 saved Aalto tabular test CSVs!
    max_ap_diff = 0.0
    for r in records:
        if r["pr_auc"] is None:
            continue
        tag = f"{r['model']}_{r['protocol']}_{r['fold']}"
        df_p = pd.read_csv(out_base / "predictions" / f"{tag}_test.csv", float_precision="round_trip")
        assert len(df_p) == r["n_samples"]
        ap_re = float(average_precision_score(df_p["y_true"], df_p["y_prob"]) * 100.0)
        max_ap_diff = max(max_ap_diff, abs(ap_re - r["pr_auc"]))
    assert max_ap_diff < 1e-11, f"Aalto tabular AP precision mismatch: {max_ap_diff}"
    print(f"[Aalto Tabular] Completed {len(records)}/324 runs in {time.time()-t0:.1f}s (max_ap_recompute_diff={max_ap_diff:.2e}).")


# =============================================================================
# PART 3: MeltPoolNet Audited Auxiliary Suite (Strict Columns + CondGroup + PaperGroup)
# =============================================================================
def strict_extract_numeric(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    missing = [c for c in cols if c not in df.columns]
    assert not missing, f"CRITICAL: Missing configured columns in MeltPoolNet: {missing}"
    X = df[cols].copy()
    for c in cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    return X.values.astype(np.float32)


def make_condition_hashes(X: np.ndarray, materials: np.ndarray) -> np.ndarray:
    """Deterministic hash of (Material + float32 input feature vector) so identical operating conditions stay grouped!"""
    hashes = []
    for i in range(len(X)):
        row_bytes = np.nan_to_num(X[i], nan=-999999.0).astype(np.float32).tobytes()
        h = hashlib.sha1(str(materials[i]).encode("utf-8") + b"|" + row_bytes).hexdigest()[:16]
        hashes.append(h)
    return np.array(hashes)


def count_exact_train_test_feature_dups(X: np.ndarray, tr: np.ndarray, te: np.ndarray) -> int:
    tr_set = {np.nan_to_num(X[i], nan=-999999.0).astype(np.float32).tobytes() for i in tr}
    return sum(1 for j in te if np.nan_to_num(X[j], nan=-999999.0).astype(np.float32).tobytes() in tr_set)


def run_meltpoolnet_audited_suite() -> None:
    t0 = time.time()
    out_base = SUITE_ROOT / "meltpoolnet_tabular"
    (out_base / "predictions").mkdir(parents=True, exist_ok=True)
    (out_base / "folds").mkdir(parents=True, exist_ok=True)

    # 1. Classification (29/29 verified columns, fixing 'Mn (wt%)'!)
    df_c = pd.read_csv(MP_DIR / "meltpoolnet_classification.csv")
    valid_cls = ["desirable", "keyhole", "LOF", "balling"]
    df_c = df_c[df_c["meltpool shape"].isin(valid_cls)].reset_index(drop=True)
    cls_cols = [
        "Power", "Velocity", "Hatch spacing", "layer thickness", "beam D",
        "density", "Cp", "k", "melting T", "absorption coefficient", "minimal absorptivity",
        "Zn (wt%)", "Mg (wt%)", "Si (wt%)", "Al (wt%)", "Sn (wt%)", "Zr (wt%)", "W (wt%)",
        "Ti (wt%)", "V (wt%)", "Co (wt%)", "Cu (wt%)", "Ta (wt%)", "Nb (wt%)",
        "Ni (wt.%)", "Cr (wt.%)", "Fe (wt.%)", "Mn (wt%)", "Mo (wt.%)",
    ]
    assert len(cls_cols) == 29
    X_c = strict_extract_numeric(df_c, cls_cols)
    le = LabelEncoder()
    y_c = le.fit_transform(df_c["meltpool shape"].values)
    mat_c = df_c["Material"].astype(str).values
    pap_c = df_c["paper ID"].astype(str).values
    cond_c = make_condition_hashes(X_c, mat_c)

    cls_splitters = [
        ("MP_Cls_Rand5F_Diag", list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X_c, y_c)), False),
        ("MP_Cls_CondGroup5F", list(GroupKFold(n_splits=5).split(X_c, y_c, cond_c)), True),
        ("MP_Cls_PaperGroup5F", list(GroupKFold(n_splits=5).split(X_c, y_c, pap_c)), False),
        ("MP_Cls_MaterialGroup5F", list(GroupKFold(n_splits=5).split(X_c, y_c, mat_c)), True),
    ]

    learners = ["lr", "rf", "hgb", "xgb", "lgb", "cat"]
    cls_sum_rows = []
    for proto, splits, assert_zero_dups in cls_splitters:
        tot_dups = sum(count_exact_train_test_feature_dups(X_c, tr, te) for tr, te in splits)
        if assert_zero_dups:
            assert tot_dups == 0, f"Expected 0 duplicate input rows in {proto}, found {tot_dups}"
        for mname in learners:
            yt_all, yp_all, ypr_all, fold_f1s = [], [], [], []
            for fi, (tr, te) in enumerate(splits):
                imp = SimpleImputer(strategy="median")
                sc = StandardScaler()
                X_tr = sc.fit_transform(imp.fit_transform(X_c[tr]))
                X_te = sc.transform(imp.transform(X_c[te]))
                if mname == "xgb":
                    clf = xgb.XGBClassifier(n_estimators=250, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss", random_state=42, n_jobs=1)
                elif mname == "cat":
                    clf = CatBoostClassifier(iterations=250, depth=6, learning_rate=0.05, auto_class_weights="Balanced", random_seed=42, verbose=0, thread_count=1, allow_writing_files=False)
                else:
                    clf, _ = make_tabular_pair(mname, seed=42)
                clf.fit(X_tr, y_c[tr])
                pred = clf.predict(X_te).ravel().astype(int)
                prob = clf.predict_proba(X_te).astype(np.float64)
                ff1 = float(f1_score(y_c[te], pred, average="macro", zero_division=0) * 100.0)
                fold_f1s.append(ff1)
                yt_all.append(y_c[te])
                yp_all.append(pred)
                ypr_all.append(prob)

                tag = f"mp_cls_{mname}_{proto}_f{fi}"
                pred_df = pd.DataFrame({
                    "row_id": te, "paper_id": pap_c[te], "material": mat_c[te], "cond_hash": cond_c[te],
                    "y_true": y_c[te], "y_pred": pred,
                    "true_label": le.inverse_transform(y_c[te]), "pred_label": le.inverse_transform(pred),
                })
                for ci, cname in enumerate(le.classes_):
                    pred_df[f"prob_{cname}"] = prob[:, ci]
                pred_df.to_csv(out_base / "predictions" / f"{tag}_test.csv", index=False)
                (out_base / "folds" / f"{tag}.json").write_text(json.dumps({
                    "task": "Classification_4Class", "protocol": proto, "fold": fi, "model": mname,
                    "n_test": len(te), "exact_input_dups_with_train": count_exact_train_test_feature_dups(X_c, tr, te),
                    "acc_pct": float(accuracy_score(y_c[te], pred) * 100.0),
                    "macro_f1_pct": ff1,
                }, indent=2), encoding="utf-8")

            yt = np.concatenate(yt_all)
            yp = np.concatenate(yp_all)
            ypr = np.concatenate(ypr_all, axis=0)
            try:
                auc = float(roc_auc_score(yt, ypr, multi_class="ovr", average="macro") * 100.0)
            except Exception:
                auc = float("nan")
            cls_sum_rows.append({
                "Task": "Classification_4Class", "Protocol": proto, "Model": mname.upper(),
                "N_Samples": len(yt), "N_Features_Verified": len(cls_cols),
                "Exact_TrainTest_Input_Dups": tot_dups,
                "Pool_Acc_pct": round(float(accuracy_score(yt, yp) * 100.0), 2),
                "Pool_MacroF1_pct": round(float(f1_score(yt, yp, average="macro", zero_division=0) * 100.0), 2),
                "Fold_MacroF1_Mean": round(float(np.mean(fold_f1s)), 2),
                "Fold_MacroF1_SD": round(float(np.std(fold_f1s, ddof=1)), 2),
                "Pool_MacroAUC_pct": round(auc, 2),
            })

    # 2. Regression (Depth & Width, strict column validation + CondGroup / PaperGroup / MaterialGroup)
    df_r_raw = pd.read_csv(MP_DIR / "meltpoolnet_regression.csv")
    reg_cols = [
        "Power", "Velocity", "powder flowrate", "layer thickness", "beam D", "Hatch spacing",
        "density", "Cp", "k", "melting T", "minimum absorptivity",
        "Y (wt%)", "Zn (wt%)", "Mg (wt%)", "Si (wt%)", "Al (wt%)", "Sn (wt%)", "Zr (wt%)", "W (wt%)",
        "Ti (wt%)", "V (wt%)", "Co (wt%)", "Cu (wt%)", "Ta (wt%)", "Nb (wt%)",
        "Ni (wt.%)", "Cr (wt.%)", "Fe (wt.%)", "Mn (wt%)", "Mo (wt.%)",
    ]
    assert len(reg_cols) == 30
    _ = strict_extract_numeric(df_r_raw.head(5), reg_cols)

    reg_sum_rows = []
    for target, t_short in [("depth of meltpool", "depth"), ("width of melt pool", "width")]:
        sub = df_r_raw.copy()
        sub[target] = pd.to_numeric(sub[target], errors="coerce")
        sub = sub[sub[target].notna() & (sub[target] > 0)].reset_index(drop=True)
        X_r = strict_extract_numeric(sub, reg_cols)
        y_r = sub[target].values.astype(np.float64)
        mat_r = sub["Material"].astype(str).values
        pap_r = sub["paper ID"].astype(str).values
        cond_r = make_condition_hashes(X_r, mat_r)

        reg_splitters = [
            (f"MP_Reg_{t_short}_Rand5F_Diag", list(KFold(n_splits=5, shuffle=True, random_state=42).split(X_r, y_r)), False),
            (f"MP_Reg_{t_short}_CondGroup5F", list(GroupKFold(n_splits=5).split(X_r, y_r, cond_r)), True),
            (f"MP_Reg_{t_short}_PaperGroup5F", list(GroupKFold(n_splits=5).split(X_r, y_r, pap_r)), False),
            (f"MP_Reg_{t_short}_MaterialGroup5F", list(GroupKFold(n_splits=5).split(X_r, y_r, mat_r)), True),
        ]

        for proto, splits, assert_zero_dups in reg_splitters:
            tot_dups = sum(count_exact_train_test_feature_dups(X_r, tr, te) for tr, te in splits)
            if assert_zero_dups:
                assert tot_dups == 0, f"Expected 0 duplicate input rows in {proto}, found {tot_dups}"
            for mname in learners:
                yt_all, yp_all, fold_maes = [], [], []
                for fi, (tr, te) in enumerate(splits):
                    imp = SimpleImputer(strategy="median")
                    sc = StandardScaler()
                    X_tr = sc.fit_transform(imp.fit_transform(X_r[tr]))
                    X_te = sc.transform(imp.transform(X_r[te]))
                    _, reg = make_tabular_pair(mname, seed=42)
                    reg.fit(X_tr, y_r[tr])
                    pred = np.clip(reg.predict(X_te).astype(np.float64), 0.0, None)
                    fmae = float(mean_absolute_error(y_r[te], pred))
                    fold_maes.append(fmae)
                    yt_all.append(y_r[te])
                    yp_all.append(pred)

                    tag = f"mp_reg_{mname}_{proto}_f{fi}"
                    pd.DataFrame({
                        "row_id": te, "paper_id": pap_r[te], "material": mat_r[te], "cond_hash": cond_r[te],
                        "y_true_um": y_r[te], "y_pred_um": pred,
                    }).to_csv(out_base / "predictions" / f"{tag}_test.csv", index=False)
                    (out_base / "folds" / f"{tag}.json").write_text(json.dumps({
                        "task": f"Regression_{t_short}", "protocol": proto, "fold": fi, "model": mname,
                        "n_test": len(te), "exact_input_dups_with_train": count_exact_train_test_feature_dups(X_r, tr, te),
                        "mae_um": fmae, "r2": float(r2_score(y_r[te], pred)),
                    }, indent=2), encoding="utf-8")

                yt = np.concatenate(yt_all)
                yp = np.concatenate(yp_all)
                reg_sum_rows.append({
                    "Task": f"Regression_{t_short}", "Protocol": proto, "Model": "RIDGE" if mname == "lr" else mname.upper(),
                    "N_Samples": len(yt), "N_Features_Verified": len(reg_cols),
                    "Exact_TrainTest_Input_Dups": tot_dups,
                    "Pool_MAE_um": round(float(mean_absolute_error(yt, yp)), 2),
                    "Fold_MAE_Mean_um": round(float(np.mean(fold_maes)), 2),
                    "Fold_MAE_SD_um": round(float(np.std(fold_maes, ddof=1)), 2),
                    "Pool_R2": round(float(r2_score(yt, yp)), 4),
                })

    pd.DataFrame(cls_sum_rows).to_csv(out_base / "meltpoolnet_audited_classification_summary.csv", index=False)
    pd.DataFrame(reg_sum_rows).to_csv(out_base / "meltpoolnet_audited_regression_summary.csv", index=False)
    print(f"[MeltPoolNet Tabular] Completed all audited classification & regression runs in {time.time()-t0:.1f}s (0 skipped cols, 0 CondGroup dups).")


def main():
    t_all = time.time()
    run_msu_tabular_suite()
    run_aalto_tabular_suite()
    run_meltpoolnet_audited_suite()
    print(f"\n=== ALL STEP 2 CPU TABULAR SUITES COMPLETED IN {time.time()-t_all:.1f}s (0 ERRORS) ===")


if __name__ == "__main__":
    main()
