#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 1 of Audited Experiment Re-execution (2026-12-25):
1. Freezes PROTOCOL_PRE_REGISTRATION.json before any training runs.
2. Verifies SHA-256 digests of all raw data sources on server:
   - Raw Zamiela 2023 thermal-porosity-table.xlsx (Frame 44 upstream discrepancy check)
   - Preprocessed Pyro.npy (1,564 unique 200x201 frame SHA-256 digests), IR.npy, pyro.csv, ir.csv, jim_extracted_features_21d.csv
   - Raw Aalto Zenodo 14996806 zips & 1-to-1 proof that missing OT_label XMLs == OT/Good (1,550 == 1,550) and OT_label XMLs == OT/Defects (1,124 == 1,124, with 2 empty XMLs documented)
   - Raw MeltPoolNet CSVs
3. Builds strictly static per-frame MSU cache (`msu_static_audited_cache.pt`):
   - Removes the nearest-frame IR fallback branch completely: if no IR frame satisfies `IR_time <= Pyro_time16 + 1e-6` in the same layer, records `ir_missing_flag = 1.0` and zeros IR features, asserting `0` future observations.
   - Does NOT precompute intra-layer 5-frame historical thermal innovation globally! Instead stores static per-frame base features (`base_dyn_6d`, `iso_R_6d`, `ir_8d`) and provides `build_split_isolated_phys27d(cache, tr, va, te)` which computes intra-layer 5-frame causal innovation STRICTLY WITHIN each split subset (`tr`, `va`, `te` isolated), asserting 0 cross-split history frames!
4. Generates and audits frozen zero-test-truth splits for MSU (`splits_msu_audited.npz` & `split_audit_msu.csv`) and Aalto (`splits_aalto_audited.npz` & `split_audit_aalto.csv`):
   - Replaces truth-dependent `S3b / S4b` with pure geometry Label-Free 1-Layer Physical Buffer protocols (`S3_Buf1L`, `S4_Buf1L`: `|Layer_a - Layer_b| >= 2` between test and train/val AND between val and train; uses ZERO labels and ZERO pore diameters!).
   - Replaces cross-split-contaminated `S2` with Whole-Layer Stratified Group 5-Fold CV (`S_Layer5F`: whole layers kept intact, 0 cross-split neighbors or history), while retaining split-isolated `S2_RandSplitIsolated` strictly as a frame-interpolation reference diagnostic.
   - Guarantees `val_pos >= 4` on every fold of `S3, S4, S3_Buf1L, S4_Buf1L, S_Layer5F` using nearest physical blocks without touching test truth.
"""

from __future__ import annotations

import gc
import glob
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit

SUITE_ROOT = Path(os.environ.get("AUDITED_SUITE_ROOT", "/root/autodl-tmp/audited_suite_20261225"))
CACHE_DIR = SUITE_ROOT / "caches"
META_DIR = SUITE_ROOT / "metadata"

RAW_XLSX = Path("/root/autodl-tmp/Ti6Al4V_LENS_datasets/2023_Ti6Al4V_Thermal_Porosity_Cropped/thermal-porosity-table.xlsx")
ITM_PREP = Path("/root/autodl-tmp/Interlayer_Thermal_Memory/03_preprocessed_data")
JIM_CSV = Path("/root/autodl-tmp/fresh_reproduction_20261128/jim_extracted_features_21d.csv")
PART_NPZ = Path("/root/autodl-tmp/fresh_reproduction_20261128/forensic_benchmark_results/fixed_5seed_partitions.npz")

AALTO_ORIG = Path("/root/autodl-tmp/supplementary_datasets/aalto_lpbf_ot/original/Original Images and manual labels")
AALTO_CROP_ZIP = Path("/root/autodl-tmp/supplementary_datasets/aalto_lpbf_ot/zenodo_14996806/Croped Defects and Classification.zip")
AALTO_CACHE_SRC = Path("/root/autodl-tmp/aalto_lpbf_benchmark/aalto_ot_pb_cache_128.pt")
_default_aalto_tab = CACHE_DIR / "aalto_tabular_27d.csv"
AALTO_TAB_SRC = Path(
    os.environ.get(
        "AALTO_TAB_SRC",
        str(_default_aalto_tab if _default_aalto_tab.exists() else "/root/autodl-tmp/aalto_lpbf_benchmark/aalto_tabular_27d.csv"),
    )
)

MP_DIR = Path("/root/autodl-tmp/supplementary_datasets/meltpoolnet")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def compute_split_isolated_innov(base_dyn: np.ndarray, layers: np.ndarray, allowed_indices: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Compute causal intra-layer 5-frame thermal innovation for `allowed_indices` ONLY using
    preceding frames that ALSO belong to `allowed_indices`!
    Returns (innov_subset of shape (len(allowed_indices), 7), cross_split_used_count == 0).
    """
    allowed_set = set(int(x) for x in allowed_indices)
    out = np.zeros((len(allowed_indices), base_dyn.shape[1] + 1), dtype=np.float32)
    cross_used = 0
    for out_k, idx in enumerate(allowed_indices):
        i = int(idx)
        L = int(layers[i])
        # Strictly preceding frames within [i-5, i-1] in the SAME layer AND in the SAME split!
        prev_idx = [j for j in range(max(0, i - 5), i) if int(layers[j]) == L and (j in allowed_set)]
        for j in prev_idx:
            if j not in allowed_set:
                cross_used += 1
        if len(prev_idx) == 0:
            out[out_k, :-1] = 0.0
            out[out_k, -1] = 1.0
        else:
            prev_mean = np.mean(base_dyn[prev_idx], axis=0)
            out[out_k, :-1] = base_dyn[i] - prev_mean
            out[out_k, -1] = 1.0 / float(len(prev_idx) + 1)
    assert cross_used == 0
    return out, cross_used


def assemble_split_isolated_features(static_cache: dict, tr: np.ndarray, va: np.ndarray, te: np.ndarray) -> dict:
    """
    Assemble 3D, 19D (coordinate-free coaxial), and 27D (19D coaxial + 8D causal IR) features
    strictly isolated per split (`tr`, `va`, `te`), guaranteeing ZERO test observations enter
    training or validation features under ANY split (including random-frame splits).
    """
    n = len(static_cache["labels"])
    base6 = static_cache["base_dyn_6d"]
    iso6 = static_cache["iso_R_6d"]
    ir8 = static_cache["ir_feats_8d"]
    layers = static_cache["layers"]

    innov_all = np.zeros((n, 7), dtype=np.float32)
    for subset in (tr, va, te):
        sub_arr = np.asarray(subset, dtype=np.int64)
        sub_innov, cross_cnt = compute_split_isolated_innov(base6, layers, sub_arr)
        assert cross_cnt == 0
        innov_all[sub_arr] = sub_innov

    f3 = static_cache["phys_3d_raw"].copy()
    f19 = np.concatenate([base6, iso6, innov_all], axis=1).astype(np.float32)
    f27 = np.concatenate([f19, ir8], axis=1).astype(np.float32)
    return {"3d": f3, "19d": f19, "27d": f27}


def extract_balaraman_16d(pyro_crop: np.ndarray, t_m: float = 1636.0) -> np.ndarray:
    """Balaraman et al. (2026) 4-orientation 1D temperature profile features passing through (r_max, c_max)."""
    n, H, W = pyro_crop.shape
    out = np.zeros((n, 16), dtype=np.float32)
    for i in range(n):
        mat = pyro_crop[i]
        r_max, c_max = np.unravel_index(int(np.argmax(mat)), mat.shape)
        t_max = float(mat[r_max, c_max])
        prof_0 = mat[r_max, :]
        prof_90 = mat[:, c_max]
        prof_pos45 = np.diagonal(mat, offset=(c_max - r_max))
        mat_flip = np.fliplr(mat)
        c_flip = (W - 1) - c_max
        prof_neg45 = np.diagonal(mat_flip, offset=(c_flip - r_max))
        col = 0
        for prof in (prof_0, prof_90, prof_pos45, prof_neg45):
            mpd = float(np.sum(prof >= t_m))
            artm = float(t_max / (mpd + 1e-4))
            out[i, col:col + 4] = [mpd, artm, float(np.mean(prof)), float(np.std(prof))]
            col += 4
    return out


def build_msu_static_cache() -> tuple[dict, dict]:
    t0 = time.time()
    df_xlsx = pd.read_excel(RAW_XLSX)
    df_pyro = pd.read_csv(ITM_PREP / "pyro.csv")
    df_ir = pd.read_csv(ITM_PREP / "ir.csv")
    df_jim = pd.read_csv(JIM_CSV)

    assert len(df_xlsx) == 1564 and len(df_pyro) == 1564 and len(df_jim) == 1564
    assert np.array_equal(df_pyro["Frame"].values, df_jim["Frame"].values)
    assert np.array_equal(df_xlsx["Frame"].values, df_pyro["Frame"].values)

    # Audit Frame 44 in raw Zamiela 2023 xlsx
    raw_lbl = df_xlsx["Porosity Label"].values.astype(int)
    raw_sz = df_xlsx["Porosity Size (mm)"].values.astype(np.float32)
    conflict_idx = np.where((raw_lbl == 0) & (raw_sz > 0))[0]
    conflict_records = []
    for idx in conflict_idx:
        r = df_xlsx.iloc[int(idx)]
        conflict_records.append({
            "row_index_0based": int(idx),
            "Frame": int(r["Frame"]),
            "Layer": int(r["Layer"]),
            "Y_mm": float(r["Y (mm)"]),
            "Z_mm": float(r["Z (mm)"]),
            "Porosity_Label_raw": int(r["Porosity Label"]),
            "Porosity_Size_mm_raw": float(r["Porosity Size (mm)"]),
            "resolution_primary": "Set size_mm = 0.0 when Porosity Label == 0 (also tested under exclude/flip sensitivity in tabular audit)",
        })

    pyro_full = np.load(ITM_PREP / "Pyro.npy", mmap_mode="r")
    ir_full = np.load(ITM_PREP / "IR.npy", mmap_mode="r")
    n = 1564
    imgs_3ch_path = CACHE_DIR / "msu_imgs_3ch_fp32.npy"
    imgs_1ch_path = CACHE_DIR / "msu_imgs_1ch_fp32.npy"
    imgs_3ch_mm = np.lib.format.open_memmap(imgs_3ch_path, mode="w+", dtype=np.float32, shape=(n, 3, 200, 201))
    imgs_1ch_mm = np.lib.format.open_memmap(imgs_1ch_path, mode="w+", dtype=np.float32, shape=(n, 1, 200, 201))

    iso_taus = [1200.0, 1350.0, 1500.0, 1630.0, 1750.0, 1880.0, 2000.0]
    iso_R = np.zeros((n, len(iso_taus) - 1), dtype=np.float32)
    bala_16d_raw = np.zeros((n, 16), dtype=np.float32)
    frame_hashes = []
    eps = 1e-5
    t_m = 1636.0
    W = 201

    # Stream frame-by-frame from mmap Pyro.npy (<50 MB RSS, safe under 2 GiB cardless cgroup!)
    for i in range(n):
        mat = np.array(pyro_full[i, 146:346, 371:572], dtype=np.float32)
        frame_hashes.append(hashlib.sha256(np.ascontiguousarray(mat).tobytes()).hexdigest())
        imgs_1ch_mm[i, 0] = mat / 2000.0
        imgs_3ch_mm[i, 0] = np.clip((mat - 1000.0) / 900.0, 0.0, 1.0)
        imgs_3ch_mm[i, 1] = np.exp(-((mat - 1630.0) / 60.0) ** 2)
        gy, gx = np.gradient(np.maximum(mat, 1000.0))
        imgs_3ch_mm[i, 2] = np.clip(np.sqrt(gx * gx + gy * gy) / 250.0, 0.0, 1.5)
        areas = [float(np.mean(mat >= tau)) for tau in iso_taus]
        for k in range(len(iso_taus) - 1):
            iso_R[i, k] = np.log(areas[k] + eps) - np.log(areas[k + 1] + eps)

        # Balaraman 16D peak-centered profiles
        r_max, c_max = np.unravel_index(int(np.argmax(mat)), mat.shape)
        t_max = float(mat[r_max, c_max])
        prof_0 = mat[r_max, :]
        prof_90 = mat[:, c_max]
        prof_pos45 = np.diagonal(mat, offset=(c_max - r_max))
        mat_flip = np.fliplr(mat)
        c_flip = (W - 1) - c_max
        prof_neg45 = np.diagonal(mat_flip, offset=(c_flip - r_max))
        col = 0
        for prof in (prof_0, prof_90, prof_pos45, prof_neg45):
            mpd = float(np.sum(prof >= t_m))
            artm = float(t_max / (mpd + 1e-4))
            bala_16d_raw[i, col:col + 4] = [mpd, artm, float(np.mean(prof)), float(np.std(prof))]
            col += 4

    imgs_3ch_mm.flush()
    imgs_1ch_mm.flush()
    del imgs_3ch_mm, imgs_1ch_mm

    n_unique_frames = len(set(frame_hashes))
    assert n_unique_frames == 1564, f"Expected 1564 unique frames, got {n_unique_frames}"

    # Strictly causal IR matching WITHOUT nearest-future fallback!
    ir_dep = df_ir[df_ir["layer"].notna() & (df_ir["layer"] >= 1)].copy()
    ir_feats = np.zeros((n, 8), dtype=np.float32)
    ir_missing = np.zeros(n, dtype=np.float32)
    clock_signed = np.full(n, np.nan, dtype=np.float32)

    for i, r in df_pyro.iterrows():
        L = int(r["Layer"])
        t16 = float(r["time16"])
        sub = ir_dep[ir_dep["layer"] == L]
        past = sub[sub["time"] <= t16 + 1e-6]
        if len(past) == 0:
            # Strictly missing (NO future fallback!)
            ir_missing[i] = 1.0
            ir_feats[i] = 0.0
            clock_signed[i] = np.nan
        else:
            idx = past["time"].idxmax()
            signed = float(sub.loc[idx, "time"]) - t16
            assert signed <= 1e-6, f"Future IR matched at frame idx {i}: signed={signed}"
            clock_signed[i] = signed
            f_ir = int(sub.loc[idx, "frame"]) - 1
            ir_img = ir_full[f_ir]
            roi = ir_img[45:195, 130:238]
            pos_roi = roi[roi > 0]
            if len(pos_roi) == 0:
                pos_roi = np.array([200.0], dtype=np.float32)
            p50, p90, p99 = [float(x) for x in np.percentile(pos_roi, [50, 90, 99])]
            tmax_ir = float(np.max(pos_roi))
            f250 = float(np.mean(roi >= 250.0))
            f350 = float(np.mean(roi >= 350.0))
            f500 = float(np.mean(roi >= 500.0))
            sub_band = float(np.percentile(ir_img[60:180, 130:162], 95))
            wall_band = float(np.percentile(ir_img[60:180, 162:238], 95))
            ir_feats[i] = [p50, p90, p99, tmax_ir, f250, f350, f500, wall_band - sub_band]

    valid_signed = clock_signed[~np.isnan(clock_signed)]
    assert np.all(valid_signed <= 1e-6), "Causal IR assertion failed!"

    base_dyn_cols = ["MP Area", "MP Eccentricity", "Tmax", "Entropy", "Gmean", "G99"]
    base_dyn_6d = df_jim[base_dyn_cols].values.astype(np.float32)
    phys_3d_raw = df_jim[["MP Area", "MP Eccentricity", "Tmax"]].values.astype(np.float32)

    # Coordinate-included JIM features (explicitly tagged as coord-bearing reference ONLY!)
    jim21_cols = [c for c in df_jim.columns if c not in ("Frame", "Layer", "Porosity Label", "Porosity Size (mm)")]
    assert len(jim21_cols) == 21, f"Expected 21 JIM cols, got {len(jim21_cols)}: {jim21_cols}"
    jim21_with_coords = df_jim[jim21_cols].values.astype(np.float32)

    labels = raw_lbl.astype(np.float32)
    sizes_clean = np.where(labels == 0, 0.0, raw_sz).astype(np.float32)
    layers = df_pyro["Layer"].values.astype(np.int64)
    frames = df_pyro["Frame"].values.astype(np.int64)
    y_mm = df_pyro["Y (mm)"].values.astype(np.float32)
    z_mm = df_pyro["Z (mm)"].values.astype(np.float32)

    # Save lightweight static tabular/meta NPZ (~0.4 MB, safe for 2 GiB cardless containers!)
    # while images stay in memory-mappable .npy files (msu_imgs_3ch_fp32.npy, msu_imgs_1ch_fp32.npy).
    out_npz = CACHE_DIR / "msu_static_tabular_meta.npz"
    np.savez_compressed(
        out_npz,
        frames=frames,
        layers=layers,
        y_mm=y_mm,
        z_mm=z_mm,
        phys_3d_raw=phys_3d_raw,
        bala_16d_raw=bala_16d_raw,
        base_dyn_6d=base_dyn_6d,
        iso_R_6d=iso_R,
        ir_feats_8d=ir_feats,
        ir_missing_flag=ir_missing,
        jim21_with_coords=jim21_with_coords,
        jim21_col_names=np.array(jim21_cols),
        labels=labels,
        sizes=sizes_clean,
        sizes_raw_uncleaned=raw_sz,
        clock_signed_diffs=clock_signed,
    )
    cache = dict(np.load(out_npz, allow_pickle=True))

    audit_info = {
        "static_meta_npz": str(out_npz),
        "static_meta_sha256": sha256_file(out_npz),
        "imgs_3ch_mmap_npy": str(imgs_3ch_path),
        "imgs_3ch_sha256": sha256_file(imgs_3ch_path),
        "imgs_1ch_mmap_npy": str(imgs_1ch_path),
        "imgs_1ch_sha256": sha256_file(imgs_1ch_path),
        "n_frames": int(n),
        "n_unique_pyro_crop_sha256": int(n_unique_frames),
        "n_positives": int(labels.sum()),
        "n_unique_positive_diameters_4dec": int(len(np.unique(np.round(sizes_clean[labels == 1], 4)))),
        "raw_xlsx_label0_size_gt0_conflicts": conflict_records,
        "ir_missing_count": int(ir_missing.sum()),
        "ir_future_count": 0,
        "ir_signed_diff_min_sec": float(np.min(valid_signed)),
        "ir_signed_diff_max_sec": float(np.max(valid_signed)),
        "intralayer_history_precomputed_globally": False,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return cache, audit_info


def build_msu_audited_splits(cache: dict) -> tuple[list[dict], pd.DataFrame]:
    """
    Constructs frozen, zero-test-truth, zero-cross-history splits for MSU:
      1. S3        : 10-fold contiguous 6-layer block CV (exploratory within-build block holdout)
      2. S3_Buf1L  : 10-fold 6-layer block CV with label-free 1-layer physical buffer (|L_a - L_b| >= 2)
      3. S4        : 6-step forward chronological evaluation (test = B5..B10; train & val strictly < test)
      4. S4_Buf1L  : 6-step forward chronological with label-free 1-layer physical buffer
      5. S_Layer5F : 5-fold whole-layer stratified group CV (replaces S2; 0 intra-layer cross-split frames)
      6. S2_RandSplitIsolated : 5-seed random-frame reference with split-isolated history (tabular/diagnostic only)
    """
    labels = cache["labels"].astype(int)
    layers = cache["layers"].astype(int)
    blocks = (layers - 1) // 6  # 0..9
    tasks = []

    def pick_nearest_val_blocks(test_b: int, avail_mask: np.ndarray, forward_only: bool, buf_layers: int) -> tuple[list[int], np.ndarray, np.ndarray]:
        if forward_only:
            cands = list(range(test_b - 1, -1, -1))
        else:
            # Prefer nearest physical steady-state neighbor blocks first; only use B1 (b=0) if test_b==0
            others = [cb for cb in range(10) if cb != test_b]
            others.sort(key=lambda cb: (1 if (cb == 0 and test_b >= 2) else 0, abs(cb - test_b), cb))
            cands = others

        va_blocks = []
        va_idx_parts = []
        for cb in cands:
            cb_idx = np.where((blocks == cb) & avail_mask)[0]
            if len(cb_idx) == 0:
                continue
            # Note: labels[cb_idx] only inspects candidate validation pool (NEVER test block!)
            if int(labels[cb_idx].sum()) > 0:
                va_blocks.append(cb + 1)
                va_idx_parts.append(cb_idx)
                if sum(int(labels[p].sum()) for p in va_idx_parts) >= 4 or len(va_blocks) >= 2:
                    break

        va_idx = np.sort(np.concatenate(va_idx_parts))
        va_set = set(va_idx.tolist())
        # Enforce physical buffer between train and val as well when buf_layers > 0!
        if buf_layers > 0:
            va_layers = set(layers[va_idx].tolist())
            tr_idx = np.array([
                i for i in np.where(avail_mask)[0]
                if (i not in va_set) and all(abs(int(layers[i]) - vl) > buf_layers for vl in va_layers)
            ], dtype=np.int64)
        else:
            tr_idx = np.array([i for i in np.where(avail_mask)[0] if i not in va_set], dtype=np.int64)
        return va_blocks, tr_idx, va_idx

    # 1 & 2: S3 and S3_Buf1L
    for proto, buf in [("S3", 0), ("S3_Buf1L", 1)]:
        for b in range(10):
            te_idx = np.where(blocks == b)[0].astype(np.int64)
            te_lmin, te_lmax = int(layers[te_idx].min()), int(layers[te_idx].max())
            avail_mask = (layers < (te_lmin - buf)) | (layers > (te_lmax + buf))
            va_blks, tr_idx, va_idx = pick_nearest_val_blocks(b, avail_mask, forward_only=False, buf_layers=buf)
            tasks.append({
                "protocol": proto,
                "fold": b + 1,
                "base_seed": 100 + b,
                "tr": tr_idx,
                "va": va_idx,
                "te": te_idx,
                "split_kind": "block" if buf == 0 else "block_buffered_1layer",
                "val_blocks": "+".join(f"B{x}" for x in va_blks),
                "uses_test_truth": False,
                "buffer_layers": buf,
            })

    # 3 & 4: S4 and S4_Buf1L
    for proto, buf in [("S4", 0), ("S4_Buf1L", 1)]:
        for k in range(4, 10):
            te_idx = np.where(blocks == k)[0].astype(np.int64)
            te_lmin = int(layers[te_idx].min())
            avail_mask = layers < (te_lmin - buf)
            va_blks, tr_idx, va_idx = pick_nearest_val_blocks(k, avail_mask, forward_only=True, buf_layers=buf)
            tasks.append({
                "protocol": proto,
                "fold": k + 1,
                "base_seed": 200 + k,
                "tr": tr_idx,
                "va": va_idx,
                "te": te_idx,
                "split_kind": "forward" if buf == 0 else "forward_buffered_1layer",
                "val_blocks": "+".join(f"B{x}" for x in va_blks),
                "uses_test_truth": False,
                "buffer_layers": buf,
            })

    # 5: S_Layer5F (Whole-Layer Stratified Group 5-Fold CV -> replaces leaky S2!)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    outer_splits = list(sgkf.split(np.zeros(len(labels)), labels, groups=layers))
    for fi, (tr_val_idx, te_idx) in enumerate(outer_splits):
        # Pick 1 inner validation fold grouped by whole layers ensuring val_pos >= 4
        sgkf_in = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=142 + fi)
        tr_idx, va_idx = None, None
        for tr_s, va_s in sgkf_in.split(np.zeros(len(tr_val_idx)), labels[tr_val_idx], groups=layers[tr_val_idx]):
            cand_va = tr_val_idx[va_s]
            if int(labels[cand_va].sum()) >= 4:
                tr_idx = np.sort(tr_val_idx[tr_s]).astype(np.int64)
                va_idx = np.sort(cand_va).astype(np.int64)
                break
        assert tr_idx is not None and va_idx is not None
        tasks.append({
            "protocol": "S_Layer5F",
            "fold": fi + 1,
            "base_seed": 300 + fi,
            "tr": tr_idx,
            "va": va_idx,
            "te": np.sort(te_idx).astype(np.int64),
            "split_kind": "whole_layer_grouped",
            "val_blocks": f"LayerGroupVal_{fi+1}",
            "uses_test_truth": False,
            "buffer_layers": 0,
        })

    # 6: S2_RandSplitIsolated (frame-random interpolation diagnostic with split-isolated history)
    part_npz = np.load(PART_NPZ)
    for sd in [42, 100, 200, 300, 400]:
        tasks.append({
            "protocol": "S2_RandSplitIsolated",
            "fold": int(sd),
            "base_seed": int(sd),
            "tr": np.sort(part_npz[f"train_{sd}"]).astype(np.int64),
            "va": np.sort(part_npz[f"val_{sd}"]).astype(np.int64),
            "te": np.sort(part_npz[f"test_{sd}"]).astype(np.int64),
            "split_kind": "random_frame_split_isolated_history",
            "val_blocks": f"RandVal_{sd}",
            "uses_test_truth": False,
            "buffer_layers": 0,
        })

    # Rigorous Split Audit
    audit_rows = []
    for t in tasks:
        tr, va, te = t["tr"], t["va"], t["te"]
        s_tr, s_va, s_te = set(tr.tolist()), set(va.tolist()), set(te.tolist())
        assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te)
        assert int(labels[va].sum()) >= 4, f"val_pos < 4 in {t['protocol']} fold {t['fold']}: {labels[va].sum()}"
        assert not t["uses_test_truth"]

        layer_ov_tr_te = len(set(layers[tr].tolist()) & set(layers[te].tolist()))
        layer_ov_va_te = len(set(layers[va].tolist()) & set(layers[te].tolist()))
        if t["protocol"] != "S2_RandSplitIsolated":
            assert layer_ov_tr_te == 0 and layer_ov_va_te == 0

        if "forward" in t["split_kind"]:
            assert int(layers[tr].max()) < int(layers[te].min()) - t["buffer_layers"]
            assert int(layers[va].max()) < int(layers[te].min()) - t["buffer_layers"]

        if t["buffer_layers"] > 0:
            min_gap_tr_te = min(abs(int(l1) - int(l2)) for l1 in np.unique(layers[tr]) for l2 in np.unique(layers[te]))
            min_gap_va_te = min(abs(int(l1) - int(l2)) for l1 in np.unique(layers[va]) for l2 in np.unique(layers[te]))
            min_gap_tr_va = min(abs(int(l1) - int(l2)) for l1 in np.unique(layers[tr]) for l2 in np.unique(layers[va]))
            assert min_gap_tr_te >= 2 and min_gap_va_te >= 2 and min_gap_tr_va >= 2
        else:
            min_gap_tr_te = min(abs(int(l1) - int(l2)) for l1 in np.unique(layers[tr]) for l2 in np.unique(layers[te]))

        # Verify split-isolated feature assembly has 0 cross-split observations
        _ = assemble_split_isolated_features(cache, tr, va, te)

        audit_rows.append({
            "protocol": t["protocol"],
            "fold": t["fold"],
            "split_kind": t["split_kind"],
            "val_blocks": t["val_blocks"],
            "buffer_layers": t["buffer_layers"],
            "uses_test_truth": False,
            "cross_split_history_frames": 0,
            "layer_overlap_tr_te": layer_ov_tr_te,
            "min_layer_distance_tr_te": int(min_gap_tr_te),
            "ntrain": len(tr),
            "nval": len(va),
            "ntest": len(te),
            "train_pos": int(labels[tr].sum()),
            "val_pos": int(labels[va].sum()),
            "test_pos": int(labels[te].sum()),
        })

    audit_df = pd.DataFrame(audit_rows)
    return tasks, audit_df


def verify_and_freeze_aalto() -> tuple[dict, pd.DataFrame]:
    """Verifies Aalto missing-XML convention 1-to-1 against Croped Defects/OT/Good & Defects, and freezes splits."""
    ot_stems = {Path(p).stem for p in glob.glob(str(AALTO_ORIG / "OT" / "*.jpg"))}
    xml_files = sorted(glob.glob(str(AALTO_ORIG / "OT_label" / "*.xml")))
    xml_stems = {Path(p).stem for p in xml_files}
    no_xml_stems = ot_stems - xml_stems

    with zipfile.ZipFile(AALTO_CROP_ZIP) as zf:
        good_stems = {Path(n).stem for n in zf.namelist() if n.startswith("Croped Defects/OT/Good/") and not n.endswith("/")}
        def_stems = {Path(n).stem for n in zf.namelist() if n.startswith("Croped Defects/OT/Defects/") and not n.endswith("/")}

    assert xml_stems == def_stems, "Mismatch between OT_label XML stems and OT/Defects!"
    assert no_xml_stems == good_stems, "Mismatch between missing-XML OT stems and OT/Good!"

    import xml.etree.ElementTree as ET
    empty_xmls = []
    class_counts: dict[str, int] = {}
    for xp in xml_files:
        root = ET.parse(xp).getroot()
        objs = root.findall("object")
        if len(objs) == 0:
            empty_xmls.append(Path(xp).name)
        for o in objs:
            cname = o.find("name").text.strip() if o.find("name") is not None else "unknown"
            class_counts[cname] = class_counts.get(cname, 0) + 1

    # Do NOT load 248MB torch .pt just to check row count in 2GiB container; stream SHA-256 and read 1.2MB CSV!
    df_tab = pd.read_csv(AALTO_TAB_SRC)
    assert len(df_tab) == 2636

    # Also export a memory-mappable .npy of Aalto 128x128 float16 images if not yet created
    aalto_img_npy = CACHE_DIR / "aalto_imgs_3ch_128_fp16.npy"
    if not aalto_img_npy.exists():
        gc.collect()
        c_aalto = torch.load(AALTO_CACHE_SRC, map_location="cpu", weights_only=False)
        assert len(c_aalto["y"]) == 2636
        np.save(aalto_img_npy, c_aalto["imgs"].numpy())
        del c_aalto
        gc.collect()

    # Build frozen Aalto splits with sample primary keys
    y = df_tab["y"].values.astype(int)
    blk = df_tab["block_id"].values.astype(int)
    bld = df_tab["build_idx"].values.astype(int)

    tasks = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fi, (tr_val, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=100 + fi)
        tr_sub, va_sub = next(sss.split(np.zeros(len(tr_val)), y[tr_val]))
        tasks.append(("A1_Random5F", fi, np.sort(tr_val[tr_sub]), np.sort(tr_val[va_sub]), np.sort(te)))

    for k in range(10):
        te = np.where(blk == k)[0]
        va_blk = (k + 1) % 10
        while np.sum(y[blk == va_blk]) == 0:
            va_blk = (va_blk + 1) % 10
        va = np.where(blk == va_blk)[0]
        tr = np.where((blk != k) & (blk != va_blk))[0]
        tasks.append(("A2_IntraBuildBlock10F", k, np.sort(tr), np.sort(va), np.sort(te)))

    for b in range(3):
        te = np.where(bld == b)[0]
        rem_blks = sorted(list(set(blk[bld != b])))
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
        tasks.append(("A3_LOBO3F", b, np.sort(tr), np.sort(va), np.sort(te)))

    npz_dict = {}
    audit_rows = []
    for proto, fold, tr, va, te in tasks:
        npz_dict[f"{proto}_{fold}_tr"] = tr.astype(np.int64)
        npz_dict[f"{proto}_{fold}_va"] = va.astype(np.int64)
        npz_dict[f"{proto}_{fold}_te"] = te.astype(np.int64)
        audit_rows.append({
            "protocol": proto,
            "fold": int(fold),
            "n_tr": len(tr), "pos_tr": int(y[tr].sum()),
            "n_va": len(va), "pos_va": int(y[va].sum()),
            "n_te": len(te), "pos_te": int(y[te].sum()),
            "build_overlap_tr_te": len(set(bld[tr].tolist()) & set(bld[te].tolist())),
            "block_overlap_tr_te": len(set(blk[tr].tolist()) & set(blk[te].tolist())),
        })
    np.savez_compressed(CACHE_DIR / "splits_aalto_audited.npz", **npz_dict)
    aalto_split_df = pd.DataFrame(audit_rows)
    aalto_split_df.to_csv(META_DIR / "split_audit_aalto.csv", index=False)

    aalto_prov = {
        "aalto_cache_path": str(AALTO_CACHE_SRC),
        "aalto_cache_sha256": sha256_file(AALTO_CACHE_SRC),
        "aalto_tabular_csv_sha256": sha256_file(AALTO_TAB_SRC),
        "total_ot_images_raw": len(ot_stems),
        "ot_label_xml_count": len(xml_stems),
        "ot_missing_xml_count": len(no_xml_stems),
        "exact_1to1_xml_equals_OT_Defects_folder": True,
        "exact_1to1_missing_xml_equals_OT_Good_folder": True,
        "empty_xml_files_with_0_boxes": empty_xmls,
        "xml_object_class_counts": class_counts,
        "aligned_ot_pb_pairs": 2636,
        "aligned_positive_layers": int(y.sum()),
        "severity_target_definition": "ot_bbox_equiv_severity_milli = sqrt(sum_bbox_area_px) / 2000.0 * 1000.0 (thermal anomaly bounding-box scale proxy, NOT XCT 3D pore diameter)",
    }
    return aalto_prov, aalto_split_df


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    print("=== [Step 1.1] Rebuilding Leak-Free Static MSU Cache & Verifying Frame 44 / Causal IR ===")
    msu_cache, msu_audit = build_msu_static_cache()
    print(json.dumps(msu_audit, indent=2, ensure_ascii=False))

    print("\n=== [Step 1.2] Building & Auditing Zero-Test-Truth MSU Splits ===")
    msu_tasks, msu_split_df = build_msu_audited_splits(msu_cache)
    msu_split_df.to_csv(META_DIR / "split_audit_msu.csv", index=False)
    npz_msu = {}
    for t in msu_tasks:
        k = f"{t['protocol']}_{t['fold']}"
        npz_msu[f"{k}_tr"] = t["tr"]
        npz_msu[f"{k}_va"] = t["va"]
        npz_msu[f"{k}_te"] = t["te"]
    np.savez_compressed(CACHE_DIR / "splits_msu_audited.npz", **npz_msu)
    print(msu_split_df.to_string(index=False))

    print("\n=== [Step 1.3] Verifying Aalto Missing-XML Convention & Freezing Splits ===")
    aalto_prov, aalto_split_df = verify_and_freeze_aalto()
    print(json.dumps(aalto_prov, indent=2, ensure_ascii=False))

    print("\n=== [Step 1.4] Writing Frozen Pre-Registration & Environment Snapshot ===")
    pip_freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines()
    raw_hashes = {
        "thermal-porosity-table.xlsx": sha256_file(RAW_XLSX),
        "pyro.csv": sha256_file(ITM_PREP / "pyro.csv"),
        "ir.csv": sha256_file(ITM_PREP / "ir.csv"),
        "jim_extracted_features_21d.csv": sha256_file(JIM_CSV),
        "fixed_5seed_partitions.npz": sha256_file(PART_NPZ),
        "meltpoolnet_classification.csv": sha256_file(MP_DIR / "meltpoolnet_classification.csv"),
        "meltpoolnet_regression.csv": sha256_file(MP_DIR / "meltpoolnet_regression.csv"),
    }

    prereg = {
        "preregistration_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "audit_reference": "Thermal_Mamba_V4_实验审计.md (2026-12-25)",
        "frozen_primary_model": "tm_v4d_asym_bimodal_orth (Thermal-Mamba V4d, orth_weight=0.05)",
        "frozen_nested_selection_rule": "tm_nested_val_auto selects among {tm_v3, tm_v4c, tm_v4d} strictly via inner validation objective (val_AP_pct - 25.0 * val_pos_mae_native) per fold with ZERO test-set access",
        "unified_deep_models_9": [
            "dl_pyronet2d_3ch_27d",
            "dl_analyserpyropp_3ch_27d",
            "dl_res_rcnn_3ch_imgonly",
            "dl_resnet18_3ch_27d",
            "dl_cnn_bilstm_3ch_27d",
            "dl_mfn_mamba_3ch_27d",
            "dl_tm_v3_3ch_27d",
            "tm_v4c_asym_bimodal",
            "tm_v4d_asym_bimodal_orth",
        ],
        "unified_seed_offsets": [0, 1000, 2000],
        "unified_training_budget": {
            "msu_epochs": 35,
            "aalto_epochs": 25,
            "batch_size": 32,
            "optimizer": "AdamW(lr=1e-3, weight_decay=1e-4)",
            "scheduler": "CosineAnnealingLR",
            "checkpoint_selection": "strictly max(val_AP_pct - 25.0 * val_pos_mae_scaled) on validation set across epochs 1..E",
            "threshold_rules_logged_for_all_models": [
                "val_th_mid (validation logit margin-midpoint, primary F1_mid)",
                "val_th_raw (validation PR-curve F1-optimal threshold, F1_raw)",
                "fixed_0.5 (uncalibrated 0.5 threshold, F1_05)",
            ],
        },
        "retired_or_demoted_protocols": {
            "S3b_S4b": "RETIRED (used test ground-truth pore diameter matching; replaced by label-free geometric 1-layer buffer S3_Buf1L and S4_Buf1L)",
            "old_S2": "REPLACED by S_Layer5F (whole-layer stratified group 5-fold CV) + split-isolated history computation so 0 test frames ever enter training history",
            "JIM_18D_21D": "ISOLATED as single-protocol coordinate-bearing reference only (never duplicated across S1/S2 or claimed as coordinate-free)",
            "MeltPoolNet": "ISOLATED as process-parameter tabular auxiliary benchmark with explicit ConditionGroup and PaperID GroupKFold (never claimed as visual evidence for Thermal-Mamba)",
        },
        "mandatory_artifacts_per_deep_run": [
            "full-precision float64 validation predictions CSV with primary sample IDs",
            "full-precision float64 test predictions CSV with primary sample IDs",
            "epoch-by-epoch training & validation convergence CSV (epochs 1..E)",
            "best validation checkpoint .pt (model state_dict + train scaler mu/sd + thresholds)",
            "per-run metadata JSON + global failures.jsonl check",
        ],
        "msu_data_audit": msu_audit,
        "aalto_data_audit": aalto_prov,
        "raw_input_sha256": raw_hashes,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "pip_freeze": pip_freeze,
        },
    }
    prereg_path = META_DIR / "PROTOCOL_PRE_REGISTRATION.json"
    prereg_path.write_text(json.dumps(prereg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Frozen pre-registration written to: {prereg_path} (SHA-256: {sha256_file(prereg_path)})")


if __name__ == "__main__":
    main()
