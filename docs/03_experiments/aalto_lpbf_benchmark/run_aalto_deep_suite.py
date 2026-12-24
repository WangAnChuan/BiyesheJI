#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aalto LPBF OT+PB Zero-Leakage Deep Learning & Thermal-Mamba GPU Suite
Server directory: /root/autodl-tmp/aalto_lpbf_benchmark/

100% architecture parity with MSU main benchmark (imports verified classes directly from
baselines_clean_20261220 & tm_v4_sci_20261221):
  - 7 Phase-2 fair baselines: PyroNet-2D, AnalyserPyro++, Res-RCNN (img-only),
    CNN-BiLSTM, ResNet-18, MFN-Mamba, Thermal-Mamba V3
  - 2 Proposed V4 models: Thermal-Mamba V4c (asym+bimodal), Thermal-Mamba V4d (+orth)
  - 3 Zero-leakage protocols: A1 (Random 5F), A2 (Contiguous Block 10F), A3 (Leave-One-Build-Out 3F)
  - Total: 9 models x 18 folds = 162 GPU runs (~65-75 min on RTX 3090 @ 25 epochs)
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "42")
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import sys, json, time, math, random, argparse, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit, expit

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, mean_absolute_error

sys.path.insert(0, "/root/autodl-tmp/baselines_clean_20261220")
sys.path.insert(0, "/root/autodl-tmp/tm_v4_sci_20261221")

from run_clean_baselines import (
    set_all_seeds, fit_apply_scaler,
    PyroNet2D_Clean, AnalyserPyroPP_Clean, ResRCNN_Clean,
    ResNet18_Clean, CNNBiLSTM_Clean, MFNMamba_Clean, ThermalMambaV3_Clean,
    StableFocalMultiTaskLoss,
)
from run_tm_v4_sci_suite import (
    ThermalMambaV4, CalibratedMultiTaskLoss, select_val_threshold_midpoint
)

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path("/root/autodl-tmp/aalto_lpbf_benchmark")
CACHE_PT = ROOT / "aalto_ot_pb_cache_128.pt"
RES_DIR = ROOT / "deep_results"
SUM_DIR = ROOT / "summary"
SEV_SCALE = 3.0  # Maps Aalto y_sev [0.0045, 0.3013] -> [0.0135, 0.904], matching bounded [0.02, 1.20] heads!


def build_splits_from_cache(cache):
    from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
    y = cache["y"].numpy()
    blk = cache["block_id"].numpy()
    bld = cache["build_idx"].numpy()
    tasks = []

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fi, (tr_val, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=100 + fi)
        tr_sub, va_sub = next(sss.split(np.zeros(len(tr_val)), y[tr_val]))
        tasks.append(("A1_Random5F", fi, tr_val[tr_sub], tr_val[va_sub], te))

    for k in range(10):
        te = np.where(blk == k)[0]
        va_blk = (k + 1) % 10
        while np.sum(y[blk == va_blk]) == 0:
            va_blk = (va_blk + 1) % 10
        va = np.where(blk == va_blk)[0]
        tr = np.where((blk != k) & (blk != va_blk))[0]
        tasks.append(("A2_Block10F", k, tr, va, te))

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
        tasks.append(("A3_LOBO3F", b, tr, va, te))

    return tasks


def make_model(model_name, dev):
    if model_name == "dl_pyronet2d_3ch_27d":
        return PyroNet2D_Clean(in_channels=3, phys_dim=27, head_kind="bounded").to(dev), "v3"
    elif model_name == "dl_analyser_pp_3ch_27d":
        return AnalyserPyroPP_Clean(in_channels=3, phys_dim=27, head_kind="bounded").to(dev), "v3"
    elif model_name == "dl_res_rcnn_3ch_imgonly":
        return ResRCNN_Clean(in_channels=3, phys_dim=0, head_kind="bounded").to(dev), "v3"
    elif model_name == "dl_cnn_bilstm_3ch_27d":
        return CNNBiLSTM_Clean(in_channels=3, phys_dim=27, head_kind="bounded").to(dev), "v3"
    elif model_name == "dl_resnet18_3ch_27d":
        return ResNet18_Clean(in_channels=3, phys_dim=27, head_kind="bounded").to(dev), "v3"
    elif model_name == "dl_mfn_mamba_3ch_27d":
        return MFNMamba_Clean(in_channels=3, phys_dim=27, head_kind="bounded").to(dev), "v3"
    elif model_name == "dl_thermal_mamba_v3_3ch_27d":
        return ThermalMambaV3_Clean(in_channels=3, phys_dim=27).to(dev), "v3"
    elif model_name == "tm_v4c_asym_bimodal":
        return ThermalMambaV4(in_channels=3, coax_dim=19, total_phys_dim=27, use_meanmax=True, asym_route=True, bimodal_head=True).to(dev), "v4c"
    elif model_name == "tm_v4d_asym_bimodal_orth":
        return ThermalMambaV4(in_channels=3, coax_dim=19, total_phys_dim=27, use_meanmax=True, asym_route=True, bimodal_head=True).to(dev), "v4d"
    else:
        raise ValueError(f"Unknown model: {model_name}")


def eval_loader(model, kind, loader, dev):
    model.eval()
    probs, sevs = [], []
    with torch.no_grad():
        for xb, fb, _, _ in loader:
            xb, fb = xb.to(dev), fb.to(dev)
            if kind == "imgonly":
                lg, sv = model(xb)
            elif kind in ("v4c", "v4d"):
                lg, sv, _ = model(xb, fb)
            else:
                lg, sv = model(xb, fb)
            probs.append(torch.sigmoid(lg).cpu().numpy())
            sevs.append((sv.cpu().numpy()) / SEV_SCALE)
    return np.clip(np.concatenate(probs), 1e-6, 1.0 - 1e-6), np.concatenate(sevs)


def train_one(model_name, proto, fold, tr, va, te, cache, epochs=25, batch_size=32, lr=1e-3, dev=None, seed=42):
    t0 = time.time()
    set_all_seeds(seed)
    imgs = cache["imgs"]  # float16 (N,3,128,128)
    feats = cache["feats_27d"].numpy()
    y = cache["y"].numpy().astype(np.float32)
    sev = (cache["y_sev"].numpy() * SEV_SCALE).astype(np.float32)

    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler()
    X_tr_f = np.clip(sc.fit_transform(feats[tr]), -6.0, 6.0).astype(np.float32)
    X_va_f = np.clip(sc.transform(feats[va]), -6.0, 6.0).astype(np.float32)
    X_te_f = np.clip(sc.transform(feats[te]), -6.0, 6.0).astype(np.float32)

    tr_ds = TensorDataset(imgs[tr].float(), torch.from_numpy(X_tr_f), torch.from_numpy(y[tr]), torch.from_numpy(sev[tr]))
    va_ds = TensorDataset(imgs[va].float(), torch.from_numpy(X_va_f), torch.from_numpy(y[va]), torch.from_numpy(sev[va]))
    te_ds = TensorDataset(imgs[te].float(), torch.from_numpy(X_te_f), torch.from_numpy(y[te]), torch.from_numpy(sev[te]))

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False)

    model, kind = make_model(model_name, dev)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    if kind == "v4c":
        crit = CalibratedMultiTaskLoss(alpha=0.55, gamma=1.5, label_smooth=0.02, logit_l2=5e-4, reg_weight=2.0, hurdle_weight=0.2, orth_weight=0.0)
    elif kind == "v4d":
        crit = CalibratedMultiTaskLoss(alpha=0.55, gamma=1.5, label_smooth=0.02, logit_l2=5e-4, reg_weight=2.0, hurdle_weight=0.2, orth_weight=0.05)
    else:
        crit = StableFocalMultiTaskLoss(alpha=0.55, gamma=2.0)

    opt = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_score = -1.0
    best_state = None
    best_ep = 0

    for ep in range(1, epochs + 1):
        model.train()
        for xb, fb, yb, sb in tr_loader:
            xb, fb, yb, sb = xb.to(dev), fb.to(dev), yb.to(dev), sb.to(dev)
            opt.zero_grad(set_to_none=True)
            if kind == "imgonly":
                lg, sv = model(xb)
                loss = crit(lg, sv, yb, sb)
            elif kind in ("v4c", "v4d"):
                lg, sv, cos_orth = model(xb, fb)
                loss = crit(lg, sv, cos_orth, yb, sb)
            else:
                lg, sv = model(xb, fb)
                loss = crit(lg, sv, yb, sb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        p_va, _ = eval_loader(model, kind, va_loader, dev)
        va_ap = average_precision_score(y[va], p_va) if np.sum(y[va] == 1) > 0 else 0.0
        if va_ap > best_score:
            best_score = va_ap
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    p_va, _ = eval_loader(model, kind, va_loader, dev)
    th_mid, th_raw = select_val_threshold_midpoint(y[va], p_va)
    p_te, s_te = eval_loader(model, kind, te_loader, dev)

    yt = y[te].astype(int)
    st = cache["y_sev"].numpy()[te]
    ap = float(average_precision_score(yt, p_te) * 100) if yt.sum() > 0 else None
    roc = float(roc_auc_score(yt, p_te) * 100) if (yt.sum() > 0 and yt.sum() < len(yt)) else None
    f1_mid = float(f1_score(yt, (p_te >= th_mid).astype(int), zero_division=0))
    f1_raw = float(f1_score(yt, (p_te >= th_raw).astype(int), zero_division=0))
    f1_05 = float(f1_score(yt, (p_te >= 0.5).astype(int), zero_division=0))
    pos = yt == 1
    pos_mae = float(mean_absolute_error(st[pos], s_te[pos]) * 1000.0) if pos.sum() > 0 else None

    return {
        "model": model_name, "protocol": proto, "fold": int(fold), "seed": int(seed),
        "params_m": round(params_m, 4), "best_epoch": int(best_ep),
        "val_ap": round(best_score * 100, 2), "val_th_mid": round(th_mid, 4), "val_th_raw": round(th_raw, 4),
        "pr_auc": round(ap, 2) if ap is not None else None,
        "roc_auc": round(roc, 2) if roc is not None else None,
        "f1_mid": round(f1_mid, 4), "f1_raw": round(f1_raw, 4), "f1_05": round(f1_05, 4),
        "pos_mae_milli": round(pos_mae, 2) if pos_mae is not None else None,
        "seconds": round(time.time() - t0, 2),
        "y_true": yt.tolist(), "y_prob": np.round(p_te, 5).tolist(),
        "sev_true": np.round(st, 5).tolist(), "sev_pred": np.round(s_te, 5).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--models", nargs="+", default=[
        "dl_pyronet2d_3ch_27d", "dl_analyser_pp_3ch_27d", "dl_res_rcnn_3ch_imgonly",
        "dl_cnn_bilstm_3ch_27d", "dl_resnet18_3ch_27d", "dl_mfn_mamba_3ch_27d",
        "dl_thermal_mamba_v3_3ch_27d", "tm_v4c_asym_bimodal", "tm_v4d_asym_bimodal_orth"
    ])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run-cpu", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cpu" if args.dry_run_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[AALTO DEEP SUITE] Device={dev} | Epochs={args.epochs} | Models={len(args.models)}")
    RES_DIR.mkdir(parents=True, exist_ok=True)
    SUM_DIR.mkdir(parents=True, exist_ok=True)

    cache = torch.load(CACHE_PT, map_location="cpu")
    tasks = build_splits_from_cache(cache)

    if args.dry_run_cpu:
        # Verify ALL 9 models instantiate cleanly, and run 1-epoch forward/backward on 2 CPU-safe models
        for m in args.models:
            mdl, kind = make_model(m, dev)
            pm = sum(p.numel() for p in mdl.parameters()) / 1e6
            print(f"[INIT OK] {m:30s} | kind={kind:3s} | params={pm:.4f}M")
        proto, fold, tr, va, te = [t for t in tasks if t[0] == "A3_LOBO3F"][0]
        for m in ["dl_pyronet2d_3ch_27d", "dl_cnn_bilstm_3ch_27d"]:
            r = train_one(m, proto, fold, tr[:64], va[:32], te[:32], cache, epochs=1, batch_size=32, dev=dev, seed=42)
            print(f"[DRY-RUN OK] {m} | {proto}_{fold} | AP={r['pr_auc']}% F1mid={r['f1_mid']} PosMAE={r['pos_mae_milli']} ({r['seconds']}s)")
        return

    if args.smoke:
        tasks = [t for t in tasks if t[0] == "A3_LOBO3F"][:1]
        args.epochs = 2

    jobs = [(m, t) for m in args.models for t in tasks]
    total = len(jobs)
    t_start = time.time()
    for idx, (m, (proto, fold, tr, va, te)) in enumerate(jobs, 1):
        out_f = RES_DIR / f"{m}_{proto}_{fold}.json"
        if out_f.exists() and not args.smoke:
            print(f"[{idx}/{total}] SKIP {out_f.name}")
            continue
        r = train_one(m, proto, fold, tr, va, te, cache, epochs=args.epochs, batch_size=args.batch_size, dev=dev, seed=42 + fold)
        if not args.smoke:
            with open(out_f, "w") as f:
                json.dump(r, f)
        print(f"[{idx}/{total}] {m}_{proto}_{fold} | AP={r['pr_auc']} F1(mid)={r['f1_mid']:.4f} F1(0.5)={r['f1_05']:.4f} PosMAE={r['pos_mae_milli']} ({r['seconds']:.1f}s)", flush=True)

    if not args.smoke:
        (RES_DIR / "DONE").write_text(f"Completed {total} runs in {time.time()-t_start:.1f}s\n")
        print(f"[COMPLETE] Finished {total} runs in {time.time()-t_start:.1f}s!")


if __name__ == "__main__":
    main()
