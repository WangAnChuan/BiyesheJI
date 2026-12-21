# Research Progress, Verified Findings & Roadmap

Last updated: **2026-12-21 18:55 (UTC+8)**  
Target: **SCI Q1 Journal** (*Additive Manufacturing* / *Journal of Intelligent Manufacturing* / *Knowledge-Based Systems* / *Journal of Manufacturing Systems*), with the undergraduate thesis as a stage milestone.

---

## 1. Legacy Code & Data Audit (7 Bugs Found & Fixed)

Before running any publishable experiments, 10 historical server scripts were audited line-by-line. Seven critical bugs were discovered and fixed in `baselines_clean_20261220/run_clean_baselines.py`:

1. **In-sample leakage mislabeled as "5-Fold CV"** (`run_reproduce_non_guo_benchmarks.py:717-721`): fit and predicted on the same 71 pores (`MAE=0.0002 mm`). Discarded and re-implemented cleanly.
2. **Wrong ±45° diagonal center** (`run_reproduce_non_guo_benchmarks.py:134-136`): Balaraman diagonals passed through image center instead of `(r_max, c_max)`. Fixed via `np.diagonal(..., offset=c_max-r_max)` and `fliplr`.
3. **Test-set oracle threshold & global z-score leak** (`run_sota_models_5seed.py`, `run_rigorous_5seed_suite.py`): replaced with strictly train-only scaling and val-only threshold selection.
4. **Label noise on Frame 44** (`reproduce_cirp2020.py:113-114`): negative Frame 44 (`Label=0, Size=0.237275`) was flipped into positive (`72` instead of `71`). Cleaned to `0.0` in `pilot_multimodal_cache_v2_causal.pt`.
5. **Double class-imbalance weighting** (`run_reproduce_jim_audit.py:258,263`): applied SMOTE (1:1) AND `scale_pos_weight=21.0` simultaneously. Removed double-weighting.
6. **Unique pore diameter count off-by-one** (`run_thermal_mamba_clean.py:450`, `run_revision2.py:140`): counted `0.0` yielding `55` instead of `54`. Fixed to `d[y == 1]`.
7. **Incomplete duplicate-diameter removal in `S3b/S4b`** (`run_thermal_mamba_clean.py`, `run_revision2.py`): stripped overlapping diameters from `train` only, leaving them in `val`. Fixed to strip from **both** `train` and `val` and re-select `val` with `val_pos >= 1` (verified `0` overlap in `split_audit_baselines.csv` and `split_audit_v4.csv`).

---

## 2. Clean Baseline Suite (`baselines_clean_20261220`) — 1,752 / 1,752 DONE

- **Scope**: 46 configs across Phase 1 (34 tabular Two-Part Hurdle configs: `LR/RF/HGB/XGB/LGB/CatBoost` × `{3d, 19d, 27d, bala16}` + clean `jim18/jim21`), Phase 2 (7 fair deep models on identical `3ch + 27D` bounded `[0.02, 1.20]` mm, 35 epochs, `tta=False`), and Phase 3 (5 scientific controls: ReLU controls, `19D` coax-only controls, `1ch+3D` anchor).
- **Key Findings**:
  - **Thermal-Mamba V3** ranked **#1 in PosMAE across ALL 5 protocols** among fair deep models:
    - `S3`: `337.9 µm` (`Bk13 MAE: 20.9 µm`), `S3b`: `349.8 µm` (`Bk13 AP: 97.9%`), `S4`: `27.7 µm`, `S4b`: `67.5 µm` (**53% lower** than #2 `CNN-BiLSTM 143.6 µm`), `S2`: `25.5 µm`, and #1 in `S4b PoolAP (84.5%)`.
  - **Strongest Deep Competitor**: `CNN-BiLSTM (0.118M)` led raw `PoolAP` (`S3 82.3%`, `S3b 77.9%`, `S4 87.9%`, `S2 95.2%`).
  - **Tabular Memorization Proof (`S4 -> S4b`)**: Removing duplicate diameters caused GBDT PosMAE to explode **12–46×** (`tab_hgb_27d`: `3.3 -> 151.2 µm`), proving tabular trees rely heavily on lookup memorization.
  - **Calibration Root-Cause Diagnostics** (`fair_calibration_diagnostic.csv`):
    1. `TM-V3`'s low `S4 PoolF1 (0.480)` was purely a PR-curve upper-edge threshold cliff (`val_th = 0.79/0.87/0.83` rejecting all positives on Folds 5–7 despite `AP=100%`). With fixed `th=0.5`, `TM-V3` jumped to **`0.8571` (#1 of all 7 deep models)**.
    2. `TM-V3`'s low `S3 PoolAP (61.8%)` was cross-fold prevalence shift (`2.0%` in Fold 1 vs `5.1%` in Folds 2–10). With 100% val-only logit centering (`logit(p) - logit(val_th)`), `TM-V3` jumped **`61.79% -> 78.56%`**, beating `CNN-BiLSTM (61.20%)`.
    3. `19D vs 27D` ablation: adding off-axis IR improved `S4 PosMAE` on `4/5` steps for both `TM-V3 (-21.2 µm)` and `AnalyserPyro++ (-95.9 µm)`, while hurting or tying detection AP — motivating **Asymmetric Task Routing** in V4.

---

## 3. Thermal-Mamba V4 SCI Suite (`tm_v4_sci_20261221`) — 280 / 280 DONE (Zero Errors, 12,499.6s)

### 3.1 Ablation Ladder Summary (Seed 0, 37 folds/model)

| Protocol | `TM-V3` (Base) | `v4a` (MeanMax+Calib) | `v4b` (+AsymRoute) | `v4c` (+Bimodal) | `v4d` (+Orth) | Best V4 Gain vs V3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **S3 PosMAE (µm)** | 337.9 | 183.4 | 166.0 | 170.8 | **163.9** | **-51.5%** (`v4d`, Max err `470 µm`) |
| **S3 PoolAP / ThCtrAP (%)** | 61.8 / 78.6 | 48.0 / **77.0** | 55.9 / 49.5 | **64.8** / 52.0 | 57.4 / 57.8 | `v4c` PoolAP +3.0 pts; `v4a` F1mid **0.650** |
| **S3b PosMAE (µm)** | 349.8 | 192.3 | 186.8 | **175.0** | 210.6 | **-50.0%** (`v4c`), `MeanAP 94.7%` |
| **S4 PoolAP / MeanAP (%)** | — | 84.2 / 95.4 | 84.3 / 95.0 | 76.3 / 95.4 | **87.9 / 98.3** | `v4d` ties `CNN-BiLSTM (87.9%)`, `v4a` F1mid **0.842** |
| **S4 PosMAE (µm)** | **27.7** | 85.8 (Med **22.6**) | 112.6 | 145.8 | 84.2 (Med 39.6) | ⚠️ V3 remains lower in mean MAE |
| **S4b PosMAE (µm)** | **67.5** | 245.4 (Med 64.1) | 255.9 | 246.3 (Med 76.9) | 278.3 (Med 75.6) | ⚠️ Regression on 1–2 extreme Step-5 pores |
| **S2 PosMAE (µm)** | 25.5 | **23.0** (Max 120) | 47.8 | 32.0 | 29.4 | **-9.8%** (`v4a`, `PoolAP 93.5%`, `ThCtrAP 94.7%`) |

### 3.2 Multi-Seed Stability (`S3`, `S4`, `S4b`)

| Model | Protocol | Seeds | PoolAP (Mean±Std) | ThCtrAP (Mean±Std) | F1_mid (Mean±Std) | PosMAE µm (Mean±Std) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `tm_v4c_asym_bimodal` | **S3** | 3 | 62.53±1.99 | 56.86±4.66 | 0.5599±0.0743 | **169.2±9.0** |
| `dl_cnn_bilstm_3ch_27d` | **S3** | 2* | 84.69±7.67 | 77.37±11.47 | 0.7379±0.1414 | 435.3±6.8 |
| `dl_pyronet2d_3ch_27d` | **S3** | 2* | **88.79±0.34** | 74.37±10.65 | 0.6129±0.0004 | 440.4±6.2 |
| `tm_v4c_asym_bimodal` | **S4** | 3 | 78.54±3.41 | 81.69±0.67 | **0.8305±0.0239** | 169.9±48.5 |
| `dl_cnn_bilstm_3ch_27d` | **S4** | 2* | **89.92±1.83** | **88.56±3.22** | **0.8305±0.0255** | **59.3±3.5** |
| `dl_pyronet2d_3ch_27d` | **S4** | 2* | 82.71±1.74 | 88.49±0.75 | **0.8918±0.0041** | 61.6±16.0 |
| `tm_v4c_asym_bimodal` | **S4b** | 3 | 71.66±8.43 | 63.85±3.77 | 0.6880±0.0215 | 253.5±8.4 |
| `dl_cnn_bilstm_3ch_27d` | **S4b** | 2* | **80.92±1.64** | **86.78±5.29** | **0.8305±0.0255** | **46.9±18.2** |
| `dl_pyronet2d_3ch_27d` | **S4b** | 2* | 75.73±10.59 | 73.47±8.15 | 0.7573±0.0104 | 185.2±9.2 |

*\*Note: `CNN-BiLSTM` and `PyroNet-2D` seed-0 runs are stored in `baselines_clean_20261220` and will be merged with seeds 1000 & 2000 for complete 3-seed paired significance tests.*

### 3.3 Hardware Efficiency (RTX 3090, LENS Frame Interval = 150 ms)

- **Thermal-Mamba V4c**: `0.455M` params, `6.88 ms` B=1 latency, `4,743.8 FPS` (B=32), **`21.8×` real-time margin**.
- **Thermal-Mamba V3**: `0.433M` params, `5.76 ms` B=1 latency, `5,527.9 FPS` (B=32), **`26.0×` real-time margin**.
- **CNN-BiLSTM**: `0.118M` params, `1.42 ms` B=1 latency, `22,354.3 FPS` (B=32), `105.6×` margin.

---

## 4. Honest Scientific Assessment & Next Steps

### What We Clearly Won
1. **Cross-Block Pore-Size Generalization (`S3` & `S3b`)**: `Thermal-Mamba V4` (`163.9–175.0 µm`) cuts cross-block PosMAE by **~50% vs `TM-V3` (`338–350 µm`)** and by **~61% vs `CNN-BiLSTM` (`435.3 µm`) and `PyroNet-2D` (`440.4 µm`)**, stably across 3 seeds (`169.2 ± 9.0 µm`).
2. **Calibration & Threshold-Cliff Fix**: Midpoint threshold (`F1_mid`) and val-only logit centering consistently rescued detection F1 across protocols (`S4`: `0.480 -> 0.824–0.842`).
3. **`S4` Forward Detection**: `tm_v4d` reached `MeanAP = 98.3 ± 3.7%` and `PoolAP = 87.9%` (tying `CNN-BiLSTM`).

### What Needs Attention Next (Priority Order)
1. **Merge Seed-0 + Seed-1000 + Seed-2000** for `CNN-BiLSTM`, `PyroNet-2D`, and `TM-V4c` to compute exact 3-seed mean±std and paired Wilcoxon / bootstrap significance tests.
2. **Diagnose the `S4 / S4b` PosMAE Trade-off** (`v4a–v4d` `245–278 µm` vs `TM-V3` `67.5 µm`): inspect `v4_all_folds_raw.csv` to isolate the exact 1–2 Step-5 extreme pores causing the mean blowup while median MAE stayed `64–77 µm`.
3. **Decide Paper Positioning**:
   - Either position **TM-V3 + V4 calibration** vs **TM-V4c/V4d** honestly as a Pareto trade-off (cross-block `S3/S3b` giant-pore generalization vs forward `S4/S4b` bulk-pore precision), OR run a targeted, fast V4.1 fix (e.g., retaining V3's conservative Mean pooling for the regression head while keeping V4's calibrated detection + bimodal prior).
4. **Generate SCI Publication Figures & Three-Line Tables**: Pareto frontier (`PoolAP` vs `PosMAE`), `S4` threshold-cliff diagnostic, ablation ladder bar charts, and hardware latency/FPS comparison.
5. **Shut down remote GPU mode** (since `280/280` is 100% done and backed up locally) to save compute cost until any V4.1 run is explicitly planned.
