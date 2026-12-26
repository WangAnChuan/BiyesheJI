# Research Progress, Audited 3-Seed Findings & Roadmap

Last updated: **2026-12-26 13:45 (UTC+8)**  
Canonical Audited Experiment Suite: **[`docs/03_experiments/audited_suite_20261225/`](audited_suite_20261225/)** (`3,339` verified runs across MSU Ti-6Al-4V DED, Aalto 316L LPBF, and MeltPoolNet; `0` failures; `0.0` AP/F1 recompute drift).

---

## 1. Independent Forensic Audit Resolution (`audited_suite_20261225`)

Following the independent forensic audit (`Thermal_Mamba_V4_实验审计.md`), the entire experimental pipeline was rebuilt from raw SHA-256-locked source files under pre-registered configuration [`PROTOCOL_PRE_REGISTRATION.json`](audited_suite_20261225/metadata/PROTOCOL_PRE_REGISTRATION.json):

1. **Zero Cross-Split Historical Features**: Removed global pre-split intra-layer 5-frame differences; `assemble_split_isolated_features` computes intra-layer causal history strictly inside each split (`cross_split_history_frames = 0` across all 42 MSU folds), and whole-layer grouped 5-fold CV (`S_Layer5F`, `0` layer overlap) replaces random-frame splits in deep generalization benchmarks.
2. **Zero Test-Truth Filtering**: Retired `S3b / S4b` (which filtered duplicate diameters using test-set pore sizes) in favor of pure geometric **label-free 1-layer physical buffer protocols `S3_Buf1L` (10 folds) and `S4_Buf1L` (6 folds)** enforcing `|L_a - L_b| >= 2` across `train / val / test` (`uses_test_truth = False`).
3. **Validation Stability (`val_pos >= 4`) & Zero-Positive Fold-8 FAR**: Deterministic nearest-block validation selection guarantees `val_pos >= 4` on every fold without reading test labels, and zero-positive `Fold 8 (B8)` false-alarm rate (`FAR%`) is explicitly reported for every model.
4. **Lossless IEEE-754 `float64` Serialization (`0.0` Recompute Drift)**: All `3,339` runs save full-precision `float64` validation and test per-sample prediction CSVs with primary sample IDs (and `.pt` best weights + per-epoch convergence logs for all `1,617` GPU deep runs). Independent verification via `step4_verify_and_summarize.py --mode full` with `float_precision="round_trip"` confirmed **`max_ap_recompute_diff_pct = 0.0`**, **`max_f1_recompute_diff = 0.0`**, and **`max_mae_recompute_diff <= 2.27e-13`**.
5. **Symmetric 3-Seed Evaluation & Zero-Test-Peek Nested Selection (`tm_nested_val_auto`)**: All 9 primary deep models were evaluated across **3 random seeds (`+0, +1000, +2000`)** under identical epochs (`35` MSU / `25` Aalto), identical validation objective (`val_AP_pct - 25 * val_pos_mae_scaled`), and identical thresholds (`F1_mid`, `F1_raw`, `F1_05`), plus inner-validation-only `TM-Nested-Auto` selecting among `{TM-V3, TM-V4c, TM-V4d}` strictly via `val_obj`.

---

## 2. Headline Audited 3-Seed Results (`3,339` Total Runs)

### 2.1 MSU Ti-6Al-4V DED (`1,038` Tabular + `1,221` GPU Deep Runs)
- **Coordinate-Free `27D` Descriptors Rescue Cross-Layer Detection**: `3D` summary stats collapse on `S3 / S3_Buf1L / S_Layer5F` (`PoolAP 15.3%–37.8%`), whereas coordinate-free `27D` thermal descriptors lift tree baselines to `80.4%–86.4%` (`S3`) and `82.7%–84.2%` (`S3_Buf1L`), with `< 4.8 µm` sensitivity across three Frame-44 conflict treatments.
- **58%–73% Cross-Regime Pore Sizing Error Reduction (3-Seed Mean ± SD)**:
  - External deep baselines (`PyroNet-2D`, `AnalyserPyro++`, `Res-RCNN`, `ResNet-18`, `CNN-BiLSTM`, `MFN-Mamba`): `S3` `428.9–506.7 µm`, `S3_Buf1L` `441.1–527.9 µm`, `S_Layer5F` `383.3–474.7 µm` (`B1` micro-pore MAE `586.6–694.8 µm`).
  - **`Thermal-Mamba V4d`**: `S3` **`162.2 ± 14.6 µm`**, `S3_Buf1L` **`166.6 ± 10.6 µm`**, `S_Layer5F` **`132.6 ± 8.8 µm`**.
  - **`TM-Nested-Auto` (zero test peeking)**: `S3` **`161.0 ± 1.4 µm`**, `S3_Buf1L` **`163.4 ± 21.3 µm`**, `S_Layer5F` **`135.8 ± 9.3 µm`**.
- **Forward Chronological Extrapolation (`S4`)**: **`TM-V4d`** achieves **#1 `PoolAP = 89.3 ± 3.2%`** (and `0.45%` Fold-8 FAR), while **`TM-Nested-Auto`** achieves **#1 `MeanAP = 96.7 ± 2.0%`** (`PoolAP = 87.1 ± 5.9%`). On steady-state-only `S4` sizing, single-mode `TM-V3` achieves **#1 `PosMAE = 27.7 ± 6.0 µm`**, transparently illustrating the bimodal vs single-mode steady-state variance trade-off.

### 2.2 Aalto 316L LPBF (`324` Tabular + `396` GPU Deep Runs across 3 Independent Builds)
- **Intra-Build Block Generalization (`A2_IntraBuildBlock10F`, 3-Seed Mean ± SD)**:
  - **`TM-V4d`** leads `PoolAP` (**`93.81 ± 1.30%`**) and `ThCtrAP` (**`90.97 ± 2.09%`**) with `PosMAE = 22.87 ± 3.42` (exact paired Wilcoxon $p = 0.0039 \sim 0.0234$ against all 6 external deep baselines across $n=9$ positive blocks); **`TM-Nested-Auto`** achieves **#1 `PosMAE = 22.77 ± 2.57`** (`PoolAP = 91.21 ± 2.38%`).
- **Unseen-Build Leave-One-Build-Out (`A3_LOBO3F`, 3-Seed Mean ± SD & Per-Build Sweep)**:
  - All 12 tabular + external deep baselines stall at `MeanAP = 38.3%–46.5%`, `PoolAP = 28.3%–33.2%`, `F1_mid = 0.063–0.253`.
  - **`TM-V4d`** jumps to **`MeanAP = 62.01 ± 4.00%` (#1 on Build 0 `26.18%`, Build 1 `65.72%`, and Build 2 `94.14%` simultaneously!)**, **`ThCtrAP = 71.05 ± 17.25%`**, and `F1_mid = 0.623 ± 0.087`; **`TM-Nested-Auto`** achieves **`PoolAP = 52.89 ± 11.41%` (#1)** and **`F1_mid = 0.646 ± 0.097` (#1)**.

### 2.3 MeltPoolNet Audited Grouping Benchmark (`360` Folds, `0` Skipped Columns)
- Eliminating exact duplicate operating conditions (`CondGroup5F`, `0` train-test duplicate rows) preserves high interpolation accuracy (`MacroF1 = 82.7%`, depth/width `XGB MAE = 33.4 / 50.1 µm`), whereas cross-literature `PaperGroup5F` (`MacroF1 <= 46.9%`) and cross-alloy `MaterialGroup5F` (`MacroF1 <= 45.2%`) collapse sharply.

### 2.4 Real-Time Hardware Efficiency (Uncontended RTX 3090, LENS Period = `150 ms`)
- **`Thermal-Mamba V4d`**: **`0.4546M` parameters** (`24.8×` smaller than `ResNet-18`), **`6.273 ms`** single-frame (`B=1`) latency, **`5,088.9 FPS`** (`B=32`), providing a **`23.9×` real-time safety margin**.
