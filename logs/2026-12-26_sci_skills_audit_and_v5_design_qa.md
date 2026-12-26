# 2026-12-26 服务器全量零泄漏实验（3,339 Runs）验收、SCI-Skills 短板审查与 Thermal-Mamba V5 架构设计记录

## 用户请求
1. “现在连接服务器看看所有实验的情况。”
2. “使用SCI- SKills，对所有结果进行审查，探究出模型相比于基线还有哪些不足，设计出全新的thermal_mamba V5”

## 执行与核查闭环摘要
1. **服务器 `audited_suite_20261225` 全量完结验收与本地同步**：
   - 核实服务器于 `2026-12-26 13:39` 生成 `GPU_ALL_DONE`，全套 **3,339 次**零泄漏实验（`msu_tabular` 1,038 + `aalto_tabular` 324 + `meltpoolnet_tabular` 360 + `msu_deep` 1,221 + `aalto_deep` 396）全部 `0` 报错通过 `Step 4` 无损 `float64` 重算核验（`max_ap_diff = 0.0`, `max_f1_diff = 0.0`, `max_mae_diff <= 2.27e-13`）。
   - 将 `final_audited_summaries/`、`verification_report_full.csv`、`hardware_efficiency_profile.csv`、`gpu_hardware_profile.log` 与 `step4_full_verification.log` 同步回本地仓库（不含任何服务器凭据或 `.pt` 大权重）。
2. **基于 `SCI-Skills (v3.0.2)` 双专家契约的全维度短板与根因取证**：
   - 调用 `sci-skills` 总控、`sci-skills-statistical-reporting`（以独立折/构件为单元完成精确符号翻转置换检验与 Wilcoxon 检验，输出 `v4_deficiency_paired_tests.csv`）与 `sci-skills-presubmission-review` 进行无死角审查。
   - 锁定 `TM-V3 / V4` 相对强基线的四大实测病灶：
     1. **未居中静态框坐标泄漏、纵向条纹极值噪声与物理特征被覆盖**：纯表格 `XGB-27D (86.35%) / RF-27D (84.09%)` 与拼接式 `CNN-BiLSTM (90.25%)` 在 `MSU S3` 上显著高于 `TM-V3 (70.29%) / V4d (71.34%)`，跨整层 `S_Layer5F` 上 `V4d (56.08%)` 落后 `ResNet-18 (85.01%)`。
     2. **`asym_route` 一刀切硬删旁轴红外特征导致首层检出崩塌**：原始物理核查证实 MSU 首层微孔（`wall - sub = -49.7 °C`，`Area = 898, Ecc = 0.39`）与稳态折返大孔（`wall - sub = +215.4 °C`，`Area = 351, Ecc = 0.68`）同轴形态异常方向相反；`V4b/c/d` 硬切 `phys[:, :19]` 使 `S3 Fold 1` 检出从 `27/44`（`V4a`）跌至 `7–10/44`。
     3. **负样本 `Hurdle` 乘积损失引发 `pi_bulk ≈ y_prob` 寄生坍缩与毫米双峰区间跨数据集失配**：`95.5%` 负样本上的 `probs.detach() * pred_sizes` 迫使低分类概率阳性帧孔径坍缩至 `0.14–0.21 mm`，导致 `MSU S4` 回归误差较 `TM-V3` 劣化 `5.3×`（`146.3 vs 27.7 µm`，`0:5` 全败，`p=0.0625`）、`S4_Buf1L` 达 `228.7 µm`（vs `CNN-BiLSTM 52.2 µm`），且 `Aalto Build 2` 因 `0.48` 毫米硬上限失配导致 `MAE = 112.1`（vs `TM-V3 58.9`）。
     4. **625-Token 四次串行一维扫描与双任务单快照冲突**：单帧延迟 `6.27 ms`（较 `CNN-BiLSTM 1.30 ms` 慢 `4.8×`），且单一 `val_obj` 早停引起双任务折中与极低阳性率域（`Aalto Build 0`、`MSU Fold 8`）误报偏高。
3. **完成 `Thermal-Mamba V5` 架构设计与 `M3` 阶段正式验收**：
   - 设计五大 `1:1` 闭环模块：`M1 DPC-Stem`（列向去条纹 + 相变质心平移对齐 `128×128`）、`M2 B2D-CSM + PAAP`（`(4B, 256, 24)` 批融合四向二维十字 Mamba + 相变锚定二阶注意力池化）、`M3 PTH + ZLA-FiLM`（受保护物理干路 + 零初始化低秩稀疏跨源热沉门控）、`M4 PC-QDS Head`（零负例耦合 + 仅训练集正例分位数锚定条件回归头）、`M5 DDC + SG-VC`（解耦双最优权重锁定 + 验证集负尾特异性保护温度校准与先验不变 LLR），完整方案归档于 `docs/03_experiments/audited_suite_20261225/SCI_SKILLS_AUDIT_AND_TM_V5_DESIGN.md`。
