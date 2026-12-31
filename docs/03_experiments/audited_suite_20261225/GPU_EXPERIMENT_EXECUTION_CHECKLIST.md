# GPU 实验全量执行清单（Thermal-Mamba V7 终极冲刺版）

> **目的**：一开启 RTX 3090 GPU 即可按阶段无缝开跑，避免盲目全量浪费算力，以“**漏斗式筛选（先测速自检 → 15 分钟初筛 → 复赛定冠 → 3 种子+消融 → 归因可视化 → 同步关机）**”在约 **2.0–2.5 小时** 内一次性打完所有剩余 GPU 实验。

---

## 0. 已完成无需重跑的 GPU 资产（直接复用）

在服务器 `/root/autodl-tmp/audited_suite_20261225/` 下以下零泄漏实验已 100% 完成并通过 `float64` `0.0` 漂移校验，**切勿重复运行**：
- **Step 1–2**：MSU + Aalto 冻结缓存与 6 类浅层表格模型（`RF / XGB / HGB / LR / LGB / CatBoost` 等）。
- **Step 3–4**：9 大深度基线与自家 V3/V4（`PyroNet-2D`、`AnalyserPyro++`、`Res-RCNN`、`ResNet-18`、`CNN-BiLSTM`、`MFN-Mamba`、`TM-V3`、`TM-V4a–V4d`、`tm_nested_val_auto` + 物理对照组），3 种子全量完成。
- **Step 5**：`TM-V5a–V5e` 全量 375 次完成。
- **Step 6**：`TM-V6 Full`（3 种子）+ 4 组减法消融全量 375 次完成，且全部 CSV 已同步到本地。

---

## 1. 开机前置上传清单（预计 1 分钟）

开启 GPU 并确认 SSH 连通后，立即将本地最新 4 个文件上传到 `/root/autodl-tmp/audited_suite_20261225/`：
- [ ] `tm_v7_models.py`（5 个第一性原理候选 + 4 组通用消融）
- [ ] `tm_v7_proposal_models.py`（2 个严格开题脉络候选 + 4 组开题控制变量消融）
- [ ] `step7_run_tm_v7_audited.py`（零泄漏训练/验证/测速/统计主程序）
- [ ] `launch_v7_tournament.sh`（分阶段并行启动脚本，上传后 `chmod +x` 并确保 LF 换行）

---

## 2. 分阶段 GPU 实验矩阵（总计预计 2.0–2.5 小时）

### Stage 0：服务器零泄漏自检 + 无竞争 RTX 3090 硬件测速（必跑，~3 分钟）
- **命令**：`bash launch_v7_tournament.sh preflight`
- **内容**：
  1. 5 项服务器端零泄漏硬断言（划分审计、测试集投毒对 `PLE` / `HL-Gauss` / `prior_logit` 零漂移、真实 MSU+Aalto `B=1 == B=16`、SAM+ProxDDC 端到端冒烟与 `.pt` `0.0` 重载、`float64` 复算 `0.0` 漂移）。
  2. 无竞争单进程 RTX 3090 测速：同台实测全部 7 个 V7 候选与 9 个基线 + V5e + V6 的 `Params(M)`、`Latency(B=1, ms)`、`FPS(B=32)`、`Peak VRAM(MB)`。
- **Go / No-Go 门槛**：
  - [ ] 5/5 零泄漏单元测试全部 PASS；
  - [ ] 全部 7 个候选模型参数 `< 4.0M`，且 `B=1` 延迟显著低于 V4d/V5e/V6（目标 **`1.6–3.0 ms`**，接近或快于 `ResNet-18 2.53 ms`）。

---

### Stage 1A：7 候选极速初筛“硬骨头淘汰赛”（必跑，~15–20 分钟，63 次，4–6 分片）
- **命令**：`bash launch_v7_tournament.sh fast_gate 4`（显存宽裕可开 `6` 分片，约 12 分钟）
- **参战 7 模型（Seed 0）**：
  1. `v7p_proposal_bissd`（`2.49M`，**开题脉络旗舰（已修根因）**，`16×16` 暗场安全双分支 SE + 二维正交行列双向 `BiSSD` + `19D+稀疏8D` 双通路门控 + 有界平滑尾部 `HL-Gauss` + `SAM`）
  2. `v7p_proposal_bimamba`（`2.12M`，**开题字面原生 CUDA `mamba_ssm` BiMamba** + `SAM`）
  3. `v7d_vssd_sam`（`3.16M`，**第一性原理旗舰（已修根因）**，`16×16` 暗场安全 ConvNeXt + `NC-SSD` + `[Mean, SpatialMax]` + `19D+稀疏8D PLE-TabM` + 有界平滑尾部 `HL-Gauss` + `SAM`）
  4. `v7a_thermodual_vssd`（`3.16M`，`v7d` 的无 `SAM` AdamW 基准对照）
  5. `v7b_freq_vssd_qmf`（`3.16M`，带底噪保护频域相位归一化 `NoiseGuardedFreqNorm` + `QMF` 不确定性动态融合）
  6. `v7c_mambaout_tabm`（`3.04M`，纯门控大核卷积 `MambaOut` 对照挑战者 + `SAM`）
  7. `v7e_multiscale_vssd_sam`（`3.24M`，`32×32 + 16×16` 双尺度 `NC-SSD` + 物理引导交叉注意力 + `SAM`）
- **初筛协议（最能拉开差距的 2 大核心战场）**：
  - `MSU S4`（6 折）：检验建造前推检测（目标 `PoolAP ≥ 88%`, `F1 ≥ 0.85`）与无偏计量（目标 `PosMAE ≤ 9 µm`）；
  - `Aalto A3_LOBO3F`（3 折）：检验跨未见构件泛化（目标 `MeanAP ≥ 60%`, `PoolAP ≥ 55%`, `F1 ≥ 0.60`, `PosMAE ≤ 65`）。
- **准入筛选规则**：
  - [ ] 直接淘汰在 `MSU S4` 或 `Aalto A3` 任一战场明显掉队的模型；
  - [ ] **晋级前 2–3 名种子选手**进入 Stage 1B（若 `v7p_proposal_*` 与 `v7*` 实力相当，优先保留开题对齐度最高的 `v7p_proposal_*` 晋级）。

---

### Stage 1B：前 2–3 名决胜复赛（必跑，~20–25 分钟，50–75 次，4–6 分片）
- **命令**：`bash launch_v7_tournament.sh finals 4 "<finalist1>,<finalist2>,<finalist3>"`
- **内容**：自动跳过 Stage 1A 已跑完的 `S4 / A3`，只为晋级的 2–3 名补齐剩余 3 大主协议（Seed 0）：
  - `MSU S3`（10 折）：跨连续 6 层块留出（重点看 `PoolAP` 是否冲上 `85%–92%`、`F1_mid ≥ 0.78`）；
  - `MSU S_Layer5F`（5 折）：整层 5 折（重点看 `PoolAP ≥ 85%`、`Bulk12 MAE ≤ 7 µm`）；
  - `Aalto A2_IntraBuildBlock10F`（10 折）：同构件跨块（重点看 `MeanAP ≥ 80%`, `PoolAP ≥ 92%`, `F1 ≥ 0.82`, `PosMAE ≤ 24`）。
- **定冠决策**：
  - [ ] 对比完整 5 协议榜单 + 硬件延迟，**正式锁定 1 个终极冠军 `<WINNER>`**！
  - *(注：如果 Stage 1A/1B 发现某项短板仍差临门一脚，例如某两项优点分别落在两个候选上，此时正好可花 10 分钟做 1 次定向微调验证，再进 Stage 2！)*

---

### Stage 2：终极冠军 3 种子全协议 + 4 组标准消融（必跑，~65–85 分钟，~280–310 次，4–6 分片）
- **命令**：`bash launch_v7_tournament.sh full 4 "<WINNER>"`
- **内容（断点续跑，自动跳过 Stage 1 已完成的折）**：
  1. **冠军 Seed 0 补齐残余协议**：`MSU S3_Buf1L`（10 折）+ `MSU S4_Buf1L`（6 折）+ `Aalto A1_Random5F`（5 折）= `21` 次；
  2. **冠军 Seed 1000 & Seed 2000 全协议**：MSU `37×2 = 74` 次 + Aalto `13×2 = 26` 次 = `100` 次（产出完整 3 种子 `Mean ± SD` 与 `95% Bootstrap CI`）；
  3. **4 组干净减法消融（Seed 0，共 `4 × (37 + 18) = 220` 次；如时间紧张可先跑 `MSU 37 + Aalto A2/A3 13 = 200` 次）**：
     - 若 `<WINNER>` 属于开题脉络（`v7p_proposal_*`），自动运行与《开题报告》第 5 页**一字不差**的 4 项控制变量消融：
       - `v7p_wo_phase_ch`（去 `1630 °C` 固液相变输入通道）
       - `v7p_wo_bimamba`（去双层双向状态空间扫描模块）
       - `v7p_wo_dual_gate`（去双通路物理门控，退回普通拼接）
       - `v7p_wo_bounded_head`（去 `[0.02, 1.20] mm` 物理有界头，退回无界 ReLU）
     - 若 `<WINNER>` 属于纯第一性原理线（`v7a–v7e`），自动运行 4 项核心支柱消融：
       - `v7_wo_peak_pool` / `v7_wo_asym_tabm` / `v7_wo_mod_balance` / `v7_wo_hl_gauss`
  4. **自动执行全量 `float64` 无损复算校验 + 精确配对非参数检验**（对比 `TM-V6 / V5e / V4d / V3`、`CNN-BiLSTM`、`ResNet-18`、`PyroNet-2D`、`RF-27D`、`XGB-27D`）。

---

### Stage 3：开题补充项 & 论文/答辩高质量可视化导出（强烈推荐，~10–15 分钟）
> 趁 GPU 还没关，把论文第 4 章和中期/答辩 PPT 需要的“图像级 GPU 推理产物”一次性导出，之后**论文写作与答辩阶段全程零 GPU 需求**！

- [ ] **3A. 熔池相变边界热场归因与空间响应可视化（开题第 9 页中期检查明确要求）**：
  - 加载冠军模型在 `MSU S4` / `S3` 与 `Aalto A3` 上的 best `.pt` 权重，导出典型真阳性（首层冷基板微孔 + 稳态层大孔 + LPBF 过热缺陷）与典型真阴性帧的：
    - 原始温度场 + `1630 °C` 固液相变轮廓；
    - 视觉主干 `HalfIBN` 实例归一化分支 vs 批归一化分支激活对比图；
    - `BiSSD / NC-SSD` 空间响应热力图（或 `v7e` 物理引导交叉注意力图）与 `HL-Gauss` 预测孔径概率分布曲线。
- [ ] **3B. 冠军模型 `S3b / S4b` 去同孔径重叠敏感性对照（开题第 5–6 页提及，~8 分钟，16 折 Seed 0）**：
  - 仅作为论文“孔径重复敏感性附表”补齐冠军模型在 `S3b (10折) + S4b (6折)` 上的数据（正文如实注明按审计规范以 `S3 / S4 / S3_Buf1L / S4_Buf1L / S_Layer5F` 为主结论，`S3b/S4b` 仅作历史对照与树模型记忆效应佐证）。
- [ ] **3C. 冠军模型在 `MSU S2_RandSplitIsolated` 随机划分参照（开题第 5 页提及，~2 分钟，5 折 Seed 0）**：
  - 补齐随机划分虚高对照表中的冠军行，与 `S3 / S4` 形成“随机划分虚高 vs 跨层真实泛化”的鲜明对比。

---

## 3. 关机停费前必做验收清单（预计 3 分钟）

- [ ] 核查 `verification_report_v7.csv`：`max_ap_recompute_diff_pct == 0.0`、`max_f1_recompute_diff == 0.0`、`0` 个失败折。
- [ ] 将以下轻量化汇总产物通过 `scp` 同步到本地 `e:\资料\学业\毕设\BiyesheJI\docs\03_experiments\audited_suite_20261225\`（**严禁同步 `.pt/.npy` 大文件，严禁写入任何服务器密码**）：
  - `metadata/verification_report_v7.csv`
  - `step7_v7_unittests.log`、`step7_v7_hardware_profile.log`、`step7_v7_*_summary.log`
  - `final_audited_summaries/*v7*.csv`（含 `v7_vs_all_master_comparison.csv`、`v7_bootstrap_95ci_summary.csv`、`v7_paired_statistical_tests.csv`、`hardware_efficiency_profile_with_v7.csv`、`aalto_v7_A3_LOBO_per_build_breakdown.csv`）
  - Stage 3 导出的高清归因可视化图（`.png/.pdf`）与轻量化逐帧预测汇总
- [ ] 确认服务器无残留 Python 后台进程，**立即在 AutoDL 控制台关闭 GPU / 切换无卡模式停费**。
- [ ] 在本地更新实验总结报告与脱敏 QA 日志，提交推送至 `BiyesheJI` `origin/main`。
