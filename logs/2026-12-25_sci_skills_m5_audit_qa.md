# 2026-12-25 定稿表格精炼、`SCI-Skills (v3.0.2)` 联合专家审核与 `M5` 统计/结果图闭环问答归档（已脱敏）

## Q1：最终定型主模型确认与 `V4d` / `V4c` 物理机理辨析
- **用户提问**：`所以最终的模型是V4c吗` / `v4d和v4c有什么区别？为什么有一项实验v4c是最好的`
- **核实结论**：
  1. 最终定型主模型为 **`Thermal-Mamba (V4d)`**（`tm_v4d_asym_bimodal_orth`，`0.4546M` 参数，单帧延迟 `6.88 ms`，具备 `21.8×` LENS 在线实时余量）。
  2. `V4d` 与 `V4c` 唯一区别是引入了分类-回归双子空间余弦正交解耦正则 $\mathcal{L}_{\text{orth}}$（`orth_weight = 0.05`）。
  3. 逐折 CSV 诊断表明：无 $\mathcal{L}_{\text{orth}}$ 时，`V4c` 在单构件内部或未校准池化排序（如 Aalto `A2` 全局未校准 `PoolAP`）中可借用背景平均热基线捷径，但一旦进入按建造时序前推（MSU `S4`）或跨独立打印批次外推（Aalto `A3_LOBO`），热基线捷径立即失效（`A3_LOBO PoolAP` 仅 `29.95%`、`ThCtrAP 28.58%`）；而 `V4d` 切断该捷径后，在 `A3_LOBO` 上将 `PoolAP` 推升至 `59.89%`、`ThCtrAP` 推升至 `76.25%`、`F1_mid` 翻倍至 `0.6410`，且同时刷新 MSU `S3` 全帧 `PosMAE = 163.9 µm`、`S4` 全部四项检测指标第一与 Aalto `A2 MeanAP (83.05%) / ThCtrAP (86.03%) / PosMAE (27.18)` 第一。

## Q2：实验表格审查与核心三线表精炼
- **用户提问**：`论文里面所有的实验表格列出来，我看看` / `每一个表格都可以证明我们模型的优势吗` / `现在先删除对模型不利的表格`
- **执行决策**：
  - 将早期草拟的 10 张表格精炼为聚焦 **MSU Ti-6Al-4V DED + Aalto 316L LPBF** 双 2D 热像数据集、对称三级零泄漏协议（`S2/A1`、`S3/A2`、`S4/A3_LOBO`）的 **7 张核心三线表**（`docs/03_experiments/ALL_PAPER_TABLES.md`），移除了过渡模型 `V4c` 单独多种子表及无 2D 热像、无法运行 `Thermal-Mamba` 的纯表格辅助数据集表。

## Q3：安装 `DT-wanf/SCI-Skills` 并对现有实验与表格体系进行全面审核与 `M5` 闭环修复
- **用户提问**：`https://github.com/DT-wanf/SCI-Skills 安装这个skill ，对现有的情况进行审核。` $\rightarrow$ `确认`
- **初审发现（`M5` 阶段判定：`部分通过 / REPAIR`）**：
  - 安装 `SCI-Skills v3.0.2` 全部 14 个技能（1 个总控 + 13 个独立专家），按 `Method-Application` 家族路由诊断项目处于 `M5`（效果验证与评估设计），发现 3 项本地可修复缺口：
    1. **`BLOCKER`**：缺少由真实 CSV 经本地 Python 实际运行生成并具备输入到像素追溯链的 `RESULT` 实验结论图；
    2. **`MAJOR`**：7 张定稿表仅列点估计，缺少 `95% Bootstrap CI` / 跨折 `Mean ± SD` 与逐块配对非参数统计检验；
    3. **`MAJOR / MINOR`**：表 3（`S4`）与表 4（`A3_LOBO`）省略回归列存在“选择性隐瞒指标（Selective Reporting）”审稿风险，且需显式区分 MSU 三维 XCT 实测气孔直径与 Aalto 光学层析 `overheated` 过热缺陷区包络语义。
- **本地闭环修复与通关结果（零 GPU 消耗，`M5` 正式复审：`通过`）**：
  1. **统计区间与配对检验**：运行 `compute_m5_statistics.py`（通过 `validate_execution_record.py` `EXECUTED_LOCAL` 核验），补齐全部 55 折 `95% Bootstrap CI`、跨折 `Mean ± SD` 及块级配对精确 Wilcoxon / 精确符号翻转检验（如 MSU `S3 PosMAE` `163.9 [26.3, 217.9] µm` 对 `PyroNet-2D / AnalyserPyro++` $p=0.0078$、对 `MFN-Mamba` $p=0.0391$；Aalto `A2` 块级 PR-AUC 对 `CNN-BiLSTM / TM-V3 / AnalyserPyro++ / Res-RCNN / PyroNet-2D / MFN-Mamba` 零败绩达 $p=0.0078 \sim 0.0312$；如实标注 `A3_LOBO` $n=3$ 独立批次下双侧精确检验最小理论可达 $p=0.25$）。
  2. **透明披露消除选择性报告风险**：在 `ALL_PAPER_TABLES.md` 中完整补回 `S4` 与 `A3_LOBO` 的均值及中位回归误差（`S4 MedAE = 39.6 µm`，`A3_LOBO MedAE = 35.2`），从物理机理上阐明正交不变解耦对绝对幅值回归的合理折中，并明确界定双数据集标签互补语义。
  3. **Python 真实数据出图与多重质检**：运行 `render_m5_result_figures.py`（通过 `validate_figure_source.py --result-figure` 零硬编码/零随机/零生图校验），从实测 CSV 生成 5 张白底工科学术出版级 `RESULT` 实验结论图（共 15 个 `.png / .pdf / .svg` 文件及 `106` 条序列像素级追溯台账 `m5_figure_traceability_ledger.csv`），全部通过 `inspect_figure_output.py` 与逐张目视无遮挡排版核查。
  4. **阶段跃迁**：两位专家 Contract v1.0 返回单均通过 `validate_expert_contract.py` 校验，`M5` 阶段正式判定 **`通过`**，开启 **`M6`（论文写作与应用价值表达）**。
