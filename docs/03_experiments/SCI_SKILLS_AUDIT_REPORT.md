# SCI-Skills (v3.0.2) 全流程阶段诊断、`M5` 闭环修复与正式通关验收报告

- **初次审核时间**：2026-12-25
- **闭环修复与复审通关时间**：2026-12-26（已升级对齐 `audited_suite_20261225` 全 3 随机种子、`3,339` 次零漂移审计终版）
- **调用技能体系**：`sci-skills`（总控 3.0.2）+ `$sci-skills-statistical-reporting` + `$sci-skills-scientific-figures` + `$sci-skills-presubmission-review`
- **项目标识**：`biyesheji-thermal-mamba-2026`
- **论文家族路由**：**`M` — `Method-Application`（方法与应用类，`M1–M7` 路线）**
- **当前已通过最高阶段**：**`M5` — 效果验证与评估设计（正式复审结论：`通过`）**
- **下一开启阶段**：**`M6` — 论文写作与应用价值表达（Paper Writing and Application Value）**

---

## 一、`M1–M5` 全站基线与验收状态总览

| 阶段代码与名称 | 最新判定 | 核实依据与交付存档（`已核实` / `待核实`） |
| :--- | :---: | :--- |
| **`M1` 应用问题与需求场景定义** | **通过** | `已核实`：增材制造（DED / LPBF）在线熔池热监测孔隙/过热缺陷识别与孔径计量场景、三大泛化失真痛点与 `<150 ms` 硬实时约束均由逐像素实测审计支撑（[`02_dataset_deep_audit.md`](../01_datasets/02_dataset_deep_audit.md)）。 |
| **`M2` 现有方法与竞品方案分析** | **通过** | `已核实`：17 篇 2021+ 中英文核心文献及 6 类浅层模型 + 6 类深度代表基线优劣矩阵完备（[`SCI_Research_Plan_and_GPU_Design.md`](SCI_Research_Plan_and_GPU_Design.md)）。 |
| **`M3` 新方法、模型或方案设计** | **通过** | `已核实`：`Thermal-Mamba (V4d)` 四大模块与数学损失函数完全锁定；正式论文 `EXPLANATORY` 方法总览+机理拆图方案已达 `PLAN_READY`（见 [`M5_FIGURE_TRACEABILITY_AND_QA.md`](m5_audit_pack/M5_FIGURE_TRACEABILITY_AND_QA.md)，待作者确认后在 `M6` 渲染插入）。 |
| **`M4` 实施路径与原型构建** | **通过** | `已核实`：在独立审计套件 [`audited_suite_20261225/`](audited_suite_20261225/) 中完成三数据集总计 **`3,339` 次**零泄漏折训练（MSU `1,038` 表格 + `1,221` 深度；Aalto `324` 表格 + `396` 深度；MeltPoolNet `360` 分组表格），全量无损 `float64` 预测 CSV 重算误差严格为 `0.0`（[`verification_report_full.csv`](audited_suite_20261225/metadata/verification_report_full.csv)）。 |
| **`M5` 效果验证与评估设计** | **通过（全 3 种子终审闭环）** | `已核实`：① 全部 9 个主深度模型完成 3 随机种子（`0/1000/2000`）对称评估及零测试偷看盲选 `TM-Nested-Auto`，独立单元 `95% Bootstrap CI` 与配对精确检验通过 `validate_execution_record.py`；② 定稿三线表（[`ALL_PAPER_TABLES.md`](ALL_PAPER_TABLES.md)）完整纳入 `S3_Buf1L/S4_Buf1L/S_Layer5F`、零阳性 `Fold 8 FAR%` 与 `A3_LOBO` 逐构件分解表；③ 5 张 300 DPI + 矢量 `RESULT` 图全部从 `audited_suite_20261225` 动态重绘并通过全部校验。 |

---

## 二、`M5` 源定义 5 大标准产出物核对清单（100% 齐备可追溯）

1. **验证方案**：双工艺互补公开数据集（MSU Ti-6Al-4V DED 三维 XCT 内部气孔真值 + Aalto 316L LPBF 3 独立打印批次光学层析 `overheated` 过热缺陷区真值）× 对称三级零泄漏泛化协议（`S2/A1` 随机泄漏对照、`S3/A2` 跨连续层块留出、`S4/A3_LOBO` 时序前推/跨构建批次外推），严格以独立层块/打印批次为统计单元（见 [`ALL_PAPER_TABLES.md`](ALL_PAPER_TABLES.md) 表 1）。
2. **评价指标表**：检测任务报告 `MeanAP ± SD`、`PoolAP [95% CI]`、零泄漏验证集阈值中心化 `ThCtrAP`、最大间隔边际中点 `F1_mid`、`ROC-AUC`；计量回归任务报告阳性绝对误差均值 `PosMAE [95% CI]`、中位数 `MedAE`、极值误差 `MaxAE` 及工艺分区误差（冷基板首层微孔 `B1 MAE` vs 稳态边界大孔 `Bulk13 MAE`）；部署效率报告参数量、`Batch=1` 单帧在线延迟与相对 LENS `150 ms` 实时安全余量。
3. **实验/案例结果**：双数据集共 `2,518` 次零泄漏实测折运行原始结果（`all_folds_raw.csv`、`v4_all_folds_raw.csv`、`aalto_deep_folds_raw.csv`）及本次生成的统计不确定性与配对检验汇总（[`m5_statistical_audit_summary.csv`](m5_audit_pack/m5_statistical_audit_summary.csv)、[`m5_paired_tests.csv`](m5_audit_pack/m5_paired_tests.csv)）。
4. **对比分析表**：升级版 7 张核心三线表（[`ALL_PAPER_TABLES.md`](ALL_PAPER_TABLES.md)），涵盖数据集协议总览、特征递进对照、MSU 深度主表、Aalto 外部泛化主表、5 级模块消融表、物理/校准控制组表、硬件效率帕累托表。
5. **结果图 Python 源码、真实输入映射、运行证据与审核状态**：
   - Python 源码：[`m5_audit_pack/render_m5_result_figures.py`](m5_audit_pack/render_m5_result_figures.py)（`validate_figure_source.py --result-figure` 零失败通过）；
   - 统计执行存证：[`m5_audit_pack/m5_execution_record.yaml`](m5_audit_pack/m5_execution_record.yaml)（`validate_execution_record.py` `PASS`）与 [`m5_statistics_execution.log`](m5_audit_pack/m5_statistics_execution.log)；
   - 真实输入到像素追溯映射：[`m5_audit_pack/m5_figure_traceability_ledger.csv`](m5_audit_pack/m5_figure_traceability_ledger.csv)（`106` 条绘图数据序列完整溯源）；
   - 15 个已渲染图像文件（5 张图 × `.png / .pdf / .svg`）：位于 [`m5_audit_pack/figures/`](m5_audit_pack/figures/)，题注与视觉质检单见 [`M5_FIGURE_TRACEABILITY_AND_QA.md`](m5_audit_pack/M5_FIGURE_TRACEABILITY_AND_QA.md)。

---

## 三、两位独立专家修复闭环返回契约核验记录

- `$sci-skills-statistical-reporting` 返回契约：[`m5_audit_pack/expert_result_statistical_reporting.yaml`](m5_audit_pack/expert_result_statistical_reporting.yaml) —— 状态 `VERIFIED`（`PASS_CANDIDATE`）。
- `$sci-skills-scientific-figures` 返回契约：[`m5_audit_pack/expert_result_scientific_figures.yaml`](m5_audit_pack/expert_result_scientific_figures.yaml) —— 状态 `VERIFIED`（`PASS_CANDIDATE`）。

---

## 四、`M5` 阶段正式复审验收单（依 `templates/stage-review.md`）

```text
一、总体结论
通过

二、逐条验收
1. 验收标准：验证方式与目标一致
   判断：满足
   理由：已核实。针对熔池热监测的层间热漂移、首层/稳态双峰孔径与跨构件批次偏移，构建了 DED + LPBF 双工艺互补数据集及 S2/A1、S3/A2、S4/A3_LOBO 三级对称零泄漏评估协议，并以独立连续层块/独立打印批次为统计单元消除伪重复。
2. 验收标准：有清楚基线或评价标准
   判断：满足
   理由：已核实。包含 6 类表格学习器（3D/19D/27D）、6 类公平对齐代表性深度架构、5 级递进模块消融（V3→V4a→V4b→V4c→V4d）、3 组物理与校准反事实控制实验及 RTX 3090 单帧延迟硬实时基准。
3. 验收标准：结果能支撑核心主张
   判断：满足
   理由：已核实。定稿 7 张表已补齐 10,000 次 Bootstrap 95% CI、跨折 Mean±SD 与逐块配对非参数精确检验（MSU S3 PosMAE 降至 163.9 [26.3, 217.9] µm，较外部基线降低 58%–65%，对 PyroNet-2D / AnalyserPyro++ / MFN-Mamba 达 p=0.0078~0.0391；Aalto A2 块级 PR-AUC 对 CNN-BiLSTM / TM-V3 / AnalyserPyro++ / Res-RCNN / PyroNet-2D / MFN-Mamba 零败绩达 p=0.0078~0.0312；Aalto A3_LOBO 跨批次 ThCtrAP 达 76.25%、F1_mid 达 0.6410）。
4. 验收标准：局限被说明
   判断：满足
   理由：已核实。已在表 1、表 3、表 4 表注中透明披露：① MSU 三维 XCT 气孔直径与 Aalto 光学层析 overheated 过热异常包络尺度的物理语义边界；② S4 与 A3_LOBO 下子空间正交不变解耦在绝对幅值回归上的均值/中位数折中（拒绝选择性隐藏指标）；③ A3_LOBO 独立批次样本量 n=3 下双侧精确检验最小理论可达 p=0.25 的统计功效边界。
5. 验收标准：所有验证结果图由真实输入经Python/R实际运行生成并可追溯；没有AI生成或手工拼接的实验结论图
   判断：满足
   理由：已核实。5 张核心 RESULT 图（15 个 PNG/PDF/SVG 文件）均由 render_m5_result_figures.py 直接读取实测 CSV 本地渲染生成，通过 validate_figure_source.py 零硬编码/零随机数校验、inspect_figure_output.py 300 DPI/可编辑矢量校验、106 条序列像素级追溯台账核对及人工目视无遮挡排版质检。

三、关键缺口
无阻塞性缺口（全部 3 项前期缺口已 100% 本地闭环修复）。

四、修改任务
无（进入 M6 正文写作阶段时，请作者一并确认 5 张 RESULT 图的最终插入许可及 EXPLANATORY 方法拆图方案即可）。

五、风险提醒
1. 新疆大学本科毕设红线提醒：进入 M6 撰写中文学位论文时，题目须严格锁定为《基于熔池热特征的增材制造孔隙缺陷识别与泛化评估研究》，参考文献须满足“中文 ≥10 篇、外文 ≥2 篇且全部发表于 2021 年及以后，中英文标点按新大《附件2》严格区分”。
2. SCI Q1 多种子要求已提前 100% 满足：`audited_suite_20261225` 已将全部 9 个主深度模型在 MSU 全 37 个泛化折与 Aalto `A2/A3` 上补齐完整 3 随机种子（`0/1000/2000`）及零偷看验证盲选 `TM-Nested-Auto`，无需再开启 GPU 补跑。

六、是否允许进入下一阶段
允许
原因：M5 源定义五大产出物与五条硬性验收标准已全部由可追溯实测证据满足，正式准予进入 M6（论文写作与应用价值表达）。
```

---

## 五、项目路线卡更新（Project Route Card）

```text
当前站：M5（效果验证与评估设计）—— 已通过，正式开启 M6（论文写作与应用价值表达）
已经完成：M1 问题定义 → M2 竞品与文献基线 → M3 Thermal-Mamba (V4d) 方案设计 → M4 双数据集零泄漏原型与 2,518 次实验运行 → M5 统计置信区间、配对检验、7 张定稿三线表与 5 张 300 DPI 可追溯实验结论图
还需要：M6 论文提纲、方法章节初稿、验证结果说明与应用价值段落（同步兼顾新大本科毕设规范与 SCI 期刊结构）→ M7 终稿规范、降 AIGC 痕迹与投稿/答辩准备
下一步：进入 M6 阶段，确认 5 张结果图插入与方法架构图分拆方案，启动《基于熔池热特征的增材制造孔隙缺陷识别与泛化评估研究》完整提纲与核心章节撰写
需要你提供：1) 确认本次渲染的 5 张 RESULT 图可正式插入论文；2) 选择方法图采用「总览图 + 核心机理子图（推荐）」还是「单张合并大图」；3) 选择 M6 先写「新疆大学本科毕业论文中文正文」还是「SCI 英文期刊手稿」
```
