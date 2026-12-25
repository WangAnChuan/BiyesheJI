# SCI-Skills (v3.0.2) 全流程阶段诊断与投稿前专家联合审核报告

- **审核时间**：2026-12-25
- **调用技能体系**：`sci-skills`（总控 3.0.2）+ `$sci-skills-statistical-reporting` + `$sci-skills-presubmission-review`
- **项目标识**：`biyesheji-thermal-mamba-2026`
- **论文家族路由**：**`M` — `Method-Application`（方法与应用类，`M1–M7` 路线）**
- **当前实际所处阶段诊断**：**`M5` — 效果验证与评估设计（Effect Validation and Evaluation Design）** *(注：`M3` 的正式论文版方法拆图方案亦需在进入 `M6` 写作前补做图位确认)*

---

## 一、前序阶段（`M1–M4`）基线核验快照

| 阶段代码与名称 | 状态判定 | 核实依据（`已核实` / `待核实`） |
| :--- | :---: | :--- |
| **`M1` 应用问题与需求定义** | **通过** | `已核实`：增材制造（LENS/LPBF）在线熔池热监测孔隙/过热缺陷识别与孔径计量场景明确，痛点（随机划分泄漏、层间热漂移、双峰孔径、跨打印批次域偏移、`<150 ms` 硬实时约束）均有实测数据支撑（`docs/01_datasets/02_dataset_deep_audit.md`）。 |
| **`M2` 现有方法与竞争方案** | **通过** | `已核实`：已完成 17 篇 2021+ 中英文核心文献梳理及 6 类表格模型 + 6 类深度代表模型（`PyroNet-2D / AnalyserPyro++ / Res-RCNN / ResNet-18 / CNN-BiLSTM / MFN-Mamba`）优劣对比（`SCI_Research_Plan_and_GPU_Design.md`）。 |
| **`M3` 新方法/模型方案设计** | **主体通过（待补正式图位确认）** | `已核实`：`Thermal-Mamba (V4d)` 四大模块与数学损失定义已在 `run_tm_v4_sci_suite.py` 完全锁定；`待核实`：正式论文中的方法总览图+子模块拆图尚未走 `EXPLANATORY` 图位与用户拆图确认门禁。 |
| **`M4` 实施路线与原型构建** | **通过** | `已核实`：MSU 与 Aalto 零泄漏张量缓存、划分零重叠审计表（`split_audit_*.csv`）、可复现训练与汇总脚本均已执行验证。 |

---

## 二、两位独立专家联合审查结论（Contract v1.0）

### 专家 1：`$sci-skills-statistical-reporting`（统计分析与实验报告核查）
1. **实验单元与重复测量边界（`已核实` — 优秀）**：
   - 严格区分了“帧级独立随机采样（`S2/A1`，违背层内自相关）”与“连续层块组单元（`S3/A2`）/ 独立构建批次单元（`A3_LOBO`）”，从根本上避免了将同层相邻技术重复帧当作独立样本的伪重复（Pseudoreplication）错误。
2. **关键缺失 1 —— 统计不确定性（CI / SD）与配对检验尚未写入定稿表（`MAJOR`）**：
   - 定稿 7 张表（`ALL_PAPER_TABLES.md`）目前仅报告了点估计值（如 `163.9 µm`、`59.89%`、`76.25%`），缺少 **95% Bootstrap 置信区间（CI）或跨折标准差/四分位距（Mean ± SD / Median [IQR]）**，也未列出 `Thermal-Mamba (V4d)` 相对最强基线（`CNN-BiLSTM`、`PyroNet-2D`、`HGB`）的配对统计检验（效应量与精确 $p$ 值）。
   - *本地可立即修复性*：`master_summary.csv`、`v4_master_summary.csv`、`aalto_deep_folds_raw.csv` 中**已保存完整 95% CI 上下界与全部逐折预测结果**，无需重开 GPU，直接用本地 Python 即可补齐完整统计报告！

### 专家 2：`$sci-skills-presubmission-review`（三棱镜投稿前同行评议模拟）

| 审稿维度 | 严重度 | 具体位置与证据 | 审稿人潜在质疑与后果 | 最小修复方案（本科毕设级） | 理想修复方案（SCI Q1 级） |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **`METHODS` / 选择性指标报告风险** | **`MAJOR`** | `ALL_PAPER_TABLES.md` 表 3（`S4` 列）与表 4（`A3_LOBO` 列） | 表 3 的 `S3` 报告了孔径回归误差，但 `S4` 仅列了检测四项指标而省略了 `S4 PosMAE`（实测 `V4d 84.2 µm` vs `CNN-BiLSTM 30.6 µm`）；表 4 的 `A1/A2` 列了 `PosMAE`，但 `A3_LOBO` 省略了 `PosMAE`（`V4d 102.44` vs `CNN-BiLSTM 50.60`）。SCI 审稿人极易质疑“为何在跨时序/跨批次协议下隐藏回归指标（Selective Reporting）？” | 在表注与第 4 章“局限性与讨论”中主动说明：跨批次/前推协议优先考核未知热基线下的**缺陷检出告警可靠性**，并如实讨论不变性解耦对绝对幅值回归的轻微折中（中位误差仍仅 `39.6 µm`）。 | 在表中完整保留 `PosMAE (Mean / Median)`，用**双任务帕累托前沿图**公开展示 `V4d` 在跨块/跨批次检测与首层微孔回归上的压倒性净收益，或做轻量 `V4.1` 回归池化微调。 |
| **`METHODS` / 最终模型 `V4d` 多种子验证** | **`MODERATE`** | `tm_v4_sci_20261221/summary/v4_master_summary.csv` | 多随机种子实验（Seed 0/1000/2000）此前跑在 `V4c` 上，最终定型主模型 `V4d` 目前为单随机种子（跨 37 折 MSU + 18 折 Aalto = 55 折交叉验证）。 | 本科毕设完全无需多随机种子（55 折交叉验证 + bootstrap 95% CI 已极充分）。 | 投 SCI Q1 前，仅针对 `V4d` 补跑 Seed 1000/2000（约 40 分钟 GPU），彻底统一多种子显著性表。 |
| **`COMMUNICATION` / `RESULT` 实验结论图缺失** | **`BLOCKER` (卡 `M5` 过关)** | 仓库 `docs/03_experiments/` 尚无对应 7 张定稿表的 Python 渲染结果图 | `SCI-Skills` 的 `M5` 阶段硬性门禁规定：**没有由真实数据经 Python/R 实际运行生成并可追溯的验证结果图，不得判定 `M5` 通过**。 | 编写并本地运行 Python 绘图脚本，从真实 CSV 渲染 4–5 张 300 DPI 核心实验结论图（含输入→像素可追溯记录）。 | 同左，并遵循期刊单栏/双栏物理尺寸、色盲友好配色及误差棒（95% CI / 逐折散点叠加）规范。 |
| **`CONTRIBUTION` / 双工艺物理目标差异说明** | **`MINOR`** | 表 1 & 表 4（MSU 为 XCT 内部孔隙直径，Aalto 为 OT 表面/层间过热缺陷框等效尺寸） | 审稿人可能指出 Aalto OT 的 XML 标注为 `overheated`（热异常前兆/缺陷区）而非直接 XCT 三维气孔体素。 | 在实验设置中严谨表述 Aalto 为“LPBF 光学层析过热缺陷识别与异常尺度量化（孔隙形成高危热异常代理指标）”，切勿把 Aalto 的标签误写成 XCT 实测孔径。 | 同左，严谨界定“直接 XCT 孔隙真值（MSU DED）+ 独立多批次热层析异常真值（Aalto LPBF）”的互补验证逻辑。 |

---

### 专家标准化返回契约（YAML）

```yaml
contract_version: "1.0"
expert_skill: sci-skills-presubmission-review + sci-skills-statistical-reporting
project_id: biyesheji-thermal-mamba-2026
paper_family: M
stage_id: M5
task_id: M5-audit-20261225
task_status: COMPLETE
inputs_reviewed:
  - docs/03_experiments/ALL_PAPER_TABLES.md
  - docs/03_experiments/PROGRESS_AND_FINDINGS.md
  - docs/03_experiments/baselines_clean_20261220/summary/master_summary.csv
  - docs/03_experiments/tm_v4_sci_20261221/summary/v4_master_summary.csv
  - docs/03_experiments/aalto_lpbf_benchmark/summary/aalto_deep_master_summary.csv
  - docs/02_proposal/01_开题报告_系统直填与答辩讲稿.md
outputs:
  - docs/03_experiments/SCI_SKILLS_AUDIT_REPORT.md
evidence_status:
  - claim: "双数据集（MSU 2,032 runs + Aalto 486 runs）全部零泄漏运行完成且 CSV 可追溯"
    label: 已核实
  - claim: "正式论文实验结论图（RESULT Figures）及输入到像素追溯链"
    label: 待核实（尚未生成）
  - claim: "目标 SCI 期刊最新投稿字数、图幅尺寸与格式细则"
    label: 待核实
assumptions:
  - "本科毕业论文为当前第一阶段交付物，SCI Q1 期刊手稿为并行/后续升级交付物"
author_input_needed:
  - "确认下一步优先按『本科毕设快速闭环标准』还是『SCI Q1 零死角标准』补齐 M5 缺口"
manual_actions: []
quality_checks:
  - "Zero-API policy: PASSED (100% local files & local Python audit)"
  - "No fabricated data / no image-generated result figures: PASSED"
  - "Pseudoreplication check (block/build grouping vs frame random split): PASSED"
conflicts: []
conflict_resolution_status: NOT_REQUIRED
merge_permission: orchestrator_only
recommended_next_action: "在本地用 Python 从真实 CSV 补齐统计不确定性（95% CI / 配对检验）并渲染 M5 可追溯实验结论图，完成 M5 阶段闭环后进入 M6 正文撰写。"
stage_acceptance_recommendation: REPAIR
```

---

## 三、`M5` 阶段正式验收单（依 `templates/stage-review.md`）

- **一、总体结论**：**部分通过**（实验数据底座极扎实，差最后“统计区间补注 + Python 真实数据出图 + 局限性透明声明”即可满分通过 `M5` 进入 `M6` 论文写作！）
- **二、逐条验收**：
  1. **验收标准**：验证方式与目标一致 —— **满足**（双工艺数据集 + 三级零泄漏协议精准匹配跨层、跨时序、跨打印批次泛化目标）。
  2. **验收标准**：有清楚基线或评价标准 —— **满足**（6 类浅层 + 6 类深度公平对齐基线 + 4 级消融 + 3 组物理控制 + 实时延迟基准齐全）。
  3. **验收标准**：结果能支撑核心主张 —— **部分满足**（核心指标全面领先，但表格尚缺 95% CI / 标准差与配对统计显著性标注）。
  4. **验收标准**：局限被说明 —— **部分满足**（需显式写明：① Aalto 标签为光学层析 `overheated` 缺陷区而非直接 XCT 气孔；② 正交不变解耦在 `S4 / A3_LOBO` 绝对幅值回归上存在合理折中，避免触发“选择性隐瞒指标”审稿风险）。
  5. **验收标准**：所有验证结果图由真实输入经 Python/R 实际运行生成并可追溯 —— **不满足**（目前仅有 7 张定稿表格，尚未运行 Python 脚本产出配套的正式 `RESULT` 实验结论图）。
- **三、关键缺口（限最关键 3 项）**：
  1. **缺正式可追溯的 `RESULT` 实验结论图**（需由本地 Python 直接读取实测 CSV 渲染并保留源码与运行日志）；
  2. **7 张定稿表缺少不确定性区间（95% CI 或跨折 SD/IQR）与配对统计检验说明**；
  3. **表 3 / 表 4 省略跨时序/跨批次回归列带来的“选择性报告”审稿风险**，需补充透明表注与方法局限性段落。
- **四、是否允许进入下一阶段（`M6` 论文撰写）**：**暂不允许**（以上 3 项均无需开 GPU，全部可在本地用 Python 一次性修复完毕后直接通关进入 `M6`！）。
