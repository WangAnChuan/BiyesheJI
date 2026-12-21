# BiyesheJI — 毕业设计知识库与多智能体进度同步仓

本仓库用于集中沉淀本科毕业设计（**Ti–6Al–4V LENS 增材制造熔池热像孔隙缺陷分析与评估**）的资料、实测数据分析、图表、阶段性结论与问答记录，方便在不同智能体、不同对话之间共享统一上下文、持续跟进进度。

> **安全约定**：严禁在本仓库提交任何服务器密码、SSH 私钥、API Token 或大体积原始数据集压缩包（原始数据集存放于远程服务器 `/root/autodl-tmp/Ti6Al4V_LENS_datasets/`）。

---

## 目录结构

```text
BiyesheJI/
├── README.md                                  # 本文件：仓库总览与导航
├── AGENTS.md                                  # 给后续所有智能体看的上下文索引与约定
├── .gitignore                                 # 忽略临时文件、大体积原始数据与密钥
├── docs/
│   ├── 01_datasets/
│   │   ├── 01_dataset_overview_beginner.md    # 小白入门版：物理背景、结构关系、字段字典、色带与看图导读
│   │   ├── 02_dataset_deep_audit.md           # 深度体检版：全量 1,564 帧像素审计、反向核验、重复孔径与跨模态漂移
│   │   └── figures/                           # 从服务器真实数据生成的高清可视化图包
│   │       ├── 01_pyrometer_frame_gallery.png
│   │       ├── 02_raw_vs_cropped_and_noise.png
│   │       ├── 03_ir_wall_growth_and_heat.png
│   │       └── 04_dataset_overview_and_porosity.png
│   └── 03_experiments/
│       ├── PROGRESS_AND_FINDINGS.md           # 实验总控：7 个历史 Bug 审计、1,752 基线与 280 V4 实测结论、下一步路线
│       ├── SCI_Research_Plan_and_GPU_Design.md# SCI Q1 文献调研、误差解剖、V4 架构设计与验收标准
│       ├── baselines_clean_20261220/          # 无泄漏基线套件（46 配置，1,752/1,752 零报错）脚本与汇总表
│       └── tm_v4_sci_20261221/                # Thermal-Mamba V4 SCI 套件（280/280 零报错）消融、多 seed 与推理延迟
└── logs/
    ├── 2026-12-20_dataset_analysis_qa.md      # 数据集分析专题对话的完整提问与结论归档（已脱敏）
    └── 2026-12-21_baselines_and_v4_qa.md      # 基线审计与 Thermal-Mamba V4 改进专题的完整提问与决策归档（已脱敏）
```

---

## 当前已完成模块

### 01 · 数据集全面分析（纯数据集视角，已完成首轮深度审计）
- **小白入门指南**：[docs/01_datasets/01_dataset_overview_beginner.md](docs/01_datasets/01_dataset_overview_beginner.md)
- **深度体检报告**：[docs/01_datasets/02_dataset_deep_audit.md](docs/01_datasets/02_dataset_deep_audit.md)
- **对话问答归档**：[logs/2026-12-20_dataset_analysis_qa.md](logs/2026-12-20_dataset_analysis_qa.md)

### 一句话核心结论速览
1. 两个数据集（Marshall et al., 2016 `10.7910/DVN/AHYXL9` 与 Zamiela et al., 2023 `10.7910/DVN/BWHYEH`）拍的是**同一堵 Ti–6Al–4V 薄壁墙**（60 层，单构件）；2023 数据集从 2016 Pyro 剔除 `1,435` 个换层噪声帧并按**固定静态框 `[146:346, 371:572]`** 裁剪出 `1,564` 帧（`200×201`），附 XCT 孔隙标注表。
2. `71` 个孔隙帧（`4.54%`）明显分为两拨：**第 1–2 层小孔（42 帧，`0.24–0.42 mm`）** 和 **第 12–60 层大孔（26 帧，`0.96–0.98 mm`）**（另过渡区 `L3–11` 有 3 帧）。
3. **关键发现**：`L ≥ 12` 的全部 `26` 个大孔帧 **100% 落在每层首帧（8 帧）或末尾 1–2 帧（18 帧）**，层内中段 **`0 / 1,075 (0.00%)`**；且这 26 帧去重后仅 **`10` 个唯一 `Porosity Size (mm)` 值**（`0.964781 mm` 跨 L18–L27 首尾重复出现 8 次）。
4. **传感器与坐标风险**：高温计含显著**纵向条纹固定模式噪声（`3.53×`）**和**掉零像元（`== 0 °C`，`Pore L≥12` 中位 37 个 vs `Neg L≥12` 25 个）**；2016 与 2023 的 `t` 最大差 `6.50 s`、`Y` 最大差 `19.23 mm`，IR↔Pyro 对齐必须先锁 `Layer`；表内 `Row` 为 1-based、`Column` 为 0-based。

---

### 03 · 基线模型审计与 Thermal-Mamba V4 SCI 实验套件（已完成首轮全量 GPU 实验）
- **实验总控与核实结论**：[docs/03_experiments/PROGRESS_AND_FINDINGS.md](docs/03_experiments/PROGRESS_AND_FINDINGS.md)
- **SCI 文献调研与 V4 方案设计**：[docs/03_experiments/SCI_Research_Plan_and_GPU_Design.md](docs/03_experiments/SCI_Research_Plan_and_GPU_Design.md)
- **无泄漏基线套件汇总（`1,752/1,752` 零报错）**：[docs/03_experiments/baselines_clean_20261220/summary/BASELINE_SUMMARY.md](docs/03_experiments/baselines_clean_20261220/summary/BASELINE_SUMMARY.md)
- **Thermal-Mamba V4 SCI 套件汇总（`280/280` 零报错）**：[docs/03_experiments/tm_v4_sci_20261221/summary/V4_SCI_SUMMARY.md](docs/03_experiments/tm_v4_sci_20261221/summary/V4_SCI_SUMMARY.md)
- **对话问答归档（25 条提问全记录）**：[logs/2026-12-21_baselines_and_v4_qa.md](logs/2026-12-21_baselines_and_v4_qa.md)

## 后续建议补充目录（按进度扩展）
- `docs/02_proposal/` — 开题报告、文献综述、选题与答辩材料
- `docs/03_experiments/` — 合并 3-seed 显著性检验、V4 `S4b` 误差诊断与 SCI 论文图表
- `logs/` — 按日期归档后续各智能体对话的关键提问与决策记录
