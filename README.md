# BiyesheJI — 毕业设计知识库与多智能体进度同步仓

本仓库用于集中沉淀本科毕业设计（教务系统正式锁定题目：**《基于熔池热特征的增材制造孔隙缺陷识别与泛化评估研究》**，指导教师：**马梦楠**，应用研究型 / 非立项）的资料、实测数据分析、实验套件、开题/答辩交付材料与问答记录，方便在不同智能体、不同对话之间共享统一上下文、持续跟进进度。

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
│   ├── 02_proposal/                           # 导师把关、开题报告系统直填稿、Word 正式版与 9 页学术答辩 PPT
│   │   ├── 01_开题报告_系统直填与答辩讲稿.md    # biyesheji.top 五框合规直填文本（17篇2021+文献）+ 逐页计时讲稿
│   │   ├── 02_服务器工作梳理_Thermal_Mamba.md   # 服务器 13 目录分级盘点与 Thermal-Mamba 主模型规范架构
│   │   ├── 03_AUDIT_REPORT.md                 # 历史实验数据泄漏、重复孔径与容量公平性审查报告
│   │   ├── 04_run_thermal_mamba_clean.py      # Thermal-Mamba 清洁无泄漏评估规范源码
│   │   ├── 开题报告_基于熔池热特征的增材制造孔隙缺陷识别与泛化评估研究.doc
│   │   ├── 开题报告_基于熔池热特征的增材制造孔隙缺陷识别与泛化评估研究.pdf
│   │   ├── 开题答辩PPT_基于熔池热特征的增材制造孔隙缺陷识别与泛化评估研究.pptx # 10页可视化纯学术风答辩PPT（融合2,518次双数据集实测与V4d）
│   │   ├── figures/                           # 开题答辩 3 张 300 DPI 服务器实测配图
│   │   └── school_templates/                  # 新疆大学官方模板全集：论文范例(附件2)、开题模板(附件5)、流程(附件8)、教务操作流程1-7(附件9原包+解压版)
│   │       ├── README.md
│   │       ├── 附件2：新疆大学本科毕业论文(设计)范例-2026年新版（订正版权使用授权书）.docx
│   │       ├── 附件5：新疆大学本科毕业论文（设计）开题报告（新修订).doc
│   │       ├── 附件8：新疆大学本科毕业论文（设计）工作流程 （2027届发布版）.doc
│   │       ├── 附件9：教务管理系统操作流程1-7.zip
│   │       └── 附件9_教务管理系统操作流程1-7/   # 操作流程1~7 独立 .docx（免解压直读）
│   └── 03_experiments/
│       ├── audited_suite_20261225/            # 【最新权威数据源】独立审计重构套件（3,339 次零泄漏/全3种子/0.0重算漂移实验）
│       ├── PROGRESS_AND_FINDINGS.md           # 实验总控：3,339 次全 3 种子审计重构结论与路线
│       ├── ALL_PAPER_TABLES.md                # 定稿核心三线表（全 3 种子 Mean±SD、95% CI、配对精确检验、逐构件分解与透明边界）
│       ├── SCI_SKILLS_AUDIT_REPORT.md         # SCI-Skills (v3.0.2) 全流程阶段诊断、M5 全 3 种子闭环与通关验收报告（进入 M6）
│       ├── m5_audit_pack/                     # M5 统计区间计算源码、执行存证、5 张 300 DPI+矢量 RESULT 图及 119 项像素追溯台账
│       ├── SCI_Research_Plan_and_GPU_Design.md# SCI Q1 文献调研、误差解剖、V4 架构设计与验收标准
│       ├── baselines_clean_20261220/          # [历史归档] 早期单种子基线套件（已被 audited_suite_20261225 替代）
│       ├── tm_v4_sci_20261221/                # [历史归档] 早期 V4 实验套件（已被 audited_suite_20261225 替代）
│       ├── aalto_lpbf_benchmark/              # [历史归档] 早期 Aalto 套件（已被 audited_suite_20261225 替代）
│       └── meltpoolnet_benchmark/             # [历史归档] 早期 MeltpoolNet 套件（已被 audited_suite_20261225 替代）
└── logs/
    ├── 2026-12-20_dataset_analysis_qa.md          # 数据集分析专题对话的完整提问与结论归档（已脱敏）
    ├── 2026-12-21_baselines_and_v4_qa.md          # 基线审计与 Thermal-Mamba V4 改进专题的完整提问与决策归档（已脱敏）
    ├── 2026-12-21_advisor_proposal_defense_qa.md  # 导师视角全局收口、学院开题新规对齐与开题/PPT定稿问答归档（已脱敏）
    ├── 2026-12-24_supplementary_datasets_qa.md    # 多数据集拓展（Aalto LPBF + MeltpoolNet）审计与全量实验问答归档（已脱敏）
    ├── 2026-12-25_sci_skills_m5_audit_qa.md       # 定稿表精简、SCI-Skills 3.0.2 专家审核与 M5 统计/结果图闭环归档（已脱敏）
    ├── 2026-12-25_v4_forensic_audit_rebuild_qa.md # 独立实验审计报告全量工程重构与无卡 CPU 零漂移验收归档（已脱敏）
    └── 2026-12-26_audited_3seed_gpu_completion_qa.md # 全 3 随机种子 1,617 次 GPU 训练收官、3,339 份 CSV 零漂移核验与定稿同步（已脱敏）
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

### 02 · 导师视角把关、开题报告与开题答辩全套材料（已按学院新规完成合规交付）
- **学院系统直填稿 & 逐页计时讲稿**：[docs/02_proposal/01_开题报告_系统直填与答辩讲稿.md](docs/02_proposal/01_开题报告_系统直填与答辩讲稿.md)（严格满足 **11 篇中文 + 6 篇外文且全部 ≥ 2021 年**，显式包含 **1 月前做好分析设计、3 月前完成 80%、5 月初项目 100% 且论文撰写 100%**）
- **新大官方模板 Word / PDF 版开题报告**：[docs/02_proposal/开题报告_基于熔池热特征的增材制造孔隙缺陷识别与泛化评估研究.doc](docs/02_proposal/开题报告_基于熔池热特征的增材制造孔隙缺陷识别与泛化评估研究.doc)、[docs/02_proposal/开题报告_基于熔池热特征的增材制造孔隙缺陷识别与泛化评估研究.pdf](docs/02_proposal/开题报告_基于熔池热特征的增材制造孔隙缺陷识别与泛化评估研究.pdf)
- **10 页可视化纯工科学术风（去 AI 模板化）开题答辩 PPT（v3 定稿）**：[docs/02_proposal/开题答辩PPT_基于熔池热特征的增材制造孔隙缺陷识别与泛化评估研究.pptx](docs/02_proposal/开题答辩PPT_基于熔池热特征的增材制造孔隙缺陷识别与泛化评估研究.pptx)（融合 GitHub `dissertation2ppt` 与 `academic-pptx` 学术幻灯片规范：含标准 Booktabs 三线表、一句话结论横幅、三泳道矢量架构图、双工艺 `2,518` 次实验与 300 DPI 可追溯 `Fig1`–`Fig5` 实测图及五节点里程碑时间轴，自述约 4 分 00 秒）
- **服务器全局工作盘点与历史审计**：[docs/02_proposal/02_服务器工作梳理_Thermal_Mamba.md](docs/02_proposal/02_服务器工作梳理_Thermal_Mamba.md)、[docs/02_proposal/03_AUDIT_REPORT.md](docs/02_proposal/03_AUDIT_REPORT.md)
- **新疆大学官方模板与教务流程全集**：[docs/02_proposal/school_templates/](docs/02_proposal/school_templates/)（含 `附件2` 2026新版毕业论文排版范例、`附件5` 开题报告空白模板、`附件8` 2027届全年工作流程、`附件9` 教务系统操作流程 1–7 压缩包及解压版 `.docx`）
- **对话问答归档**：[logs/2026-12-21_advisor_proposal_defense_qa.md](logs/2026-12-21_advisor_proposal_defense_qa.md)

---

### 03 · 独立审计重构零泄漏全 3 随机种子实验套件（`audited_suite_20261225`，总计 `3,339` 次实验 100% 完成，重算漂移 `0.0`）
- **唯一权威实验数据源**：[docs/03_experiments/audited_suite_20261225/README_AUDITED_SUITE.md](docs/03_experiments/audited_suite_20261225/README_AUDITED_SUITE.md)（MSU 表格 `1,038` + MSU 深度 `1,221` + Aalto 表格 `324` + Aalto 深度 `396` + MeltPoolNet 分组表格 `360` = **`3,339` 次零错误、零测试集偷看、无损 `float64` 核验运行**）
- **定稿核心三线表（全 3 种子 Mean±SD、95% CI、配对精确检验与逐构件分解）**：[docs/03_experiments/ALL_PAPER_TABLES.md](docs/03_experiments/ALL_PAPER_TABLES.md)
- **`SCI-Skills (v3.0.2)` M5 验收报告与 5 张 300 DPI 可追溯实验结论图**：[docs/03_experiments/SCI_SKILLS_AUDIT_REPORT.md](docs/03_experiments/SCI_SKILLS_AUDIT_REPORT.md)、[docs/03_experiments/m5_audit_pack/](docs/03_experiments/m5_audit_pack/)
- **实验总控与三数据集核实结论**：[docs/03_experiments/PROGRESS_AND_FINDINGS.md](docs/03_experiments/PROGRESS_AND_FINDINGS.md)
- **SCI 文献调研与 V4 方案设计**：[docs/03_experiments/SCI_Research_Plan_and_GPU_Design.md](docs/03_experiments/SCI_Research_Plan_and_GPU_Design.md)
- **主数据集 MSU DED 无泄漏基线（`1,752/1,752` 零报错）**：[docs/03_experiments/baselines_clean_20261220/summary/BASELINE_SUMMARY.md](docs/03_experiments/baselines_clean_20261220/summary/BASELINE_SUMMARY.md)
- **主数据集 MSU Thermal-Mamba V4 SCI 套件（`280/280` 零报错）**：[docs/03_experiments/tm_v4_sci_20261221/summary/V4_SCI_SUMMARY.md](docs/03_experiments/tm_v4_sci_20261221/summary/V4_SCI_SUMMARY.md)
- **补充数据集 1：Aalto LPBF 316L 光学层析热像 + 铺粉双模态（27 模型 = `324` 表格 + `162` 深度 GPU runs 零报错）**：
  - 深度模型与 Thermal-Mamba V4 全面夺冠汇总：[docs/03_experiments/aalto_lpbf_benchmark/summary/AALTO_DEEP_SUMMARY.md](docs/03_experiments/aalto_lpbf_benchmark/summary/AALTO_DEEP_SUMMARY.md)（跨批次 `A3_LOBO` 上 `Thermal-Mamba V4d` 以 `PoolAP 59.89% / ThCtrAP 76.25% / F1_mid 0.6410` 大幅击穿全部 26 个对比基线的 `28%–36%` 瓶颈！）
  - 18 组表格基线汇总：[docs/03_experiments/aalto_lpbf_benchmark/tabular_results/AALTO_TABULAR_SUMMARY.md](docs/03_experiments/aalto_lpbf_benchmark/tabular_results/AALTO_TABULAR_SUMMARY.md)
- **补充数据集 2：MeltpoolNet 跨 21–25 种合金熔池缺陷分类与尺寸回归**：[docs/03_experiments/meltpoolnet_benchmark/MELTPOOLNET_SUMMARY.md](docs/03_experiments/meltpoolnet_benchmark/MELTPOOLNET_SUMMARY.md)
- **对话问答归档**：[logs/2026-12-21_baselines_and_v4_qa.md](logs/2026-12-21_baselines_and_v4_qa.md)、[logs/2026-12-24_supplementary_datasets_qa.md](logs/2026-12-24_supplementary_datasets_qa.md)

## 后续建议补充目录（按进度扩展）
- `docs/03_experiments/` — 合并 3-seed 显著性检验、V4 `S4b` 误差诊断与 SCI 论文图表
- `docs/04_thesis_draft/` — 毕业论文五章正文撰写、物理归因可视化与查重定稿（目标：5 月初论文撰写完成 100%）
- `logs/` — 按日期归档后续各智能体对话的关键提问与决策记录
