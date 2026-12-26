# AGENTS.md — 跨智能体协作约定与项目上下文

如果你是刚接入本仓库的新智能体/新对话，请先按以下顺序快速同步上下文：

1. **读 [README.md](README.md)**：了解仓库结构与当前已完成模块。
2. **读 [docs/01_datasets/02_dataset_deep_audit.md](docs/01_datasets/02_dataset_deep_audit.md)**：获取 2016 与 2023 两个数据集的**全部实测硬事实**（不要重复猜或依赖二手描述）。
3. **读 [docs/02_proposal/01_开题报告_系统直填与答辩讲稿.md](docs/02_proposal/01_开题报告_系统直填与答辩讲稿.md) 与 [docs/02_proposal/school_templates/](docs/02_proposal/school_templates/)**：获取教务系统正式锁定的毕业论文题目、五章论文大纲、学院硬性格式/时间节点要求，以及新疆大学官方毕业论文排版范例（`附件2`）、开题模板（`附件5`）、全年工作流程（`附件8`）与教务系统操作流程 1–7（`附件9`）。
4. **读 [docs/03_experiments/ALL_PAPER_TABLES.md](docs/03_experiments/ALL_PAPER_TABLES.md) 与 [docs/03_experiments/audited_suite_20261225/README_AUDITED_SUITE.md](docs/03_experiments/audited_suite_20261225/README_AUDITED_SUITE.md)**：**后续撰写论文与回复审稿人必须唯一引用 `audited_suite_20261225`（总计 `3,339` 次零跨划分历史、无标签 1 层缓冲 `S3_Buf1L/S4_Buf1L`、整层 `S_Layer5F`、全 3 随机种子对称及零偷看验证盲选 `TM-Nested-Auto` 的无损 `float64` 核验数据，`max_ap_diff = 0.0`），切勿混用已归档的早期 `S3b/S4b` 单种子旧表**。
5. **读 `logs/` 下的三份问答日志**：[2026-12-20_dataset_analysis_qa.md](logs/2026-12-20_dataset_analysis_qa.md)（数据集专题）、[2026-12-21_baselines_and_v4_qa.md](logs/2026-12-21_baselines_and_v4_qa.md)（基线与 V4 改进专题）与 [2026-12-21_advisor_proposal_defense_qa.md](logs/2026-12-21_advisor_proposal_defense_qa.md)（导师把关与开题答辩专题）。

## 必须遵守的硬事实（已核实，勿写错）

- **数据集位置（远程服务器，勿写入凭据）**：`/root/autodl-tmp/Ti6Al4V_LENS_datasets/`
  - `2016_Ti6Al4V_LENS_MeltPool_BulkTemp/`（DOI: `10.7910/DVN/AHYXL9`，1.4 GB，无孔隙标签）
  - `2023_Ti6Al4V_Thermal_Porosity_Cropped/`（DOI: `10.7910/DVN/BWHYEH`，358 MB，含 XCT 孔隙标签）
- **不要再误信 `README.md`（数据集自带）中的“动态居中裁剪 >1000°C 熔池”说法**：抽检 18 帧全部为 2016 `480×752` 中的**固定静态框 `row=[146:346], col=[371:572]`**（`max_diff = 0.000000`）。
- **不要把 `71` 个孔隙帧当成同质分布**：`L1–2` 有 `42` 帧小孔，`L3–11` 有 `3` 帧过渡，`L≥12` 有 `26` 帧大孔且 **100% 位于层首/层尾 2 帧内**（层内中段 `0/1,075`）。
- **不要把 `L≥12` 的 `26` 帧等同于 `26` 个独立物理气孔**：去重后只有 `10` 个唯一 `Porosity Size (mm)` 值。
- **不要按时间戳最近邻对齐 2016 IR 与 2023 Pyro**：两套数据时间轴推算方式不同（最大差 `6.50 s`），最近邻同层匹配率仅 `54.35%`，必须先按 `Layer` 锁定。
- **注意表内索引与传感器伪影**：
  - `Row` = `argmax_row + 1`（1-based），`Column` = `argmax_col`（0-based）。
  - `1,561 / 1,564` 帧含精确 `0.0 °C` 掉零像素（`Pore L≥12` 中位 `37.0` 个 vs `Neg L≥12` `25.0` 个），高频集中在固定竖列（如 `col=21`）。
  - 背景存在 `3.53×` 纵向固定模式条纹噪声。
  - `Frame 216`（Layer 8，`MP Area=7274`）是全画幅测温上漂异常帧；`Frame 1001`（Layer 37 末）是 `Tmax=2107 °C` 极端高温帧；`Frames 1000, 1030, 1070, 1177, 1178` 的 `MP Area=0` 是因为未超过约 `1640 °C` 阈值。

## 本科毕设官方锁定信息与学院硬红线（一票否决项，后续写论文必守）

- **正式锁定题目**：`基于熔池热特征的增材制造孔隙缺陷识别与泛化评估研究`（指导教师：`马梦楠`｜应用研究型｜非立项｜主模型锁定：`Thermal-Mamba`）。
- **参考文献硬性红线**：**中文文献不少于 10 条、外文文献不少于 2 条，且全部文献发表年限不得早于 2021 年**；英文文献用半角标点，中文文献用全角标点（依新大《附件 2》）。
- **工作进度与关键节点**：`2026-12-22 23:59:59` 前完成学院系统（`biyesheji.top`）开题填报与导师审核；`2026-12-31` 前完成开题答辩（自述 ≤5 分钟，去 AI 模板化白底学术 PPT，按开题报告顺序涵盖 6 大检查点）；`1 月前`做好分析设计，`3 月前`项目完成 80%（`3.22–3.26` 中期检查），`5 月初`实现项目完成 100% 且毕业论文撰写完成 100%（`4.23–4.30` 查重，`5.7–5.16` 答辩）。

## 协作与提交约定

- 每次对话形成阶段性成果或用户提出新问题后，在 `docs/` 下更新/新增对应专题文档，并在 `logs/` 下追加 `YYYY-MM-DD_<topic>_qa.md`。
- **绝对禁止**提交密码、私钥、Token、未脱敏的服务器登录串，或原始大文件（`.zip` / `.avi` / `.pt` / `.ckpt`）。
- 引用本地图片时统一使用仓库内相对路径，保证 GitHub 网页可直接预览。
