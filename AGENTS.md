# AGENTS.md — 跨智能体协作约定与项目上下文

如果你是刚接入本仓库的新智能体/新对话，请先按以下顺序快速同步上下文：

1. **读 [README.md](README.md)**：了解仓库结构与当前已完成模块。
2. **读 [docs/01_datasets/02_dataset_deep_audit.md](docs/01_datasets/02_dataset_deep_audit.md)**：获取 2016 与 2023 两个数据集的**全部实测硬事实**（不要重复猜或依赖二手描述）。
3. **读 [docs/03_experiments/PROGRESS_AND_FINDINGS.md](docs/03_experiments/PROGRESS_AND_FINDINGS.md)**：获取基线审计（7 个历史 Bug 修复）、无泄漏基线套件（`1,752/1,752`）与 Thermal-Mamba V4 SCI 套件（`280/280`）的全部实测指标、诚实评估与下一步计划。
4. **读 `logs/` 下的问答日志**：[2026-12-20_dataset_analysis_qa.md](logs/2026-12-20_dataset_analysis_qa.md)（数据集专题）与 [2026-12-21_baselines_and_v4_qa.md](logs/2026-12-21_baselines_and_v4_qa.md)（基线与 V4 改进专题），了解用户目标（SCI Q1 期刊，本科毕设为阶段性目标）与历史提问脉络。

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

## 协作与提交约定

- 每次对话形成阶段性成果或用户提出新问题后，在 `docs/` 下更新/新增对应专题文档，并在 `logs/` 下追加 `YYYY-MM-DD_<topic>_qa.md`。
- **绝对禁止**提交密码、私钥、Token、未脱敏的服务器登录串，或原始大文件（`.zip` / `.avi` / `.pt` / `.ckpt`）。
- 引用本地图片时统一使用仓库内相对路径，保证 GitHub 网页可直接预览。
