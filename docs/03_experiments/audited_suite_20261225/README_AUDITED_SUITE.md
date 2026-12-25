# `audited_suite_20261225` — 零泄漏重设计实验套件与审计闭环档案

本目录针对独立实验审计报告（`Thermal_Mamba_V4_实验审计.md`）指出的全部协议、特征边界、精度序列化、模型选择与统计口径问题，在独立干净目录 `/root/autodl-tmp/audited_suite_20261225/` 中完成了从原始文件哈希锁定到无损 `float64` 预测落盘的全流程重构。

---

## 一、审计问题逐条工程闭环清单（100% 已在无卡 CPU 阶段实测通过）

| 审计编号与核心问题 | 根因定位 | `audited_suite_20261225` 重构修复方案 | 实测校验结果（`step1` / `step4`） |
| :--- | :--- | :--- | :--- |
| **1. `S2` 跨划分层内历史差分污染** | 旧缓存在划分前全局计算层内 5 帧热场差分，随机帧划分 `S2` 下训练帧引用了同层测试帧历史 | 彻底移除全局预计算层内差分；改由 `assemble_split_isolated_features(cache, tr, va, te)` 在各划分内部独立按因果顺序计算历史项，并新增**整层分组 5 折 `S_Layer5F`（层重叠 `= 0`）**替代随机帧协议作为泛化基准 | 全 42 折 `cross_split_history_frames = 0` |
| **2. `S3b / S4b` 依赖测试集真值孔径过滤** | 旧 `S3b / S4b` 读取测试集阳性孔径 `round(d, 4)` 剔除训练/验证同孔径帧，且未保留模型快照 | 废弃任何读取测试集标签的过滤规则；改用纯几何**无标签 1 层物理隔离缓冲协议 `S3_Buf1L`（10 折）与 `S4_Buf1L`（6 折）**，强制 `train / val / test` 任意两集合层间距 `\|L_a - L_b\| >= 2` | 全 42 折 `uses_test_truth = False` |
| **3. 单阳性验证块（`B6` 仅 1 正例）导致选模/阈值高方差，且缺 `Fold 8` 误报率** | 旧 `S3 / S4` 固定相邻单块作验证，遇到 `B6`（1 正例）或 `B8`（0 正例）时阈值不稳定且未单列 `Fold 8` 误报 | 采用确定性不读测试集标签的最近邻块补齐策略，保证**每一折 `val_pos >= 4`**；所有汇总表强制单列零阳性折 `B8` 的误报帧数 `zero_pos_fold_fp_mid` 与误报率 `zero_pos_fold_far_pct` | 全 42 折 `val_pos >= 4`（最小 `4`，最大 `44`） |
| **4. 预测 CSV 有效数字截断导致重算漂移（Aalto 差 `11.78` AP）** | 文本格式化截断（如 `%.6f` 甚至 `%.10g`）及默认近似浮点解析器在树模型叶节点高分并列时翻转排序 | `step2 / step3` 全部采用 Python/pandas 默认 IEEE-754 最短精确往返 `float64` 写出（附主键 `sample_idx, frame/build_name, layer`），读取端统一 `pd.read_csv(..., float_precision="round_trip")` | **1,726 份 CSV 重算 `max_ap_diff = 0.0`、`max_f1_diff = 0.0`、`max_mae_diff <= 2.27e-13`** |
| **5. `V3 / V4c / V4d` 跨协议看测试集选变体嫌疑与单种子混杂** | 不同架构改动与协议间缺乏无测试集偷看的自动选模规则，且仅单种子 | ① 全 9 个主深度模型在 MSU 全 37 个泛化折与 Aalto `A2/A3` 上统一跑 **3 组固定随机种子（`+0, +1000, +2000`）**、统一训练轮次（MSU `35` ep / Aalto `25` ep）、统一验证目标 `val_AP_pct - 25 * val_pos_mae_scaled` 及 3 种阈值口径（`F1_mid / F1_raw / F1_05`）；② 在 `step4` 新增 **`tm_nested_val_auto`**，每折**仅依据内层验证集 `val_obj`** 在 `{TM-V3, TM-V4c, TM-V4d}` 中盲选唯一模型评估测试集 | 预注册锁定于 `PROTOCOL_PRE_REGISTRATION.json`（SHA-256: `0f2d3776...`） |
| **6. IR 因果对齐回退分支、第 44 帧上游冲突与 Aalto 缺省 XML 约定** | 旧脚本保留了最近邻非因果 fallback 分支；Frame 44（`Label=0, Size=0.2373`）缺敏感性分析 | 移除 fallback 并硬断言 `ir_future_count == 0`、`ir_missing_count == 0`；完成第 44 帧三种处理敏感性实验（`primary / exclude / flip`）；逐文件核实 Aalto `1,550` 无 XML 图像与 `OT/Good`、`1,124` 有 XML 图像与 `OT/Defects` 严格 `1:1` 对应 | 全部写入 `step1_cache_audit.log` 与 `msu_frame44_sensitivity.csv` |
| **7. `JIM 21D` 含坐标重复映射与 `MeltPoolNet` 列名跳过/重复工况** | 旧表将含坐标 `JIM 21D` 重复计入 `S1/S2`；MeltPoolNet `'Mn (wt.%)'` 拼写跳过 1 列且随机折含重复输入行 | `JIM 21D` 标记 `contains_coordinates = True` 并唯一隔离至 `S1_CoordRef_NotCoordFree`；MeltPoolNet 修复 `'Mn (wt%)'` 强制 `29/29`（分类）与 `30/30`（回归）零缺失断言，新增零重复输入 `CondGroup5F`、跨文献 `PaperGroup5F` 与跨合金 `MaterialGroup5F` | `0` 跳过列；`CondGroup5F` 与 `MaterialGroup5F` 跨划分完全重复输入行 `= 0` |

---

## 二、已完成的 CPU 阶段实测核心发现

1. **MSU 零跨划分历史表格基线（1,038 折，`msu_tabular/msu_tabular_master_summary.csv`）**：
   - `3D` 基础统计特征在全部无泄漏跨层协议下显著退化：`S3` PoolAP `15.33%–37.79%`，`S3_Buf1L` PoolAP `15.29%–37.36%`，整层 `S_Layer5F` PoolAP `16.94%–25.06%`。
   - 无坐标 `27D` 物理热场描述符将跨层检测大幅拉升：`S3` PoolAP 最高达 `86.35%`（`XGB-27D`，零阳性 `Fold 8` 误报率 `0.0%`），1 层物理缓冲 `S3_Buf1L` PoolAP 达 `84.16%`（`LR-27D`）/ `83.22%`（`RF-27D`，`F1_mid = 0.8060`，`Fold 8 FAR = 0.0%`）。
   - **双峰孔径跨域回归瓶颈透明揭示**：所有表格模型在全建造周期 `S3 / S3_Buf1L / S_Layer5F` 上的 `PoolPosMAE` 均高达 `426.5–497.6 μm`（因 `Fold 1` 首层微孔与稳态层边界大孔存在显著尺度偏移），而在稳态前推 `S4 / S4_Buf1L`（测试集 `L>=25` 阳性均为已在训练块出现过的稳态层首尾边界大孔）上树模型 `PosMAE` 可达 `9.9–36.1 μm`。
   - **第 44 帧标注冲突敏感性（`msu_frame44_sensitivity.csv`）**：主口径清零、剔除该帧、翻转为正例三种处理在 `S3` 与 `S_Layer5F` 上对 `PosMAE` 影响 `< 4.8 μm`，结论高度稳健。
2. **Aalto LPBF 表格基线（324 折，`aalto_tabular/aalto_tabular_master_summary.csv`）**：
   - 彻底消除浮点截断漂移（`max_ap_diff = 0.0`）；从随机划分 `A1_Random5F`（`27D` PoolAP `96.18%–99.12%`）到同构件分块 `A2_IntraBuildBlock10F`（`44.92%–76.79%`）再到跨构件留一 `A3_LOBO3F`（`26.80%–30.43%`，`F1_mid = 0.119–0.230`）呈现清晰的分布漂移阶梯。
3. **MeltPoolNet 辅助物理基准（360 折，`meltpoolnet_tabular/`）**：
   - 消除完全重复工艺条件后（`CondGroup5F`，`Exact_TrainTest_Input_Dups = 0`），树模型在已见实验体系内仍保持高插值精度（4 分类 `MacroF1 = 82.72%`，熔池深度/宽度回归 `XGB MAE = 33.4 / 50.1 μm`），但在**跨文献 `PaperGroup5F`**（分类 `MacroF1 <= 46.91%`，深度/宽度 `MAE >= 97.9 / 307.2 μm`）与**跨合金 `MaterialGroup5F`**（分类 `MacroF1 <= 45.20%`，深度/宽度 `MAE >= 162.1 / 345.0 μm`）下急剧退化，直接印证了增材制造基准测试采用分组泛化协议的必要性。

---

## 三、待开启 GPU 后的统一深度实验执行清单（`launch_gpu_all.sh`）

开启 RTX 3090 后，一键执行 `/root/autodl-tmp/audited_suite_20261225/launch_gpu_all.sh`：
1. **MSU 深度套件（共 `1,221` 次独立训练）**：9 个主模型 × 3 随机种子（`+0, +1000, +2000`）× 37 个零泄漏泛化折（`S3, S3_Buf1L, S4, S4_Buf1L, S_Layer5F`）= `999` 次 + 6 个消融/物理对照模型 × 37 折 = `222` 次；全部保存 `.pt` 最佳权重、逐轮收敛曲线 `epochs/*.csv` 与无损 `float64` 验证/测试预测 `predictions/*.csv`。
2. **Aalto 深度套件（共 `396` 次独立训练）**：9 个主模型在 `A1/A2/A3`（种子 `+0`）及 `A2/A3`（追加种子 `+1000, +2000`）共 `396` 次训练，并在 `step4 --mode full` 中自动输出 `Build 0 / Build 1 / Build 2` 逐构件 `A3_LOBO3F` 明细表与无测试偷看的 `tm_nested_val_auto` 嵌套选模汇总。
3. **无竞争单进程硬件延迟实测（`--profile-only`）** + **全量 `< 1e-11` 重算审计（`step4 --mode full`）**。
