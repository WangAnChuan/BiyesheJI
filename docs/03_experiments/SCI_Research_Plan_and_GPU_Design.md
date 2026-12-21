# SCI 顶刊研究规划与 GPU 实验设计方案
**目标期刊**：*Additive Manufacturing* / *Journal of Intelligent Manufacturing* / *Knowledge-Based Systems* / *Journal of Manufacturing Systems*（SCI Q1）
**阶段性目标**：本科优秀毕业论文
**制定日期**：2026-12-21

---

## 一、阶段一：顶刊与顶会文献调研核心结论

### 1. 同领域（DED/LENS 熔池监测与孔隙预测）技术演进
- **单传感器 CNN 阶段**：如 `PyroNet`（CIRP Annals 2020 / ASME JMSE 2021）、`Res-RCNN`（IEEE Access 2021），主要依赖同轴高温计热像，普遍采用随机帧划分、无跨层外推检验，且孔径回归多用 `ReLU` 易塌缩。
- **多模态融合阶段**：2023–2025 年主流转向**同轴熔池成像 + 离轴红外（IR）/声发射（AE）**联合感知（如 `AnalyserPyro++`, KBS 2025；MWIR/LWIR 混合监测），用同轴捕获局部熔池动力学、用离轴捕获全局热累积与冷却速率。
- **状态空间模型（Mamba / SSM）阶段**：2024–2026 年开始引入线性复杂度状态空间网络（如 `MFN-Mamba`, EAAI 2026；`ResMambaNet`；`FlawNet`）替代高开销 Transformer 处理长序列与高帧率熔池流。

### 2. 顶会（NeurIPS / ICLR / CVPR）可直接借鉴的 3 大核心机制
1. **非对称融合与结构屏蔽（Asymmetric Fusion & Structural Shielding）**
   - ICLR/NeurIPS 关于 *Modality Competition / Strong-Modality Collapse*（如 *Inverted Asymmetric Fusion*、*DAFTED*）表明：对称拼接时，存在跨层/跨环境漂移的辅助模态会破坏主模态的强判别特征。解法是**任务特异性非对称路由**——主检测通路屏蔽易漂移辅助模态，回归通路才引入宏观辅助模态。
2. **多任务尺度解耦与路由（Scale Decoupling & Task Routing）**
   - CVPR *Mod-Squad* 等工作指出：分类任务需要 `LayerNorm` 尺度不变表征，而物理尺寸回归需要保留绝对幅值的尺度等变表征；强行共享单一归一化瓶颈会造成负迁移。
3. **极不平衡与域偏移下的概率校准与阈值偏移（Calibration & Threshold Shift）**
   - NeurIPS *Calibrating Deep Neural Networks using Focal Loss* 指出：Focal Loss 虽然缓解了极不平衡，但在小样本验证集与先验漂移（prevalence shift）下，直接取 PR 曲线上沿阈值会导致严重漏报；结合温和标签平滑/logit 正则、验证集先验/温度校准与**最大间隔中点阈值（Margin-Midpoint Threshold）**可显著提升跨折 F1 与全局排序一致性。

### 3. SCI 顶刊证明模型优势的“六件套”论证范式
1. **无泄漏公平主对比表**：相同输入、单视图无 TTA、附 Block Bootstrap 95% CI 与配对显著性检验；
2. **多协议泛化压力测试**：`S3`（跨层块留出）+ `S4`（因果前推）+ `S3b/S4b`（双重去重敏感性）+ `S2`（随机帧内插参考）；
3. **递进消融阶梯 + 多随机种子稳定性**：每个模块逐一叠加并报告 3-seed 均值±标准差；
4. **失效样本物理归因（Failure Case Anatomy）**：拆解首块微孔（Block 1）vs 体材料大孔（Bulk）、暴露“重复孔径查表记忆”与极端外推帧表现；
5. **硬件效率与实时性帕累托**：`Params (M)`、`GFLOPs`、RTX 3090 `Latency (ms)`、`FPS`，对照 LENS 实际采样间隔（`0.15 s = 150 ms`）；
6. **物理可解释性**：路由/门控权重随层号演化、预测概率时间轴、PR 曲线与误差分布图。

---

## 二、阶段二：1,752 次干净基线实验的 4 大深度诊断发现

基于 `/root/autodl-tmp/baselines_clean_20261220/` 全部 1,752 份逐帧预测文件的定量解剖：

1. **发现一（决定性诊断）：`Thermal-Mamba V3` 的 `S4` 低 F1（0.480）纯属阈值上沿悬崖效应**
   - `S4` 第 5、6、7 折的 `AP` 全部为 **`100.0%`**（完美排序！），正负样本间存在 `0.23–0.77` 的宽阔间隔，孔径误差仅 `23.4 / 23.5 / 50.0 µm`；但 `precision_recall_curve` 把验证阈值卡在了正例下边界（`0.792 / 0.873 / 0.835`），导致 3 折全被判为 `TP=0`！
   - **仅用默认 `th=0.5`（零调参）**，`TM-V3` 的 `S4 PoolF1` 立刻从 `0.4800` 飙升至 **`0.8571`（7 个深度模型第 1！）**，超越 `CNN-BiLSTM (0.7895)`、`PyroNet-2D (0.7500)`、`ResNet-18 (0.7429)`。
2. **发现二：`S3 PoolAP` 偏低（61.8%）源于跨折先验漂移（2.0% vs 5.1%）**
   - `S3` Fold 1 仅用体材料块训练（正例率 2.0%），输出概率整体偏低（`0.01–0.63`），而 Fold 2–10 含首块训练（正例率 5.1%），输出概率在 `0.60–0.95`；
   - 仅用 **100% 验证集阈值中心化（`logit(p) - logit(val_th)`，零测试泄漏）**，`TM-V3` 的 `S3 PoolAP` 从 **`61.79% → 78.56%`（+16.77%）**，反超 `CNN-BiLSTM (61.20%)` 与 `ResNet-18 (60.29%)`。
3. **发现三：跨架构实证“任务特异性模态不对称”（`19D` vs `27D`）**
   - 加入离轴红外（IR）在 **`S4` 上 4/5 步改善孔径 MAE**：`TM-V3` 平均降 `-21.2 µm`（Pooled `50.8 → 27.7 µm`），`AnalyserPyro++` 平均降 `-95.9 µm`（`196.0 → 82.2 µm`）；
   - 但在检测排序上，IR 在 `TM-V3` 的 `S4` 上为 **0 胜 3 平 2 负**（`91.6% → 87.8%`），在 `AnalyserPyro++` 的 `S3` 上甚至拉低 `PoolAP`（`91.5% → 69.8%`）。
4. **发现四：极端 1-shot 去重外推（`S4b` Step 5，帧 691/722/750/776）的断层优势**
   - 剔除重复孔径后，训练集仅剩 1 个体材料大孔样本；该步上 `TM-V3` 误差（`135–349 µm`）显著低于 `CNN-BiLSTM`（`461–558 µm`）与 `RF`（`336–546 µm`），整体 `S4b PosMAE = 67.5 µm` 较第二名低 **53%**。

---

## 三、阶段三：SCI 论文主线与预先承诺的 Go / No-Go 验收标准

### 论文核心故事线（“先审计立标 → 再对症创新”）
1. **审计与基准贡献**：揭示 LENS 孔隙监测中的四大方法学陷阱（随机划分相邻帧泄漏、重复孔径查表记忆、ReLU 回归崩塌、对称融合模态干扰），构建 46 配置 / 1,752 次运行的严格无泄漏可复现基准；
2. **方法创新（`Thermal-Mamba V4`）**：针对基准暴露的三大根因，提出：
   - **校准友好多任务损失 + 间隔中点阈值（Margin-Midpoint Calibration）**（同步公平应用于所有基线对照）；
   - **非对称任务模态路由（Asymmetric Coaxial/IR Routing）+ `[mean, max]` 局部异常池化**；
   - **尺度解耦双峰物理混合回归头（Scale-Decoupled Bimodal Metrology Head）**（攻克首块微孔与体材料大孔双峰域偏移）。

### 预先承诺的 Go / No-Go 验收标准（严禁事后挑指标）
与统一采用相同间隔中点阈值的全部 7 个公平深度基线及最强表格基线相比，`Thermal-Mamba V4` 需达成：
1. **`S4 / S4b` 检测与回归全面领先**：`S4 PoolF1 ≥ 0.80`（较 V3 的 `0.48` 彻底修复）、`S4 PoolAP ≥ 88%`、`S4b PoolAP ≥ 84%` 且 `S4b PosMAE ≤ 65 µm`（继续保持深度模型断层第一）；
2. **`S3 / S3b` 攻克首块域偏移与跨折漂移**：`S3 PosMAE` 从 `337.9 µm` 降至 **`≤ 200 µm`**（`Bk13 MAE ≤ 25 µm`），同时 `S3` 校准后 `PoolAP ≥ 80%`；
3. **多随机种子稳定 & 实时性达标**：3-seed 波动小，RTX 3090 单帧延迟 **`< 5 ms`**（远低于 LENS `150 ms` 帧间隔）。

---

## 四、阶段四：GPU 实验方案设计（总预算约 2.0–2.5 小时 RTX 3090）

| 实验组 | 脚本与配置 | 运行规模 | 预计 GPU 耗时 | 论文对应章节 |
| :--- | :--- | :---: | :---: | :--- |
| **Exp 0（纯 CPU，可随时先跑）** | `recalibrate_all_baselines_fair.py`：在已有 7 个 Phase 2 基线上统一验证默认阈值 vs 间隔中点阈值 | 7 模型 × 4 协议 | **< 10 秒（CPU）** | 证明阈值与校准机制的普适性与公平性 |
| **Exp 1：V4 递进消融阶梯** | `run_tm_v4_sci_suite.py --stage ablation`：`v4a_meanmax_calib` → `v4b_asym_route` → `v4c_asym_bimodal` → `v4d_asym_bimodal_orth`（全 37 折：S3/S3b/S4/S4b/S2） | 4 × 37 = 148 次 | **~85–100 分钟** | 主对比表 + 消融表（逐项归因） |
| **Exp 2：3-Seed 稳定性与显著性检验** | `run_tm_v4_sci_suite.py --stage multiseed`：`v4c` 与最强竞品 `CNN-BiLSTM`、`PyroNet-2D` 在 S3/S4/S4b 上额外补 2 个独立种子（合计 3 seeds） | 3 × 22 × 2 = 132 次 | **~45–55 分钟** | 统计稳健性（Mean±Std + 配对检验） |
| **Exp 3：硬件效率与实时性实测** | `run_tm_v4_sci_suite.py --stage profile`：全部 7 基线 + V4 实测 `Params / GFLOPs / Latency(B=1) / FPS(B=32)` | 8 模型 | **< 1 分钟** | 效率-精度帕累托图与工业部署论证 |
| **Exp 4：可解释性数据导出** | `v4c` 导出 `pi_bulk`（双峰模态权重）、`z_inv/z_eq` 余弦相似度与逐层特征响应 | 自动随 Exp 1 导出 | **0 额外耗时** | 物理机理与可解释性分析图 |

> **执行顺序**：你打开 GPU 后，先跑 1 分钟 `--smoke` 确认零报错 → 一键启动 `Exp 1 + Exp 2 + Exp 3`（全自动断点续跑 + 自动汇总表）。
