# `M5` 实验结论图（`RESULT` Figures）输入追溯、标准题注与视觉质检报告

- **项目标识**：`biyesheji-thermal-mamba-2026`（方法应用类 `M`，阶段 `M5`）
- **生成脚本**：[`render_m5_result_figures.py`](render_m5_result_figures.py)
- **运行日志**：[`m5_figures_execution.log`](m5_figures_execution.log)
- **像素级数据映射台账**：[`m5_figure_traceability_ledger.csv`](m5_figure_traceability_ledger.csv)（共 `106` 条实测绘出序列，100% 映射至原始零泄漏 CSV 文件、筛选条件与列名，**零硬编码数组、零随机数调用、零 AI 图像生成**）
- **当前门禁状态**：
  - `RESULT` 渲染门禁：**`RENDER_READY -> EXECUTED & QA_PASSED`**（满足 `figure-readiness-gate.md` 全部 8 项前提）；
  - 正文最终插入门禁（`manuscript_insertion_status`）：**待作者审阅确认后解锁为 `allowed`**。

---

## 一、五张核心 `RESULT` 实验结论图清单与标准论文题注（可直接用于毕设第 4 章 / SCI 手稿）

### 图 1（对应表 2）：双工艺数据集评估协议泄漏坍塌与无坐标热特征递进对比图
- **文件**：[`Fig1_Protocol_and_Feature_Progression.png`](figures/Fig1_Protocol_and_Feature_Progression.png) ｜ [`.pdf`](figures/Fig1_Protocol_and_Feature_Progression.pdf) ｜ [`.svg`](figures/Fig1_Protocol_and_Feature_Progression.svg)
- **标准题注**：
  > **图 4-1** 双工艺数据集在不同泛化评估协议与特征维度（`3D → 19D → 27D`）下的池化精确率-召回率曲线下面积（PoolAP）对比：(a) MSU Ti-6Al-4V 激光净成形（DED）数据集从层内随机划分（`S2`, $n=5$）切换至连续 6 层块留出（`S3`, $n_{\text{pos}}=9$）时的性能坍塌及 `19D/27D` 无坐标物理热特征恢复效应；(b) Aalto 316L 激光选区熔化（LPBF）数据集在随机划分（`A1`, $n=5$）、跨连续层块（`A2`, $n_{\text{pos}}=9$）与留一打印批次（`A3_LOBO`, $n_{\text{builds}}=3$）下的跨构件批次泛化瓶颈。

### 图 2（对应表 3）：MSU Ti-6Al-4V DED 跨层块孔径计量与建造时序前推在线监测对比图
- **文件**：[`Fig2_MSU_DED_Metrology_and_Forward_Detection.png`](figures/Fig2_MSU_DED_Metrology_and_Forward_Detection.png) ｜ [`.pdf`](figures/Fig2_MSU_DED_Metrology_and_Forward_Detection.pdf) ｜ [`.svg`](figures/Fig2_MSU_DED_Metrology_and_Forward_Detection.svg)
- **标准题注**：
  > **图 4-2** 主数据集（MSU Ti-6Al-4V DED）公平对齐（`3ch + 27D`）深度学习模型对比结果：(a) 跨连续 6 层块（`S3`, $n_{\text{pos}}=9$ 个含孔独立层块，共 `71` 个 XCT 配准气孔）全帧孔径回归绝对误差 `PosMAE`（柱长，误差棒表示 `10,000` 次 Bootstrap `95% CI`）及首层冷基板微孔区（`B1`）与稳态大孔区（`Bulk13`）误差分解，括号内为相对 `Thermal-Mamba V4d` 的阳性加权精确符号翻转置换检验双侧 $p$ 值；(b) 按建造时序逐段前推（`S4`, `B5–B10`, $n_{\text{pos}}=5$）的在线缺陷检测指标（`MeanAP`、验证集阈值中心化 `ThCtrAP` 与 `Pool F1 × 100`）；(c) `S4` 前推孔径回归均值误差（`PosMAE`）与中位误差（`MedAE`）透明对照。

### 图 3（对应表 4）：Aalto 316L LPBF 跨连续层块统计分布与跨独立打印批次泛化对比图
- **文件**：[`Fig3_Aalto_LPBF_CrossBlock_and_CrossBuild.png`](figures/Fig3_Aalto_LPBF_CrossBlock_and_CrossBuild.png) ｜ [`.pdf`](figures/Fig3_Aalto_LPBF_CrossBlock_and_CrossBuild.pdf) ｜ [`.svg`](figures/Fig3_Aalto_LPBF_CrossBlock_and_CrossBuild.svg)
- **标准题注**：
  > **图 4-3** 外部补充数据集（Aalto 316L LPBF，`2,636` 对精确配准光学层析与铺粉图像）跨层块与跨独立打印批次泛化评估：(a) `A2` 跨连续层块协议（$n_{\text{pos}}=9$ 个阳性层块）下的 `MeanAP`（柱高）、`95% Bootstrap CI`（误差棒）与单块实测分布散点，顶部标注相对 `Thermal-Mamba V4d` 的逐块配对精确 Wilcoxon 符号秩双侧 $p$ 值；(b) `A3_LOBO` 留一打印批次协议（$n_{\text{builds}}=3$ 个独立打印批次，批次阳性率分别为 `3.0%`、`44.1%` 与 `69.8%`）下的池化 `PoolAP`、阈值中心化 `ThCtrAP`、`F1_mid × 100` 及单批次 `F1` 实测值分布。

### 图 4（对应表 5、表 6）：`Thermal-Mamba` 递进模块消融阶梯与物理/校准控制组实验图
- **文件**：[`Fig4_Progressive_Ablation_and_Controls.png`](figures/Fig4_Progressive_Ablation_and_Controls.png) ｜ [`.pdf`](figures/Fig4_Progressive_Ablation_and_Controls.pdf) ｜ [`.svg`](figures/Fig4_Progressive_Ablation_and_Controls.svg)
- **标准题注**：
  > **图 4-4** 模块递进消融与物理先验控制实验结果：(a) `V3 → V4a → V4b → V4c → V4d` 在 MSU `S3` 协议下的全帧 `PosMAE`（含 `95% CI`）与最大极值误差 `MaxAE` 收敛轨迹；(b) 双数据集外推检测轨迹对比，展示子空间正交解耦正则 $\mathcal{L}_{\text{orth}}$（`V4c → V4d`）在 MSU `S4` 与 Aalto `A2 / A3_LOBO` 上的协同增益；(c) MSU `S4` 时序前推下无界 `ReLU` 对比物理有界 `Sigmoid` 回归头、以及纯同轴 `19D` 对比同轴+因果旁轴红外 `27D` 的成对控制实验。

### 图 5（对应表 7）：深度模型硬件在线推理效率与跨工艺泛化精度帕累托前沿图
- **文件**：[`Fig5_Hardware_Efficiency_Pareto.png`](figures/Fig5_Hardware_Efficiency_Pareto.png) ｜ [`.pdf`](figures/Fig5_Hardware_Efficiency_Pareto.pdf) ｜ [`.svg`](figures/Fig5_Hardware_Efficiency_Pareto.svg)
- **标准题注**：
  > **图 4-5** 深度学习模型在 NVIDIA RTX 3090 上的硬件复杂度、在线推理延迟与跨工艺泛化精度帕累托前沿：(a) 单帧在线推理延迟（`Batch=1`，对数横轴，红色虚线标示 LENS `150 ms` 在线采样硬实时上限，散点面积与参数量成正比）与 MSU `S3` 跨层块孔径误差 `PosMAE` 的权衡关系；(b) 模型参数量（对数横轴）与 Aalto `A3_LOBO` 跨打印批次 `ThCtrAP` 的权衡关系。

---

## 二、进入 `M6` 前的 `EXPLANATORY` 方法架构拆图确认提案（依 `figure-readiness-gate.md` 第 4 节）

为避免将复杂双模态架构强塞进单张拥挤流程图，按 `SCI-Skills` 方法图门禁提出以下 **“1 张总览 + 2 张关键机理子图”** 方案（状态：`PLAN_READY`，**待你确认后在 `M6` 阶段正式绘制**）：

1. **拟定方法图 A（方法总览图，位置：毕业论文第 3 章 3.1 节 / SCI 手稿 Section 3.1）**：
   - **标题与职责**：`Thermal-Mamba (V4d)` 双模态熔池热特征孔隙识别与有界计量总体框架图（展示同轴 2D 热像二维状态空间分支 + `19D` 主热场 / `8D` 因果辅助热特征非对称路由分支 $\rightarrow$ 分类/回归双子空间特征及测试期零泄漏验证集边际中点校准完整数据流）。
2. **拟定方法图 B（核心创新模块拆解图，位置：毕业论文第 3 章 3.3–3.4 节 / SCI 手稿 Section 3.3）**：
   - **标题与职责**：(a) 子空间正交解耦正则 $\mathcal{L}_{\text{orth}}$ 阻断层高/批次热基线漂移污染分类边界的几何机理示意；(b) 物理双峰混合有界回归头（冷基板微孔模态 + 稳态层边界大孔模态门控加权）与无界线性头的外推对比示意。
3. **可选方案**：`[方案 1 - 推荐]` 拆分为上述“总览图 A + 核心机理子图 B”两张清晰矢量图（Draw.io / Python 矢量绘制）；`[方案 2]` 合并为单张双栏分面板 `(a)(b)(c)` 方法大图；`[方案 3]` 暂缓绘制，先写 `M6` 正文。
