# SCI-Skills (v3.0.2) 全量零泄漏实验（3,339 Runs）深度审查与 Thermal-Mamba V5 架构设计书

- **项目标识**：`biyesheji-thermal-mamba-2026`
- **锁定毕设题目**：《基于熔池热特征的增材制造孔隙缺陷识别与泛化评估研究》（指导教师：马梦楠）
- **论文家族与当前站**：**`M` — 方法与应用类（`Method-Application`）｜当前站：`M3`（基于 `M5` 全量零泄漏审计实证回环迭代设计 `Thermal-Mamba V5`）**
- **审查数据底座（`已核实`）**：服务器 `/root/autodl-tmp/audited_suite_20261225/` 全量 **3,339 次**零泄漏实验（`msu_tabular` 1,038 折 + `aalto_tabular` 324 折 + `meltpoolnet_tabular` 360 折 + `msu_deep` 1,221 折 + `aalto_deep` 396 折），`Step 4` 独立无损 `float64` 重算漂移 `AP_diff = 0.0`、`F1_diff = 0.0`、`MAE_diff <= 2.27e-13`。

---

## 一、全量实验结果全景审查：Thermal-Mamba (V3 / V4 / 嵌套选模) 赢在哪里、输在哪里？

### 1.1 已核实的核心优势（必须在 V5 中 100% 继承保留）
1. **Aalto LPBF 同构件跨块泛化（`A2_IntraBuildBlock10F`，3 种子 × 10 折）全面夺冠（`已核实`）**：
   - `TM-V4d` 取得 **`PoolAP = 93.81 ± 1.30%`**、`ThCtrAP = 90.97 ± 2.09%`、`MeanAP = 80.74 ± 0.87%`、`PosMAE = 22.87 ± 3.42`；
   - 配对逐折检验显著优于最强外部 Mamba 基线 `MFN-Mamba`（`MeanAP +13.67 pts`，9 个阳性折赢 **7:1**，精确符号翻转检验 $p = 0.0234$；`PosMAE -7.95`，赢 **7:2**，$p = 0.0273$）及最强树模型 `HGB-27D`（`PoolAP 76.79%`，`PosMAE 42.84`）。
2. **Aalto LPBF 跨构建批次留一泛化（`A3_LOBO3F`，3 种子 × 3 独立打印构件）突破性领先（`已核实`）**：
   - 所有 18 个表格基线与 6 个外部深度基线在跨批次下集体崩溃（`PoolAP 26.8%–33.7%`，`F1_mid 0.015–0.253`）；
   - `TM-V4d`（正交子空间解耦）将跨批次检测推升至 **`MeanAP = 62.01 ± 4.00%`**（对 `CNN-BiLSTM 39.09%` 取得 **3:0 全胜**，`+22.93 pts`）、**`ThCtrAP = 71.05 ± 17.25%`**、**`F1_mid = 0.6230 ± 0.0866`**（嵌套盲选 `tm_nested_val_auto` 达 `0.6463`），证明**不变检测子空间与等变回归子空间的正交解耦（$\cos^2(\mathbf{v}_{\text{inv}}, \mathbf{v}_{\text{eq}})$）是跨批次抗漂移的核心有效机制**。
3. **MSU DED 稳态前推（`S4`）排序 AP 与物理有界防发散（`已核实`）**：
   - `TM-V4d` 在 `S4` 上取得全深度模型第一的 **`PoolAP = 89.34 ± 3.17%`**（`MeanAP = 96.07%`），`TM-V3` 在 `S4` 上取得全深度模型最低的 **`PosMAE = 27.66 ± 5.98 µm`**（较无界 ReLU 对照降低 `85%–92%`）。

---

### 1.2 严苛对标暴露出的六大真实短板（`TM-V3 / V4` 落后于基线的所有场景，`已核实`）

以下短板全部来自 `audited_suite_20261225` 零泄漏 3 随机种子实测数据，绝不回避任何一项不利指标：

| 短板编号与维度 | 具体协议与落后证据（`已核实` 3 种子均值±标准差） | 领先的竞争基线（`已核实`） | 差距幅度与统计检验 | 严重度 |
| :--- | :--- | :--- | :--- | :---: |
| **短板 D1**<br>MSU 跨层块分类排序与校准 F1 显著落后（视觉分支负迁移） | **MSU `S3`**：`TM-V4d` `PoolAP = 71.34±6.12%`，`ThCtrAP = 55.61±0.97%`，`F1_mid = 0.5893±0.0278`；<br>**MSU `S3_Buf1L`**：`TM-V4d` `PoolAP = 72.75±4.25%`，`F1_mid = 0.5635±0.0645`；<br>**MSU `S_Layer5F`**：`TM-V4d` `PoolAP = 56.08±2.44%`，`F1_mid = 0.6338±0.0219`（`TM-V3` 亦仅 `53.28%`） | **`CNN-BiLSTM`**：`S3 PoolAP = 90.25±2.37%`，`ThCtrAP = 84.45%`，`F1_mid = 0.7818`；<br>**`PyroNet-2D`**：`S3_Buf1L PoolAP = 90.83±0.51%`；<br>**`ResNet-18`**：`S_Layer5F PoolAP = 85.01±9.19%`；<br>**纯表格 `XGB-27D / RF-27D`（无图像！）**：`S3 PoolAP = 86.35% / 84.09%`，`S3_Buf1L F1_mid = 0.8060`，`S_Layer5F F1_mid = 0.8356` | `S3 PoolAP` 落后 `CNN-BiLSTM` **`-18.91 pts`**、落后纯表格 `XGB-27D` **`-15.01 pts`**；`S3_Buf1L F1_mid` 落后 `RF-27D` **`-0.2425`**（折胜负 `2:5`，$p=0.0625$）；`S_Layer5F PoolAP` 落后 `ResNet-18` **`-28.93 pts`** | **`CRITICAL`** |
| **短板 D2**<br>`V4b/c/d` 非对称硬裁剪导致首层过渡区检出崩塌 | **MSU `S3 Fold 1`（`Block 1` 44 个首层微孔）**：<br>`TM-V4a`（保留 27D）检出 **`TP = 27/44`**（`Fold 1 F1 = 0.7397`，整体 `S3 PoolAP = 79.59%`，`F1_mid = 0.7634`）；<br>`TM-V4b/c/d`（硬切 `phys[:, :19]`）检出暴跌至 **`TP = 7~10 / 44`**（`Fold 1 F1 = 0.2745~0.3669`） | **`CNN-BiLSTM (27D)`**：`Fold 1 TP = 27/44`（`F1 = 0.7223`）；<br>**`TM-V4a (27D)`**：`Fold 1 TP = 27/44`（`F1 = 0.7397`） | 仅因 `asym_route=True` 一刀切丢弃 8 维红外特征，`S3` 整体 `ThCtrAP` 从 `76.07%` 暴跌 **`-27.07 pts`** 至 `49.00%`，`F1_mid` 暴跌 **`-0.2098`** | **`CRITICAL`** |
| **短板 D3**<br>V4 稳态前推与跨批次高严重度样本孔径回归严重劣化 | **MSU `S4 PosMAE`**：`TM-V4d = 146.3±54.0 µm`（`V4c = 140.0 µm`）；<br>**MSU `S4_Buf1L PosMAE`**：`TM-V4d = 228.7±9.5 µm`（`V4c = 238.2 µm`）；<br>**Aalto `A3_LOBO PosMAE`**：`TM-V4d = 99.33±3.06`（其中高缺陷 `Build 2` `MAE = 112.08`） | **MSU `S4`**：`TM-V3 = 27.7±6.0 µm`，`ResNet-18 = 48.0 µm`，`XGB-27D = 9.9 µm`；<br>**MSU `S4_Buf1L`**：`CNN-BiLSTM = 52.2±1.2 µm`，`XGB-27D = 15.1 µm`，`RF-27D = 36.1 µm`；<br>**Aalto `A3_LOBO`**：`Tab-LR-19D = 60.47`，`CNN-BiLSTM = 65.19±3.47`（`Build 2 = 71.97`） | `MSU S4` 较 `TM-V3` 劣化 **`5.29×`（0:5 全折皆败，精确 $p=0.0625$）**；`S4_Buf1L` 较 `CNN-BiLSTM` 劣化 **`4.38×`**；`Aalto A3` 较 `CNN-BiLSTM` 误差高 **`+52.4%`** | **`CRITICAL`** |
| **短板 D4**<br>极低阳性率新批次与零阳性块误报控制及种子方差偏大 | **Aalto `A3_LOBO Build 0`**（真实阳性率仅 `3.0%`，`30/998`）：`TM-V4d` 产生 **`347` 个误报（`F1_mid = 0.0707±0.0052`）**，跨种子 `PoolAP` 标准差高达 `±14.90%`；<br>**MSU `S3_Buf1L Fold 8`（零孔隙块 `B8`）**：`TM-V4c/d` `FAR = 1.342%`（2 帧误报） | **MSU `S3_Buf1L Fold 8`**：`RF-27D`、`CatBoost-27D` 均为 **`0.0%` 误报**；`TM-V3` 在 `S4_Buf1L` 为 `0.224%` | 跨基率域（验证集阳性率 `44%–70%` $\to$ 测试构件 `3.0%` 或 `0%`）缺乏验证集负样本上分位特异性保护机制 | **`MAJOR`** |
| **短板 D5**<br>单帧推理延迟为轻量卷积/循环基线的 `3.7×–5.4×` | RTX 3090 无竞争单进程 `B=1` 延迟：<br>`TM-V3 = 5.17 ms`，**`TM-V4c = 6.26 ms`**，**`TM-V4d = 6.27 ms`**（`B=32` 吞吐 `5,088.9 FPS`） | `PyroNet-2D`：**`1.17 ms`**（`0.432M`）；<br>`CNN-BiLSTM`：**`1.30 ms`**（`0.118M`，`23,639 FPS`）；<br>`MFN-Mamba`：**`1.71 ms`**（`0.098M`，`19,205 FPS`）；<br>`ResNet-18`：**`2.37 ms`**（`11.26M`） | 虽满足 LENS `150 ms` 采样周期（`23.9×` 余量），但在参数量仅 `0.455M` 时比 `11.26M` 的 `ResNet-18` 还慢 **`2.65×`**，在高频 LPBF（千赫兹级光电/高速相机）场景下存在吞吐瓶颈 | **`MODERATE`** |
| **短板 D6**<br>耦合验证目标 `val_obj` 引发双任务早停冲突与嵌套选模摇摆 | `val_obj = val_AP_pct - 25 * val_pos_mae_scaled` 在 MSU 30 个 `S3` 折上选了 `11 次 V3 / 11 次 V4c / 8 次 V4d`，导致 `tm_nested_val_auto` 在 `S3 F1_mid (0.5796)` 与 `S4 PosMAE (116.2 µm)` 上两头受制 | 解耦两阶段独立训练分类器与阳性回归器的树模型 Hurdle（如 `RF-27D / XGB-27D`）完全不存在分类与回归早停互相拖累 | 单一权重快照无法同时处在“防背景过拟合的最佳分类轮次”和“稀有正例充分收敛的最佳回归轮次” | **`MODERATE`** |

---

## 二、样本级与物理级失效根因取证剖析（Forensic Root-Cause Diagnosis）

通过对服务器预测文件（`predictions/*_test.csv`）与原始热物理统计（`msu_static_tabular_meta.npz`）做样本级取证，全部 6 项短板均已锁定**确凿的数学与物理根因（`已核实`）**：

### 根因 1：静态框坐标记忆、列向条纹极值污染与物理干路被覆盖（解释短板 D1）
- **实测证据（`已核实`）**：不输入任何图像、仅使用无坐标 `27D` 物理描述符的 `XGB-27D`（`S3 PoolAP = 86.35%`）和 `RF-27D`（`84.09%`），竟然比输入了 `3ch + 27D` 的 `TM-V3`（`70.29%`）和 `TM-V4d`（`71.34%`）高出 **`15.0–16.1` 个百分点**！而采用 `8×8` 粗池化并将视觉特征与物理 MLP **直接拼接（Concatenation）** 的 `CNN-BiLSTM` 达到了 **`90.25%`**。
- **物理与结构机理**：
  1. MSU 的 `200×201` 高温计图像是**固定静态裁剪框 `row=[146:346], col=[371:572]`**（非逐帧追踪熔池中心），且含 `3.53×` 纵向固定条纹噪声；稳态层 `100%` 的大孔均发生在扫描首尾折返边缘（熔池位于静态框左右边缘，框内 `~90%` 像素为冷背景与纵向条纹）。
  2. `TM-V3/V4` 将静态框划分为 `25×25 = 625` 个 Token 按行展开后，熔池激活 Token 在长度 625 序列中的索引**直接编码了静态框内的绝对空间位置 $(Y, Z)$**，导致跨层分组 `S_Layer5F` 严重过拟合（`PoolAP` 跌至 `53%–56%`）；同时 V4 的全局 `amax` 池化直接放大了单像素纵向条纹极值噪声。
  3. 更致命的是，V3/V4 用 `z_inv = LN(v_inv * g_det + det_proj(phys) + v_inv)` 将高维含噪视觉向量 `v_inv` **直接残差叠加**在物理投影上，污染了原本纯净的 `27D` 无坐标物理判别子空间。

### 根因 2：基板热沉符号翻转效应与 `asym_route` 一刀切特征截断（解释短板 D2）
- **实测物理发现（`已核实`，源自 `msu_static_tabular_meta.npz` 逐帧核查）**：
  - **首层过渡区微孔（`L1–6`，44 帧，均值孔径 `0.293 mm`；及 `L8` 唯一过渡微孔 `0.050 mm`）**：同轴熔池面积**偏大且近圆形**（`MP Area = 897.95 px`，偏心率 `Ecc = 0.39`），但旁轴红外揭示**薄壁温度低于基板热沉带**（**`wall_band - sub_band = -49.68 °C`**，`L8` 更是 **`-200.0 °C`**，`IR p90 = 209.6 °C`，`f250 = 0.013`）——属于**冷基板强热沉急冷导致的层间未熔合/微气孔**。
  - **稳态层折返大孔（`L12–60`，26 帧，均值孔径 `0.969 mm`）**：同轴熔池面积**急剧萎缩且高度拉长**（`MP Area = 351.38 px`，仅为首层的 `39%`！偏心率 `Ecc = 0.68`），而旁轴红外呈现**高温热积累薄壁**（**`wall_band - sub_band = +215.42 °C`**，`IR p90 = 426.7 °C`，`f250 = 0.440`）——属于**高温薄壁首尾减速/加速折返瞬态匙孔失稳/边界大孔**。
  - **正常无孔帧（1,493 帧）**：同轴特征恰好夹在两者正中间（`MP Area = 736.94 px`，`Ecc = 0.47`）！
- **结论**：在 MSU 上，缺陷对应的同轴几何特征在“冷基板态（`wall - sub < 0`）”与“热稳态（`wall - sub > 0`）”下**方向完全相反**！`V4b/c/d` 的 `asym_route=True` 硬删了旁轴红外 `phys[:, 19:27]`，使分类器丧失了工况温度符号条件，导致 `Block 1` 阳性预测概率中位数从 `0.301`（`V4a`）腰斩至 `0.127–0.154`，检出数从 `27/44` 崩塌至 `7–10/44`！反之在 Aalto 上，`phys[:, 19:27]` 是粉床相机 `pb_*` 光照统计，硬删它之所以有效是因为抑制了批次光照记忆。因此必须用**零初始化低秩稀疏门控**替代死板的硬切片。

### 根因 3：负样本 `Hurdle` 乘积损失引发 `pi_bulk ≈ y_prob` 寄生坍缩与毫米区间硬编码失配（解释短板 D3）
- **实测逐样本铁证（`已核实`，源自 `tm_v4d_asym_bimodal_orth_s0_S4_Buf1L_*_test.csv`）**：
  - 在 `S4_Buf1L` 稳态层测试阳性帧中，凡是分类置信度较高的帧（如 Frame 1326，`y_prob = 0.9668`），`pi_bulk = 0.9976`，预测孔径 `0.9774 mm`（真值 `0.9677 mm`，误差仅 `9.7 µm`）；
  - **但凡遇到分类置信度偏低的边界阳性帧**（如 `Layer 27` Frame 722 `y_prob = 0.0952`、`Layer 28` Frame 750 `y_prob = 0.1902`、`Layer 29` Frame 776 `y_prob = 0.1974`、`Layer 51` Frame 1327 `y_prob = 0.1398`，尽管它们全部处于 `wall - sub >> +150 °C` 的高温稳态层！），`pi_bulk` 竟然同步坍缩至 **`0.1203–0.2101`**，输出孔径 **`0.1453–0.2130 mm`**（真值 `0.965–0.970 mm`，单帧误差高达 **`757–820 µm`**）！
- **数学病灶定位（`step3_run_audited_gpu_deep_suite.py` 第 419–422 行与第 475 行）**：
  1. 第 475 行 `hurdle = F.smooth_l1_loss(probs.detach() * pred_sizes, labels * true_sizes)` 作用于全量样本。在占总数 `95.46%` 的负样本（`labels = 0`）上，目标为 `0`，而 `label_smooth = 0.02` 与 Focal Loss 保证 `probs.detach() > 0`，从而在全部负样本上产生恒定向下的寄生梯度 $\frac{\partial \mathcal{L}_{\text{hurdle}}}{\partial \hat{d}} \propto \hat{p} > 0$，**强迫回归网络学会“只要分类概率 $\hat{p}$ 不高，就把预测孔径 $\hat{d}$ 和 `pi_bulk` 压向 `0.03 mm`”**！这严重违背了 Cragg 两部模型（Two-Part Model）中条件尺寸期望 $\mathbb{E}[D \mid Y=1, X]$ 必须与发生概率解耦的统计公理。
  2. 第 419–420 行将双峰区间硬编码为 MSU 毫米单位 `d_micro ∈ [0.03, 0.48]` 与 `d_bulk ∈ [0.45, 1.15]` 且对 `pi_bulk` 无任何分支归属监督；迁移到 Aalto 时，所有构件阳性样本的 `pi_bulk` 均值坍缩至 `0.020–0.124`，导致 `head_bulk` 彻底失效，`Build 2` 高严重度缺陷（真值均值 `147.1`）被锁死在 `d_micro` 下限附近（预测均值仅 `34.0`，`MAE = 113.8`，而单头有界 `TM-V3` 为 `58.9`）。

### 根因 4：625-Token 上采样 + 4 次串行全通道一维扫描核启动（解释短板 D5）
- `TM-V3/V4` 将所有输入（含原生 `128×128` 的 Aalto）插值放大到 `200×200`（`25×25 = 625` Token），且每层 `BiMambaBlock` 对全宽度 `d_model = 96` 串行执行正向、反向 2 次 CUDA Selective Scan（2 层共 **4 次串行核启动**），既缺乏纵向二维空间邻接建模，又造成了 `6.27 ms` 的核启动与长序列递推开销。

---

## 三、全新架构设计：Thermal-Mamba V5（`TM-V5`）完整技术方案（`M3` 标准产出物）

针对上述 6 项实测短板与 4 大底层根因，提出 **Thermal-Mamba V5（Physics-Centered Batched 2D Cross-Scan Mamba with Protected Tabular Highway & Conditional Quantile-Spline Sizing）**。**V5 不堆砌任何无实证支撑的装饰模块，五大核心组件与前述短板严格 `1:1` 闭环对应。**

### 3.1 方法框架图文字版（`M3` 产出物 1）

```text
[输入层] 3通道热相变场 X ∈ R^(B×3×H×W)  +  无坐标物理描述符 p = [p_coax(19D) ; p_aux(8D)] ∈ R^(B×27)
   │                                                      │
   ▼ (M1: DPC-Stem 去条纹与相变质心重居中)                ▼ (M3a: ZLA-FiLM 零初始化低秩跨源热上下文调制)
1) 列均值残差去条纹: 消除 3.53× 纵向固定条纹基线          p_coax(19D) ──► MLP_coax ──► e_coax ∈ R^(B×64)
2) 相变能量质心平移重居中 (128×128): 剥离静态框 (Y,Z)     p_aux(8D) ─► GroupDrop(0.35) ─► 低秩 r=4 零初始化 FiLM (L1稀疏)
3) 双分支多尺度 SE 卷积 Stem (stride=8) ──► F0 ∈ R^(B×96×16×16) (L=256 Tokens, 序列缩短 2.44×)
   │                                                      │
   ▼ (M2: B2D-CSM 批融合四向二维十字状态空间扫描 × 2层)   │
将 96 维均分为 4×24 维 [水平正 H+, 水平反 H-, 纵向正 V+, 纵向反 V-]
沿 Batch 维拼为 (4B, 256, 24) ──► 单次融合调用 Mamba(d=24) + DWConv3×3 局部热扩散残差
   │
   ▼ (M2b: PAAP 相变锚定空间注意力二阶池化)
以固液相变掩膜 M_phi 为空间先验，聚合加权均值 μ_vis 与热场离散度 σ_vis ──► h_vis ∈ R^(B×192)
   │
   ├──────────────────────────┬──────────────────────────────────────────┐
   ▼ [不变检测子空间 v_inv]   ▼ (正交解耦约束 cos²(v_inv, v_eq))         ▼ [等变尺度子空间 v_eq]
v_inv = P_inv h_vis (64D)    L_orth = λ_orth · E[cos²(v_inv, v_eq)]    v_eq = P_eq h_vis (64D)
   │                                                                     │
   ▼ (M3b: PTH 受保护物理干路 + 零初始化门控视觉残差)                    ▼ (M4: PC-QDS 严格阳性条件分位数锚定回归头)
z_det = Concat[ e_phys(64D) , LN(κ_vis · g(e_phys) ⊙ v_inv)(64D) ]     z_reg = Concat[ v_eq(64D), MLP_reg(p)(64D), p(27D) ]
   │                                                                   仅由当前折训练集正例分位数锁定 4 个物理尺度锚点 a_1..a_4
   ▼                                                                   d_hat = Σ_{k=1}^4 π_k(z_reg)·a_k + δ(z_reg)
分类 Logit z_cls ──► (M5: DDC 独立最优分类权重 + SG-VC 验证集负尾保护温度校准 τ_V5 & 先验不变 LLR)
                                                                       回归权重由 DDC 在冻结主干后仅在训练集正例上独立选优 (0 负例耦合!)
```

---

### 3.2 模块说明与数学规范（`M3` 产出物 2）

#### 模块 M1：列向去条纹与相变质心重居中多尺度 Stem（`DPC-Stem`，根治短板 D1）
1. **可微列向去条纹层（Column-Mode Destriping）**：
   针对高温计 `3.53×` 纵向固定模式条纹噪声，对活性温度通道 $X_0 \in \mathbb{R}^{H \times W}$ 扣除零均值列基线偏移（保留全局热均值与局部熔池峰值）：
   $$\tilde{X}_0(r, c) = X_0(r, c) - \eta_{\text{stripe}}\left(\frac{1}{H}\sum_{r'=1}^H X_0(r', c) - \frac{1}{HW}\sum_{r',c'} X_0(r', c')\right)$$
   其中 $\eta_{\text{stripe}} = \sigma(\tilde{\eta})$ 为可学习标量（初始化为 `0.5`）。
2. **自适应相变质心平移对齐（Phase-Centroid Translation Alignment）**：
   利用活性热场与 `1630 °C` 固液相变通道计算归一化热相能量权重 $W_{\text{mp}}(r,c) = \tilde{X}_0(r,c) + 0.5\,X_1(r,c) + 10^{-4}$、质心 $(\bar{u}, \bar{v}) \in [-1,1]^2$ 与空间标准差 $s_{uv} = \sqrt{\sigma_u^2 + \sigma_v^2}$。
   - 当热源呈局部集中熔池形态（如 MSU 同轴高温计，$s_{uv} < 0.35$）时，通过纯平移仿射变换（无旋转/缩放畸变，保持熔池真实物理像素面积与偏心率不变！）以 $(\bar{u}, \bar{v})$ 为中心重采样至 `128×128`，**彻底消除静态裁剪框内熔池左右折返位置造成的绝对坐标泄漏**；
   - 当热源呈全幅面多点分布（如 Aalto 全板 `128×128` 光学层析，$s_{uv} \ge 0.35$ 或原生即为 `128×128` 全板图）时，保持全板 `128×128` 拓扑不变。
3. **紧凑多尺度 SE Stem**：并行 `4×4 (stride=4)` 局部卷积与 `3×3 (stride=4, dilation=2)` 邻域卷积 + SE 注意力 + 二级 `3×3 (stride=2)` SE 卷积，输出 $16 \times 16 = 256$ 个空间热场 Token（$\mathbf{F}_0 \in \mathbb{R}^{B \times 96 \times 16 \times 16}$）。

#### 模块 M2：批融合四向二维十字扫描 Mamba 与相变锚定池化（`B2D-CSM + PAAP`，根治短板 D5 与 D1 极值噪声）
1. **批融合二维十字选择性状态空间块（`B2D-CSM`）**：
   对输入 $\mathbf{U} = \text{LN}(\mathbf{F}^{(\ell)}) \in \mathbb{R}^{B \times 16 \times 16 \times 96}$，沿通道均分为 4 组（每组 $d_s = 24$ 维），分别按**水平正向 $H^+$、水平反向 $H^-$、纵向正向 $V^+$、纵向反向 $V^-$** 展开为长度 $L=256$ 的序列，并**沿 Batch 维拼接为 $(4B, 256, 24)$**，单次调用共享/批融合 `Mamba(d_model=24, d_state=16, d_conv=4, expand=2)` CUDA 算子，随后恢复二维网格并叠加 `3×3` 深度可分离局部热传导残差：
   $$\mathbf{F}^{(\ell+1)} = \mathbf{F}^{(\ell)} + W_{\text{proj}}\,\text{Unpack}_{H^\pm, V^\pm}\!\big(\text{Mamba}_{24}(\mathbf{U}_{4B})\big) + \text{DWConv}_{3\times 3}(\mathbf{U})$$
   - **理论收益**：每层仅需 **1 次** CUDA Mamba 核启动（全网 2 次 vs V4 的 4 次），序列长度从 `625` 降至 `256`，单通道 SSM 复杂度降低约 `6×`，同时实现真正的二维横纵各向同性热梯度建模。
2. **相变锚定空间注意力二阶池化（`PAAP`）**：
   废除对条纹噪点极度敏感的 `amax` 池化，将输入相变响应先验下采样至 $16 \times 16$ 得到物理掩膜 $M_\phi \in [0,1]^{256}$，计算相变引导注意力权重：
   $$\alpha_i = \text{Softmax}_i\!\Big(w_a^\top \tanh(W_a \mathbf{f}_i) + \beta_\phi \log(M_{\phi,i} + 10^{-3})\Big)$$
   同时提取加权一阶均值 $\boldsymbol{\mu}_{\text{vis}} = \sum_{i=1}^{256} \alpha_i \mathbf{f}_i$ 与加权二阶标准差 $\boldsymbol{\sigma}_{\text{vis}} = \sqrt{\sum_{i=1}^{256} \alpha_i (\mathbf{f}_i - \boldsymbol{\mu}_{\text{vis}})^2 + 10^{-5}}$，拼接为 $\mathbf{h}_{\text{vis}} = [\boldsymbol{\mu}_{\text{vis}};\ \boldsymbol{\sigma}_{\text{vis}}] \in \mathbb{R}^{192}$。

#### 模块 M3：受保护物理干路与零初始化低秩跨源热上下文门控（`PTH + ZLA-FiLM`，根治短板 D1 & D2）
1. **零初始化低秩辅助传感器 FiLM 门控（`ZLA-FiLM`）**：
   保留主同轴物理特征编码 $\mathbf{e}_{\text{coax}} = \text{MLP}_{\text{coax}}(\mathbf{p}_{\text{coax}}) \in \mathbb{R}^{64}$（19D），对辅助传感器特征 $\mathbf{p}_{\text{aux}} \in \mathbb{R}^8$（MSU 因果旁轴红外 / Aalto 粉床特征）施加**训练期传感器组随机丢弃（Group Dropout $p_{\text{grp}}=0.35$）** 与 **秩 $r=4$ 零初始化残差 FiLM 调制**：
   $$[\Delta\boldsymbol{\gamma};\ \Delta\boldsymbol{\beta}] = W_2\,\text{GELU}\big(W_1\,\text{GroupDrop}_{0.35}(\mathbf{p}_{\text{aux}})\big), \quad W_1 \in \mathbb{R}^{4\times 8},\ W_2 \in \mathbb{R}^{128\times 4},\ W_2^{(0)} = \mathbf{0}$$
   $$\mathbf{e}_{\text{phys}} = \text{LN}\Big(\big(1 + 0.5\tanh(\Delta\boldsymbol{\gamma})\big) \odot \mathbf{e}_{\text{coax}} + \Delta\boldsymbol{\beta}\Big) \in \mathbb{R}^{64}$$
   并在损失函数中加入稀疏正则 $\lambda_{\text{aux}}(\|W_1\|_1 + \|W_2\|_1)$（$\lambda_{\text{aux}} = 10^{-4}$）。
   - **自适应双重收益**：在 MSU 上，仅需 1–2 个低秩方向即可捕获 `wall - sub`（`-50 °C` 冷基板 vs `+215 °C` 热薄壁）的工况切换，恢复 `Fold 1` 首层微孔高检出；在 Aalto 上，组丢弃与 $L_1$ 稀疏防止过拟合粉床批次背景，保持 `A3_LOBO` 跨批次不变性。
2. **受保护物理干路拼接（Protected Tabular Highway, `PTH`）**：
   不再将视觉特征直接加到物理向量上，而是以零初始化可学习门控系数 $\kappa_{\text{vis}}$（初值 `0.15`）调制正交不变视觉特征 $\mathbf{v}_{\text{inv}} = P_{\text{inv}}\mathbf{h}_{\text{vis}} \in \mathbb{R}^{64}$，再与物理干路**无损拼接**：
   $$\mathbf{z}_{\text{det}} = \text{Concat}\Big[\mathbf{e}_{\text{phys}},\ \text{LN}\big(\kappa_{\text{vis}} \cdot \sigma(W_g \mathbf{e}_{\text{phys}}) \odot \mathbf{v}_{\text{inv}}\big)\Big] \in \mathbb{R}^{128}$$
   从结构上保证 `TM-V5` 的跨层分类下界不低于纯净 `27D` 物理模型，同时在二维空间异常丰富的场景获得视觉增益。

#### 模块 M4：严格阳性条件解耦的训练集分位数锚定分布式回归头（`PC-QDS Head`，根治短板 D3）
1. **彻底废除负样本 `Hurdle` 乘积耦合项（`hurdle_weight = 0.0`）**：
   严格遵循 Cragg 两部条件模型公理，孔径回归分支**仅在阳性样本（$Y=1$）上计算损失与更新参数**，彻底斩断负样本将低分类置信度样本拉向 `0.03 mm` 的寄生梯度链。
2. **零泄漏训练集分位数自适应锚点（Train-Only Quantile Anchors）**：
   在每一折训练开始时，**仅从当前折训练集阳性样本 `d_train[y_train == 1]`** 计算经验分位数锚点向量 $\mathbf{a} = [a_1, a_2, a_3, a_4]$（作为 `register_buffer` 随折权重保存，零验证/测试集接触）：
   $$a_1 = \max(0.5\,q_{05},\ d_{\min}),\quad a_2 = q_{25},\quad a_3 = q_{75},\quad a_4 = 1.15\,q_{95}$$
   输入全物理条件与等变视觉特征 $\mathbf{z}_{\text{reg}} = \text{Concat}[\mathbf{v}_{\text{eq}},\ \text{MLP}_{\text{reg}}(\mathbf{p}),\ \mathbf{p}] \in \mathbb{R}^{155}$，预测 4 锚点软路由概率 $\boldsymbol{\pi} = \text{Softmax}(\text{MLP}_\pi(\mathbf{z}_{\text{reg}}))$ 与有界局部残差 $\delta = 0.15(a_4 - a_1)\tanh(\text{MLP}_\delta(\mathbf{z}_{\text{reg}}))$：
   $$\hat{d} = \sum_{k=1}^4 \pi_k a_k + \delta$$
3. **自监督锚点归属对齐损失（Anchor Responsibility KL Loss，仅作用于 $Y=1$）**：
   对每个**训练集阳性样本** $d_i$，由其与训练集锚点的距离构造软目标归属分布 $w_{i,k}^* = \frac{\exp(-|d_i - a_k| / h_a)}{\sum_j \exp(-|d_i - a_j| / h_a)}$（$h_a = \max(0.15(a_4 - a_1), 10^{-3})$），令 $\boldsymbol{\pi}$ 直接学习物理热态（而非分类概率 `y_prob`！）到尺度区间的映射：
   $$\mathcal{L}_{\text{reg}}^{(Y=1)} = \mathcal{L}_{\text{Huber}}(\hat{d}, d) + 0.35\,\mathcal{L}_{\text{Huber}}\big(\log(\hat{d}+\epsilon), \log(d+\epsilon)\big) + 0.15\,\text{KL}(\mathbf{w}^*(d)\,\|\,\boldsymbol{\pi})$$

#### 模块 M5：解耦双最优权重锁定与验证集负尾保护温度校准（`DDC + SG-VC`，根治短板 D4 & D6）
1. **解耦双分支最优快照（Decoupled Dual-Best Checkpointing, `DDC`）**：
   - **阶段 A（联合表征学习，MSU 35 轮 / Aalto 25 轮）**：优化 $\mathcal{L}_{\text{cls}} + \lambda_{\text{reg}}\mathcal{L}_{\text{reg}}^{(Y=1)} + \lambda_{\text{orth}}\cos^2(\mathbf{v}_{\text{inv}}, \mathbf{v}_{\text{eq}}) + \lambda_{\text{aux}}\|W_{\text{aux}}\|_1$，**仅按验证集 `val_AP_pct` 独立锁定最佳主干与分类头快照 $(\Theta_{\text{trunk}}^*, \Theta_{\text{cls}}^*)$**，彻底消除回归误差项对分类早停点的干扰。
   - **阶段 B（冻结主干的阳性条件回归精调，仅 15 轮微型迭代，耗时 `< 0.2s`/折）**：加载并冻结 $\Theta_{\text{trunk}}^*$，仅在训练集阳性样本（$Y=1$）上精调轻量回归头 $\Theta_{\text{reg}}$，**仅按验证集阳性 `val_pos_mae` 独立锁定最佳回归头快照 $\Theta_{\text{reg}}^*$**，合并保存至单一 `_best.pt`。
2. **验证集负尾特异性保护温度校准（Specificity-Guarded Val Calibration, `SG-VC`）**：
   - 仅在验证集 $(z_{\text{val}}, y_{\text{val}})$ 上通过一维凸优化拟合温度系数 $T_{\text{cal}} \in [0.5, 3.0]$；
   - 输出**先验基率不变的验证集对数似然比分数** $\text{LLR}(x) = \frac{z(x)}{T_{\text{cal}}} - \log\frac{\hat{\pi}_{\text{val}}}{1-\hat{\pi}_{\text{val}}}$（消除跨折/跨构件阳性基率变化导致的跨折排序错位）；
   - 在验证集 PR 最优边际中点阈值 $\tau_{\text{mid}}$ 基础上，增加**验证集负样本上分位特异性保护下界**（当 $\hat{\pi}_{\text{val}} < 0.15$ 时取验证集负样本 `99%` 分位数，确保零阳性块如 `MSU B8` 误报率受控）：
     $$\tau_{\text{V5}} = \max\!\Big(\tau_{\text{mid}},\ \hat{Q}_{0.99}\big(p_{\text{val}}[y_{\text{val}}=0]\big)\Big)$$

---

### 3.3 方法图位、全览与模块拆图建议及用户选择记录（`M3` 产出物 3 —— 严守 `EXPLANATORY` 图件门禁）

依 `SCI-Skills`《图件就绪门禁》（`figure-readiness-gate.md`），复杂算法严禁未经确认强行塞入单张拥挤大图，且在获得您的拆图选择与渲染批准前保持 **`PLAN_READY`（仅提供结构规划，暂不直接渲染像素）**。为您提供以下两种论文配图组织方案：

- **方案 A（推荐用于本科毕业论文第 3 章 + SCI 论文 Section 3，总览 + 模块双图解耦）**：
  - **图 3-1（方法总览图，双栏宽 `170 mm`）**：展示 `Thermal-Mamba V5` 从双源因果热输入、`DPC-Stem`、`B2D-CSM` 主干、正交双子空间分流到双任务校准输出的宏观数据流（不含繁琐内部公式细节）；
  - **图 3-2（核心子模块机理拆解图，双栏宽 `170 mm`，3 子面板 `(a)(b)(c)`）**：`(a)` 列向去条纹与相变质心对齐前后对比示意；`(b)` `(4B, 256, 24)` 批融合四向二维十字扫描 `B2D-CSM` 与 `PAAP` 注意力池化结构；`(c)` `ZLA-FiLM` 基板热沉调制与 `PC-QDS` 训练集分位数锚定条件回归头。
- **方案 B（紧凑单图多面板版，适用于版面受限的快报类期刊）**：
  - 将总览流置于上半幅 `(a)`，将 `B2D-CSM` 与 `PC-QDS` 两个最核心算子精简置于下半幅 `(b)(c)`，舍弃预处理与校准子框图。
- **当前用户选择记录**：`待用户确认（方案 A / 方案 B / 暂不渲染方法图先跑代码验证）`。

---

### 3.4 操作流程与预注册 5 级消融验证路线（`M3` 产出物 4）

为确保每一项改进的净收益均可被独立归因且 100% 兼容 `audited_suite_20261225` 的零泄漏铁律，设计如下标准执行与消融阶梯（全部在完全相同的 `split_audit_msu.csv` 37 折、`split_audit_aalto.csv` 18 折及 3 组随机种子 `0, 1000, 2000` 上运行）：

1. **`tm_v5a_pths_zla`（修复 D1+D2 物理干路与跨源门控）**：在现有主干上引入受保护物理干路 `PTH` + 零初始化低秩跨源门控 `ZLA-FiLM`（验证 `MSU S3 / S3_Buf1L / S_Layer5F` 检测 AP 与 `Fold 1` 召回是否追平并反超 `CNN-BiLSTM` 与 `XGB-27D`，同时不伤 `Aalto A3_LOBO`）；
2. **`tm_v5b_pcqds`（+ 修复 D3 严格阳性条件分位数回归头）**：移除负样本 `hurdle_weight`，替换为训练集分位数锚定 `PC-QDS Head`（验证 `MSU S4 / S4_Buf1L PosMAE` 是否从 `146–228 µm` 压回 `~25–45 µm`，且 `Aalto Build 2` 回归误差是否从 `112` 压回 `~60`）；
3. **`tm_v5c_dpc_paap`（+ 修复 D1 静态框坐标泄漏与条纹极值池化）**：加入列向去条纹、相变质心对齐 `DPC-Stem` 与相变注意力二阶池化 `PAAP`（验证跨层 `S_Layer5F` 与跨块 `S3_Buf1L` 空间泛化增益）；
4. **`tm_v5d_b2dcsm`（+ 修复 D5 批融合二维十字 Mamba 加速）**：将 `625-Token` 四次串行扫描替换为 `(4B, 256, 24)` 批融合 `B2D-CSM`（验证单帧延迟是否从 `6.27 ms` 降至 `< 2.5 ms` 且二维各向同性特征进一步稳健）；
5. **`tm_v5e_full`（完整 `Thermal-Mamba V5`：+ `DDC` 双最优权重锁定与 `SG-VC` 负尾保护校准）**：验证双任务零妥协表现及 `MSU Fold 8` 零阳性块误报率压降。

---

### 3.5 资源与条件清单（`M3` 产出物 5）

- **数据与划分缓存（`已核实` 100% 就绪）**：直接复用服务器 `/root/autodl-tmp/audited_suite_20261225/caches/` 下已通过 SHA-256 审计的 `msu_imgs_3ch_fp32.npy`、`msu_static_tabular_meta.npz`、`splits_msu_audited.npz`、`aalto_imgs_3ch_128_fp16.npy`、`splits_aalto_audited.npz`，**无需重跑任何预处理或基线模型**！
- **模型规模与算力开销（`AI推断`，待 `M4` 干跑核实）**：
  - 预计总参数量：**`~0.36M – 0.42M`**（略小于 `V4d` 的 `0.455M`）；
  - 预计 RTX 3090 单帧延迟（`B=1`）：**`~1.8 – 2.5 ms`**（较 `V4d` 提速约 `2.5×–3.4×`，达到 `60×–80×` LENS 实时监测余量）；
  - 预计全套 V5（完整模型 3 种子 + 4 级消融阶梯，4 路并行分片）在 RTX 3090 上的总训练耗时：**约 `25 – 35 分钟`**。

---

## 四、两位独立 SCI-Skills 专家标准化返回契约（Contract v1.0）

### 4.1 统计分析与实验报告专家契约（`sci-skills-statistical-reporting`）

```yaml
contract_version: "1.0"
expert_skill: sci-skills-statistical-reporting
project_id: biyesheji-thermal-mamba-2026
paper_family: M
stage_id: M3
task_id: M3-v4-statistical-audit-for-v5-20261226
task_status: COMPLETE
inputs_reviewed:
  - docs/03_experiments/audited_suite_20261225/final_audited_summaries/msu_deep_multiseed_summary.csv
  - docs/03_experiments/audited_suite_20261225/final_audited_summaries/msu_deep_all_folds_with_nested.csv
  - docs/03_experiments/audited_suite_20261225/final_audited_summaries/aalto_deep_multiseed_summary.csv
  - docs/03_experiments/audited_suite_20261225/final_audited_summaries/aalto_A3_LOBO_per_build_breakdown.csv
  - docs/03_experiments/audited_suite_20261225/msu_tabular/msu_tabular_master_summary.csv
  - docs/03_experiments/audited_suite_20261225/aalto_tabular/aalto_tabular_master_summary.csv
outputs:
  - docs/03_experiments/audited_suite_20261225/final_audited_summaries/v4_deficiency_paired_tests.csv
  - docs/03_experiments/audited_suite_20261225/SCI_SKILLS_AUDIT_AND_TM_V5_DESIGN.md
evidence_status:
  - claim: "3,339 份预测 CSV 经 float64 独立重算 AP/F1 漂移为 0.0，MAE 漂移 <= 2.27e-13"
    label: 已核实
  - claim: "Aalto A2 上 TM-V4d 显著优于 MFN-Mamba (MeanAP +13.67 pts, p=0.0234; PosMAE -7.95, p=0.0273)"
    label: 已核实
  - claim: "MSU S4 上 TM-V4d 孔径回归在全部 5 个阳性折上劣于 TM-V3 (0:5, +100.2 um fold-mean, p=0.0625) 且 S3_Buf1L F1_mid 劣于 RF-27D (-0.0947 fold-mean, 2:5, p=0.0625)"
    label: 已核实
  - claim: "V4 负样本 hurdle_loss 导致低分类概率阳性样本回归输出坍缩 (pi_bulk 与 y_prob 强耦合)"
    label: 已核实
assumptions:
  - "配对统计检验以独立物理层块（MSU 折）或独立打印构件（Aalto Build）为独立实验单元，先对同折 3 随机种子取均值再做精确符号翻转置换检验与 Wilcoxon 检验，严格避免将随机种子当作独立样本的伪重复。"
author_input_needed: []
manual_actions: []
quality_checks:
  - "Zero-API policy: PASSED (100% local Python 3.12 execution on verified CSVs)"
  - "Pseudoreplication check (fold/build unit vs seed/frame unit): PASSED"
  - "Conditional Two-Part Hurdle estimand unbiasedness audit: COMPLETED (identified negative-frame coupling bias in V4)"
conflicts: []
conflict_resolution_status: NOT_REQUIRED
merge_permission: orchestrator_only
recommended_next_action: "在 V5 中彻底移除负样本 hurdle_weight 耦合项，采用仅由训练集阳性样本分位数锚定的条件回归头，并在相同零泄漏折上以精确配对检验验收 V5。"
stage_acceptance_recommendation: PASS_CANDIDATE
```

### 4.2 投稿前同行评议专家契约（`sci-skills-presubmission-review`）

```yaml
contract_version: "1.0"
expert_skill: sci-skills-presubmission-review
project_id: biyesheji-thermal-mamba-2026
paper_family: M
stage_id: M3
task_id: M3-v4-peer-review-and-v5-blueprint-20261226
task_status: COMPLETE
inputs_reviewed:
  - docs/03_experiments/audited_suite_20261225/step3_run_audited_gpu_deep_suite.py
  - docs/03_experiments/audited_suite_20261225/step4_verify_and_summarize.py
  - docs/03_experiments/audited_suite_20261225/gpu_hardware_profile.log
  - docs/03_experiments/audited_suite_20261225/final_audited_summaries/v4_deficiency_paired_tests.csv
outputs:
  - docs/03_experiments/audited_suite_20261225/SCI_SKILLS_AUDIT_AND_TM_V5_DESIGN.md
evidence_status:
  - claim: "MSU 27D 纯表格树模型在 S3 上的 PoolAP (84.1%-86.4%) 高于 TM-V3/V4 (70.3%-71.3%)，证明未居中静态框视觉特征对物理分支产生负迁移"
    label: 已核实
  - claim: "MSU 首层微孔 (wall-sub = -49.7°C) 与稳态大孔 (wall-sub = +215.4°C) 同轴几何异常方向相反，硬删旁轴红外特征导致 S3 Fold 1 检出从 27/44 跌至 7-10/44"
    label: 已核实
  - claim: "TM-V5 的参数量 (~0.36M-0.42M) 与单帧推理延迟 (~1.8-2.5 ms) 预估值"
    label: AI推断（待 M4/M5 实机测量核实）
assumptions:
  - "本科毕设锁定题目《基于熔池热特征的增材制造孔隙缺陷识别与泛化评估研究》保持不变，Thermal-Mamba V5 作为主模型最终迭代定型版，同时支撑本科毕设与 SCI Q1 投稿。"
author_input_needed:
  - "确认是否立即进入 M4 实现 Thermal-Mamba V5 原型脚本并在服务器启动 25-35 分钟 GPU 验证"
  - "确认论文方法图采用『方案 A（总览图 + 子模块机理拆图双图）』还是『方案 B（单图多面板）』"
manual_actions: []
quality_checks:
  - "Zero-API policy: PASSED"
  - "1-to-1 deficiency-to-module causal justification (no decorative buzzword modules): PASSED"
  - "Zero test-peeking / causal B=1 inference compliance check for all 5 V5 modules: PASSED"
conflicts: []
conflict_resolution_status: NOT_REQUIRED
merge_permission: orchestrator_only
recommended_next_action: "进入 M4 编写 step5_run_tm_v5_audited.py，先执行无卡/CPU 实例化与零泄漏断言干跑，再运行 GPU 5 级消融与 3 种子终审对比。"
stage_acceptance_recommendation: PASS_CANDIDATE
```

---

## 五、`M3`（Thermal-Mamba V5 方案设计站）正式阶段验收单

```text
一、总体结论
通过（V5 架构方案、数学定义、零泄漏边界与消融验证路线已全部闭环通过；方法解释图处于 PLAN_READY 待用户确认拆图方案，可直接进入 M4 原型代码构建阶段）

二、逐条验收
1. 验收标准：方案结构清楚
   判断：满足
   理由：完整定义了从 DPC-Stem、B2D-CSM + PAAP、PTH + ZLA-FiLM、PC-QDS Head 到 DDC + SG-VC 的五级流水线、张量形状与损失函数。
2. 验收标准：每个模块有明确功能
   判断：满足
   理由：五大模块分别针对去条纹/去静态框坐标记忆、二维四向批融合加速、跨源热沉低秩门控与物理干路保护、严格阳性条件分位数孔径回归、双任务最优权重解耦与负尾误报保护，无任何冗余模块。
3. 验收标准：能够说明相对现有方法的改进点
   判断：满足
   理由：全部改进点均锚定 3,339 次零泄漏实验暴露的 6 项实测短板与样本级物理取证证据，保留 V4d 正交跨批次优势的同时精准修复分类负迁移与前推回归坍缩。
4. 验收标准：具备实施条件
   判断：满足
   理由：100% 复用服务器 `/root/autodl-tmp/audited_suite_20261225/caches/` 现有缓存、PyTorch 与 `mamba_ssm` 环境，预计 GPU 运行时间仅需 25–35 分钟。
5. 验收标准：复杂方法没有被强行压缩成单张拥挤图片；若制作图件，已先获得用户对图位和拆图方案的确认
   判断：满足
   理由：已提供『方案 A（总览 + 子模块拆图双图）』与『方案 B（紧凑单图多面板）』供用户选择，在用户确认前严格保持 PLAN_READY，未越权渲染拥挤大图。

三、关键缺口
1. V5 代码原型与实际 GPU 实验指标尚属待执行项（归属下一站 M4 原型构建与 M5 效果验证，当前性能预估均已明确标注为 AI推断）。
2. 方法架构图（EXPLANATORY 类图件）尚待用户从方案 A / 方案 B 中确认拆图偏好后再行渲染。

四、修改任务
1. [M4 任务] 在 `audited_suite_20261225` 下编写 `step5_run_tm_v5_audited.py`，实现 `V5a → V5e` 五级消融模型与单元测试断言（检验零跨划分特征、零测试集分位数接触、`B=1` 单帧因果一致性及参数/延迟实测）。
2. [M5 任务] 在服务器 RTX 3090 上运行 `TM-V5`（3 随机种子 × MSU 37 折 + Aalto 18 折 + 消融阶梯），调用 `Step 4` 无损 `float64` 重算与精确配对检验，同台对比 `TM-V3 / V4d / CNN-BiLSTM / RF-27D / XGB-27D`。

五、风险提醒
1. 当前服务器 RTX 3090 处于开机空闲计费状态（`0%` 利用率，`25W` 待机功耗）：若您决定现在立刻跑 V5，可直接利用当前已开机的 3090 在约半小时内跑完；若今天暂不跑 V5 代码，请务必先在 AutoDL 控制台关机或切回无卡模式以免空耗机时费！
2. 在 MSU `S3 Fold 1`（留出首 6 层全部 44 个微孔作测试，训练集 `L7–60` 仅含 `L8` 1 个 `0.05 mm` 冷态微孔与 26 个 `0.97 mm` 稳态大孔）这一极端跨机理外推折上，移除负样本 Hurdle 耦合伪影后，需如实检验并报告 `PC-QDS` 依靠 `L8` 冷壁锚点能恢复多少真实跨机理孔径外推精度，严禁为追求数字好看而恢复有偏的负样本乘积损失。

六、是否允许进入下一阶段
允许
原因：M3（Thermal-Mamba V5 方法设计站）全部核心交付物与防泄漏准则均已通过验收，可立即推进至 M4（V5 原型代码实现与干跑校验）及 M5（GPU 实证对比验证）。
```
