# 服务器内容全量整理（锁定主模型：Thermal-Mamba）与开题答辩衔接指南

> 更新时间：2026-12-21 17:35  
> 服务器：`autodl-container-3cb54a9d57-09a0dfc8`（RTX 3090，`/root/autodl-tmp`）  
> **教务系统锁定题目**：**《基于熔池热特征的增材制造孔隙缺陷识别与泛化评估研究》**（指导老师：马梦楠｜应用研究型｜非立项｜关键词：熔池热特征；缺陷识别；泛化评估）  
> **最新服务器运行状态**：
> - ✅ `thermal_mamba_clean_20261220`（168/168 已完成）
> - ✅ `baselines_clean_20261220`（**1752/1752 已于 12-21 00:13 全部完成**，汇总见 `summary/BASELINE_SUMMARY.md`）
> - 🔄 `tm_v4_sci_20261221`（`run_tm_v4_sci_suite.py` 正在运行多随机种子阶段 `153/280`；第一阶段 4 步消融 `v4a→v4d` 148 组已于 17:23 完成，S3 全帧 PosMAE 进一步从 `448 μm` 降至 **`163.9 μm`**，稳态区 `Bulk13` 达 **AP 97.3% / F1 0.862 / MAE 28.2 μm**）

---

## 一、服务器目录分级清单（围绕 Thermal-Mamba 收口）

服务器 `/root/autodl-tmp` 下共 13 个目录及若干单文件脚本，按在最终毕设中的角色分为四类：

### A 类：毕设最终核心资产（直接支撑正文核心章节）
1. **`Ti6Al4V_LENS_datasets/`（1.7 GB）—— 原始权威数据底座**
   - Harvard Dataverse 2016 原生双波长高温计（752×480）+ 红外（320×240）与 2023 裁剪熔池（200×201，1564 帧，60 层）+ XCT 孔隙配准表（71 阳性帧，54/55 个唯一孔径值），MD5 100% 校验通过。
2. **`audit_reports_20261220/AUDIT_REPORT.md`（24 KB）—— 方法学与数据泄漏审查报告**
   - 量化证明随机帧划分（S1/S2）存在 **88.1%–90.2%** 同层相邻帧近重复泄漏、跨折同孔径重复（15/71）、Frame 44 负样本尺寸异常、零阳性验证折回退等问题，直接构成论文**“评估协议与数据审计”**章节的核心论据。
3. **`thermal_mamba_clean_20261220/`（3.0 MB）—— ✅ 最终锁定的主模型清洁消融实验（168/168 已完成）**
   - 锁定主模型 `ThermalMambaClean`（即 **Thermal-Mamba V3 Bounded**），包含完整源码 `run_thermal_mamba_clean.py`、`manifest_tm_clean.json`、`split_audit_tm_clean.csv` 以及 168 组逐帧预测 CSV 与指标 JSON。
4. **`baselines_clean_20261220/`（✅ 1752/1752 已全部完成）—— 终版公平对齐基线套件**
   - 汇总文件：`summary/BASELINE_SUMMARY.md` 与 `summary/master_summary.csv`。
   - 核心亮点：
     - **仅用 3D 基础统计特征时**，所有表格模型在 S3 上的 PoolAP 崩溃至 `17.9%–33.7%`，证明丰富的热场特征表达必不可少；
     - **在最严苛的 S4b（前向跨层外推 + 去尺寸重叠）全部深度模型中**，`Thermal-Mamba V3 Bounded` 取得 **PoolAP 第一（84.7% / 84.5%）且 PosMAE 最低（67.5 μm，仅为 CNN-BiLSTM 143.6 μm 的一半、PyroNet-2D 188.6 μm 的约 1/3）**；
     - **在 S3 稳态区 `Bulk13`**，`dl_tm_v3_bounded_3ch_27d` 取得 **AP 95.0% / F1 0.851（深度第一）/ MAE 20.9 μm（深度第一）**，在 S3b `Bulk13` 取得 **AP 97.9%（全表 45 个模型第一）**；
     - 同时，基于 19D/27D 精细热特征的树模型（RF/XGBoost/CatBoost）也是强有力竞争基线，正好支撑任务书中“比较不同特征表达与模型结构的识别效果、评价泛化能力与适用边界”。
5. **`tm_v4_sci_20261221/`（🔄 运行中 `153/280`，阶段一消融已完成）—— Thermal-Mamba V4 阈值校准与非对称双峰增强套件**
   - 引入验证集 Margin-Midpoint 阈值校准与双池化校准（`v4a`）+ 非对称路由（`v4b`）+ 双峰有界头（`v4c`）+ 正交解耦（`v4d`），将 S3 全帧 PosMAE 压至 `163.9 μm`，并正在补跑多随机种子与硬件延迟/FPS 评测。
6. **`hurdle_revision2_20261220/pilot_multimodal_cache_v2_causal.pt`（1.3 GB）—— 严格因果预处理缓存**
   - 由 `build_causal_cache.py` 生成：修复了 Frame 44 标签冲突，且所有红外帧严格满足 `IR time <= pyro time`（`future_count = 0`），是 `thermal_mamba_clean` 与 `baselines_clean` 共享的清洁数据源。

### B 类：支线扩展与前序探索（可作讨论节/附录/文献复现支撑）
6. **`fresh_reproduction_20261128/`（2.8 MB）**
   - 提供 `jim_extracted_features_21d.csv`、`balaraman_features_16d.csv` 与 `fixed_5seed_partitions.npz`（被主实验引用，**不可删除**）；另有对 JIM / Balaraman 等文献的复现表及 Thermal-Mamba V1→V3 的早期迭代记录。
7. **`hurdle_revision2_20261220/` 其余模型结果 & `hurdle_revision_20261216/`（3.7 MB）**
   - 多模态双峰 Hurdle / 非对称路由的探索性消融。既然最终主模型锁定为 **Thermal-Mamba**，这部分退居为“多模态路由扩展探索”或留作后续小论文素材，无需放进本科毕设主线以免喧宾夺主。
8. **`Interlayer_Thermal_Memory/`（4.0 GB）**
   - 其 `03_preprocessed_data/`（`Pyro.npy`, `IR.npy`, `pyro.csv`, `ir.csv`）是生成因果缓存的上游源文件（**不可删除**）；其“层间冷却热历史 NO-GO”结论可在绪论或讨论中用一段话说明为何聚焦熔池空间-序列特征而非层间单点冷却曲线。

### C 类：早期出图代码参考（仅复用绘图脚本，不用旧数值）
9. **`Ti6Al4V_LENS_project/`（114 MB）**
   - 早期随机划分下的实验数值因未做因果协议修正**不再引用**，但其中的绘图与可解释性脚本（如 `fig1_physical_distributions.png`、`fig2_spatiotemporal_porosity_map.png`、`generate_authentic_interpretability_figures.py`、`hardware_efficiency_profiling.csv`）非常适合改用 `thermal_mamba_clean` 的新结果重新出图！

### D 类：冻结历史包与无关项目（毕设不引用）
10. **`paperspine_pilot_20261215/`（1.3 GB）**：已审计冻结的旧版 pilot（存在 TTA 不对称与 S4 回归爆炸），仅作内部对照。
11. **`cirp2020_results/`（2.9 GB）+ `cirp2020_preprocessed_cache.pt`（895 MB）+ 根目录散落调试脚本（`tune_reg.py`、`scan_bads.py` 等）**：早期 CIRP2020 PyroNet 独立复现与调试草稿（已被 `baselines_clean_20261220` 替代）。
12. **`polyp_mamba_project/`（1.7 GB）**：医学息肉分割项目，与本毕设无关。

---

## 二、最终主模型 `Thermal-Mamba` 规范定义（可直接写入开题报告与论文方法章）

对应源码：`/root/autodl-tmp/thermal_mamba_clean_20261220/run_thermal_mamba_clean.py`（及 `build_causal_cache.py`）。

### 1. 物理相位感知多通道输入构造（Phase-Aware Thermal Input）
对 `200×201` 熔池高温计温度矩阵 $T(x,y)$（双线性插值至 `200×200`）构造物理意义明确的通道表示：
- **Channel 0（归一化高温场）**：$\text{clip}((T - 1000)/900,\ 0,\ 1)$，刻画 $>1000\ ^\circ\text{C}$ 活性熔池与热影响区能量分布；
- **Channel 1（固液相变线高斯响应场）**：$\exp(-((T - 1630)/60)^2)$，锚定 Ti-6Al-4V 固液相变温度（约 $1630\ ^\circ\text{C}$）提取熔池凝固边界形态；
- *(注：在 3 通道对齐基线版中额外包含 **Channel 2 温度梯度幅值场** $\text{clip}(\|\nabla \max(T,1000)\|/250,\ 0,\ 1.5)$)*；
- **无坐标泄漏物理描述符（Coordinate-Free Physical Vector）**：剔除会导致空间位置记忆的 `Layer / Time / Y / Z`，仅保留熔池面积 `MP Area`、偏心率 `MP Eccentricity`、峰值温度 `Tmax`（3D），或在扩展对齐实验中使用同轴热场描述符（19D）/ 严格因果红外融合描述符（27D）。

### 2. Thermal-Mamba 网络骨干（参数量仅 `0.429M`）
1. **双分支多尺度卷积 Stem + SE 通道注意力**：
   - 并行局部卷积（`4×4, stride=4`）与空洞/邻域卷积（`3×3, stride=4, padding=1`）拼接为 `embed_dim=96`，经 BatchNorm + `SqueezeExcitation(reduction=8)` 及二级卷积下采样（`stride=2` + SE），得到 $25 \times 25 = 625$ 个空间热场 Token。
2. **双层双向状态空间序列建模（2 × BiMambaBlock）**：
   - 将二维熔池空间展开为长度 625 的序列，堆叠两层双向 Mamba（`d_model=96, d_state=16, d_conv=4, expand=2`），正向与反向扫描拼接线性投影并带残差连接，以线性复杂度捕获熔池跨区域热梯度与非对称拖尾长程依赖。
3. **双通路物理引导特征融合（Dual-Pathway Physical Fusion）**：
   - **乘法门控通路（Physical Gating）**：由物理描述符经两层 MLP + Sigmoid 生成通道门控权重调制视觉特征；
   - **加法残差投影（Physical Projection）**：物理描述符经 MLP + GELU 映射至同一隐空间相加，再与原始视觉特征残差连接后通过 `LayerNorm`。
4. **分类头 + 物理有界尺寸回归头（Bounded Sizing Head）**：
   - 缺陷检测头输出孔隙概率；
   - 孔径回归头采用物理有界 Sigmoid 映射 $\hat{d} = 0.02 + 1.18\,\sigma(z) \in [0.02, 1.20]\ \text{mm}$，从结构上根除跨层外推时的无界回归爆炸。
5. **尺度自适应多任务损失（ScaleAdaptiveMultiTaskLoss）**：
   - 分类采用类别重加权 Focal Loss（$\alpha=0.85, \gamma=1.75$）应对 `4.54%` 极端正例稀疏；
   - 阳性样本尺寸回归采用 `Log-Cosh + 0.4 × Relative-L1` 组合损失（权重 `2.5`），兼顾小孔相对误差与大孔鲁棒性。

---

## 三、关键实验新发现：拆分 Block 1 vs Bulk 后的清洁消融结论

此前全帧合并（ALL）时 S3 的 PosMAE 看似高达 `~448 μm`；**将首层基板过渡区 `Block 1 (Layers 1–6, 44 阳性)` 与稳态体材料区 `Bulk (Layers 7–60, 27 阳性)` 拆分后，真相完全清晰**：

| 协议 | 评估区域 | 样本 / 阳性 | `tm_v3_bounded` (完整模型) | `tm_v3_nogate` (无物理门控) | `tm_v3_nobiscan` (单向扫描) | `tm_v3_relu` (无界 ReLU 头) | 核心结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **S3** | **Bulk (L7–60)** | 1405 / 27 | AP **81.70%** / F1 **0.742** / MAE **99.6 μm** | AP 82.30% / F1 0.741 / MAE 100.8 μm | AP 81.04% / F1 0.625 / MAE 100.2 μm | AP 72.15% / F1 0.667 / MAE 322.1 μm | **稳态区 MAE 降至 99.6 μm**（比 ReLU 降低 69%），F1 显著高于单向扫描 |
| **S3b** *(去同尺寸重叠)* | **Bulk (L7–60)** | 1405 / 27 | **AP 85.10% / F1 0.767 / MAE 110.6 μm** | AP 80.17% / F1 0.731 / MAE 104.5 μm | AP 81.06% / F1 0.737 / MAE 100.4 μm | AP 64.27% / F1 0.585 / MAE 474.5 μm | **最严格跨层去重叠协议下，完整模型 AP 与 F1 全面夺冠** |
| **S3b** *(去同尺寸重叠)* | **Block 1 (L1–6)** | 159 / 44 | **AP 85.44%** / FAR **0.87%** | AP 84.76% / FAR 2.61% (误报高3倍) | AP 76.75% / FAR 0.87% | AP 75.48% / FAR 0.87% | 物理门控显著压低基板过渡区误报率，双向扫描提升 +8.7% AP |
| **S4** *(按层前推外推)* | **Bulk (L25–60)** | 927 / 17 | AP 65.29% / F1 0.600 / **MAE 36.7 μm** | AP 68.20% / F1 0.600 / MAE 27.9 μm | AP 67.88% / F1 0.621 / MAE 34.4 μm | AP 69.66% / F1 0.621 / **MAE 398.1 μm** | **有界头将前推尺寸误差从 398 μm 压至 36.7 μm（降低 90.8%）** |

> **为什么 ALL 合并时 S3 PosMAE 会到 448 μm？**  
> 因为 Fold 1 留出 Block 1（首 6 层基板散热剧烈区的细小孔隙）作测试时，训练集只包含第 7–60 层稳态区的大尺寸未熔合孔隙（约 0.96 mm），任何模型都无法凭空外推未见过的首层物理机制——这恰恰是一个极佳的**物理机制发现（首层基板过渡态 vs 稳态沉积区的分布偏移）**！

---

## 四、对接新疆大学开题答辩（紧迫节点与材料规划）

### 1. 学校硬性时间节点（摘自 `附件8`）
- **2026年12月31日前（仅剩 11 天）**：学院组织完成 **开题答辩**
- **2027年1月4日前**：学生在教务系统上传完 **开题报告**（对应 `附件5`）
- **2027年1月11日前**：指导教师完成开题报告审核
- **2027年3月22日–3月26日**：中期检查
- **2027年4月23日–4月30日**：答辩前查重；**5月7日–5月16日**：毕业答辩

### 2. 导师提醒：先核对教务系统《任务书》题目！
你在 12 月 3 日–4 日已签收教务系统任务书。开题报告（`附件5`）和开题答辩 PPT 的**题目必须与教务系统任务书完全一致**。
- 如果任务书题目仍是《评估协议对热特征描述符有效性的影响——激光工程净成形孔隙预测》（或相近表述），**完全不需要慌**：把“数据泄漏审计与因果评估协议（S1→S4b）”作为研究前提与第一部分，把 **Thermal-Mamba 相位感知状态空间模型** 作为核心建模方案，逻辑天衣无缝（且 `附件8` 允许在答辩后 6 月 1 日前按专家意见微调终稿题目）。
- 如果任务书题目已经包含 `Thermal-Mamba` 或深度学习孔隙预测，则直接以 `Thermal-Mamba` 统领全文。

### 3. 开题报告（`附件5`）五部分内容落地方案
1. **一、选题依据及意义**：LENS 增材制造 Ti-6Al-4V 内部未熔合孔隙危害 → 原位热像监测需求 → 指出当前文献普遍采用随机帧划分（高达 88%–90% 相邻帧泄漏）导致虚高至 98%+、跨层外推失效且尺寸回归易发散的痛点。
2. **二、研究目标与主要任务**：
   - 任务 1：多源热监测数据清洗、时空因果对齐与无泄漏评估协议（S1–S4b）构建；
   - 任务 2：提出轻量级相位感知 **Thermal-Mamba** 多任务网络（固液相变线通道构造 + BiMamba 空间长程建模 + 双通路物理门控 + 有界尺寸回归头）；
   - 任务 3：与树模型强基线（CatBoost/XGBoost）及经典深度网络（PyroNet-2D/ResNet/CNN-BiLSTM）开展同协议公平对比、消融实验与物理可解释性分析（区分首层过渡区与稳态体材料区）。
3. **三、研究方法和手段**：公开基准数据集（MSU/ASU Harvard Dataverse，XCT 金标准配准）+ 泄漏审计与分组/前向链交叉验证 + PyTorch & Mamba 状态空间建模 + 消融与故障归因可视化。
4. **四、主要参考文献**：Marshall et al. (2016) / Zamiela et al. (2023) 数据集源文献 + Tian et al. (PyroNet, CIRP 2020) + Guo et al. (2020) + Ayyıldızı / Ozdek / Gawade (2025 随机划分代表作) + Gu & Dao (Mamba, 2023) / VMamba。
5. **五、工作进度安排**：
   - 2026.11 – 2026.12：文献调研、数据审计、评估协议构建与 Thermal-Mamba 原型验证、完成开题答辩；
   - 2027.01 – 2027.02：完成全量公平基线对比（`baselines_clean`）、消融实验与超参数稳健性分析；
   - 2027.03：完成热场注意力/物理归因可解释性图表绘制，参加中期检查（3.22–3.26）；
   - 2027.04：撰写并统稿毕业论文正文，完成答辩前查重（4.23–4.30）；
   - 2027.05：制作毕业答辩 PPT，参加正式答辩（5.7–5.16）并修订终稿。
