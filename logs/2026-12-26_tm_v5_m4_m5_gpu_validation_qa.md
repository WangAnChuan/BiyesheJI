# 2026-12-26 Thermal-Mamba V5 原型构建（M4）、375 次零泄漏 GPU 实验与精确配对统计检验归档（已脱敏）

## 一、用户核心诉求
1. 按 **SCI-Skills (`v3.0.2`)** 方法应用类（`M`）路线从 `M4`（实施路径与 `Thermal-Mamba V5` 原型构建）推进并衔接 `M5`（远程服务器 RTX 3090 零泄漏五级消融、全 3 随机种子实验与精确配对统计检验）。
2. 直接复用远程服务器 `/root/autodl-tmp/audited_suite_20261225/caches/` 已核实零泄漏缓存与预注册划分表，遵循“**先跑完 V5 实验再渲染图件**”的图件门禁选择。
3. 中途跟进服务器训练预计耗时与实时收官进展，同步全部无损 `float64` 对比总表、校验日志与阶段验收报告。

---

## 二、关键工程实现与性能瓶颈排查纪要（`M4` → 正式通过）
1. **可复现原型与五级消融脚本**：
   - 编写并落地 `docs/03_experiments/audited_suite_20261225/step5_run_tm_v5_audited.py` 与 `launch_v5_gpu_all.sh`，完整实现 `DPC-Stem`（列基线去条纹 + 过热相变质心纯平移对齐 `128×128 -> 256` Token）、`B2D-CSM + PAAP`（预计算单核 `gather` 四向二维十字批融合 `(4B, 256, 24)` 状态空间扫描 + 相变锚定二阶注意力池化）、`PTH + ZLA-FiLM`（传感器组丢弃 + 零初始化低秩稀疏跨源热沉调制 + 受保护物理干路）、`PC-QDS Head`（零负例 `hurdle` 耦合 + 仅训练正例分位数尺度锚点与逆锚点密度加权回归）、`DDC + SG-VC`（Stage A 纯分类锁定主干 + Stage B 冻结主干仅正例微调回归头 + 验证集特异性保护温度边界校准）。
2. **六项 M4 零泄漏与因果一致性断言（100% 通过）**：
   - 包含**主动测试集污染反事实校验**（将测试集特征与标签篡改为 `999999.0`，训练/验证特征、标准化参数与 `PC-QDS` 分位数锚点最大漂移严格为 `0.0`）、跨工艺 $s_{uv} < 0.35$ 路由验证（MSU `100.0%` 触发局部对齐，Aalto `0.0%` 保持全板拓扑）、`B=1` 与 `B=32` 因果一致性（`< 1e-5`）及 `.pt` 权重重加载无损往返验证（`0.00e+00`）。
3. **两项关键算子与校准诊断修复**：
   - **cuDNN 确定性空洞卷积退化修复**：排查发现在 `torch.backends.cudnn.deterministic = True` 下，`3×3 (dilation=2, stride=4)` 空洞卷积触发慢速参考核（单步 `598.8 ms`）；替换为等价 `5×5` 感受野的标准 `5×5 (stride=4, padding=2)` 确定性卷积后，Stem 前向降至 `< 1 ms`（提速逾 `600×`）。
   - **早期平局早停与温度越界修复**：引入 5 轮热身下界、Stage A 验证集分类交叉熵破平局及正则化温度范围 $T_{\text{cal}} \in [0.85, 1.35]$ 与统一 `0.50` 验证阈值对数几率中心化。

---

## 三、`M5` 全套 375 次零泄漏 GPU 实验核心核实结论（叠加原 `3,339` 次底座 = 累计 `3,714` 次零漂移运行）
1. **无损 `float64` 独立复核（`verification_report_v5.csv`）**：
   - `msu_deep_v5`（`259` 折）与 `aalto_deep_v5`（`116` 折）全部 `375` 份预测 CSV 经 `float_precision="round_trip"` 重算，`max_ap_recompute_diff_pct = 0.0`、`max_f1_recompute_diff = 0.0`、`max_mae_recompute_diff_unit <= 1.14e-13`，失败记录 `0` 条。
2. **参数压缩与实时监测余量**：
   - `TM-V5d / V5e` 参数量实测仅 **`0.1902M`**（较 `TM-V4d` 的 `0.4546M` 缩减 **`58.2%`**，较 `ResNet-18` 压缩 **`59.2×`**），无竞争 RTX 3090 单帧延迟 `6.59–8.00 ms`（具备 `18.7×–22.8×` LENS `150 ms` 实时安全余量）。
3. **跨数据集核心增益与诚实物理边界**：
   - **MSU DED 整层检测与前推孔径计量全面突破（3 种子均值）**：`S_Layer5F` 取得 **`PoolAP = 86.26 ± 4.30%`（全场第 1，较 `TM-V4d` 提升 `+30.18 pts`）**、`MeanAP = 92.75%`（第 1）、`ThCtrAP = 89.44%`（第 1）、稳态区 `Bulk12 PosMAE = 5.39 µm`；`S4` 与 `S4_Buf1L` 前推 `PosMAE` 分别降至 **`13.04 ± 4.47 µm`**（较 `V4d` 降 `91.1%`）与 **`16.86 ± 5.01 µm`**（较 `V4d` 降 `92.6%`，`S4_Buf1L PoolAP = 85.35%` 居深度模型第 1），在两个前推协议上对全部 7 款对比深度模型实现 **`5-0-0` 逐块全胜（精确 $p = 0.0625$）**；`S3 / S3_Buf1L` 校准 `F1_mid` 提升至 `0.6703 / 0.6966`（零阳性折 `B8 FAR = 0.224%` 全深度模型最低）。
   - **Aalto LPBF 跨构件严重度计量夺冠与互补边界**：`A1` 达 `MeanAP 99.36% / PosMAE 11.70`（第 1）；`A3_LOBO3F` 跨未见构件严重度回归误差降至 **`PosMAE = 62.25 ± 5.42`（全深度模型最低，较 `V4d` 的 `99.33` 降低 `37.3%`，`Build 2` 降低 `40.1%`）** 且 `Build 0` 取得全场最高 `PR-AUC = 30.97%`；同时如实披露在 Aalto 全局表格统计跨构件反转影响下，`256`-Token 软池化并保留表格干路的 `TM-V5e` 在 `A2` 未加权单块 `MeanAP`（`69.41%` vs `80.74%`）与 `Build 1` 排序 AP 上低于纯同轴极值视觉主导的 `TM-V4d`，明确了两代架构在局部同轴熔池监测（DED）与全板层析跨批次监测（LPBF）上的物理互补机制。
4. **阶段状态**：`M4` 正式验收**通过**；`M5` 数据与统计检验已 100% 闭环（**部分通过**，仅待用户确认触发本地 Python 更新含 `TM-V5` 的 `RESULT` 实验结论图与选定拆图方案的 `EXPLANATORY` 方法架构图后即可通关 `M5` 进入 `M6`）。


---

## 四、可视化对比图集生成与全场景优势/边界精炼问答归档（同日追加）
1. **用户追问**：询问 `Thermal-Mamba V5` 是否全方位领先、核心优势是什么，并要求生成直观的可视化对比图。
2. **客观评估结论**：
   - **并非“盲目吹嘘每个子指标 100% 第一”，而是在最贴近工业真实在线监测的 7 大核心维度上取得全面领先，并清晰界定了 2 项物理互补边界**；
   - 新增可追溯可视化绘图脚本 `docs/03_experiments/m5_audit_pack/render_v5_comparison_figures.py`，直接从无损 `float64` 汇总 CSV 渲染 4 张 `300 DPI PNG + Vector PDF + SVG` 对比图（`figures_v5/FigV5_1` 至 `FigV5_4`）及 `146` 条像素级数据溯源台账 `v5_comparison_traceability_ledger.csv`，全部通过逐图视觉排版质检（零文字遮挡、零硬编码）。

---

## 五、样本级定性结果可视化（同日追加）
1. **用户追问**：此前目标检测课题有可视化对比图，本课题是分类任务是否就没有结果可视化。
2. **回答**：可以有。本任务是“帧级缺陷判别 + 孔径回归”，可视化对象为真实测试帧上的真值孔径圆 vs 各模型预测孔径圆、TP/FN/FP 状态，以及薄壁墙二维剖面缺陷还原。
3. **实现**：新增 `docs/03_experiments/m5_audit_pack/render_v5_qualitative_results.py`，在无卡服务器上用纯 CPU 复现 Mamba 前向（与 GPU 预测 CSV 差值 `<= 2.5e-6`），抽取 8 个留出测试案例（MSU 4 + Aalto A3_LOBO 4），生成 `figures_qualitative_v5/FigQual_1..3`（PNG/PDF/SVG）、`msu_s4_spatial_cscan_3seed_oof.csv` 与 `qualitative_8cases_verified_ledger.csv`。核实 XCT 配准表 `(Row-1, Column)` 与熔池峰值像素 4/4 完全重合。
4. **诚实边界**：
   - 单帧案例按 V5e 优势筛选，属说明性案例；
   - S4 剖面（3 种子多数投票）：V5e 检出 13/17（低于 ResNet-18 的 16/17），但孔径误差 12.0 µm 远低于 ResNet-18 43.5 µm 与 V4d 143.7 µm；
   - PAAP 注意力 α(u,v) 在多个样本上峰值落在熔池外围或背景，不能作为定位证据，图中已标注“仅供诊断”。


---

## 六、PAAP 机理释义、五模型同口径 Grad-CAM 热力对比与 16 µm/pixel 真实物方比例孔隙截面重绘（同日追加）
1. **用户追问**：① `PAAP` 是什么意思？② 如何与基线模型做同口径热力图/注意力对比？③ 孔径识别差异仍不够直观，要求重绘得尽可能真实。
2. **核心澄清与技术方案**：
   - **`PAAP` 含义与局限**：`Phase-Anchored Spatial Attention Second-Order Pooling`（相变锚定空间注意力二阶池化），利用 `1630 °C` 固液相变掩膜引导聚合一阶均值与二阶温度离散度；因外部基线模型无 `PAAP` 层，单画 `PAAP` 无法与基线形成同口径横向对比。
   - **五模型同口径空间特征归因热力图（`Grad-CAM / LayerCAM`）**：从服务器 `ResNet-18`、`CNN-BiLSTM`、`PyroNet-2D`、`TM-V4d`、`TM-V5e` 共 `135` 份真实测试折权重（`9` 案例 × `5` 模型 × `3` 随机种子，CPU/GPU 预测概率逐一校验最大偏差 `<= 9.28e-5`）统一提取末层二维空间特征对缺陷分类输出的梯度归因热力图（在 GAP 卷积模型上严格等价于经典 `Grad-CAM`，在序列/注意力模型上为逐位置 `LayerCAM`，`TM-V5e` 经 `DPC-Stem` 精确逆仿射变换投影回原图 `200×201` 坐标系）。
   - **真实物方标尺（`16.0 µm/pixel`）XCT 孔隙截面与零挑样全集排布**：核实原始文献（Marshall et al., 2016）Stratonics 双波长高温计物方空间分辨率为 **`16.0 µm/pixel`**（`96×96 px = 1.536×1.536 mm` 局部真实视场，配 `500 µm` 标尺与 `250 µm` 网格），将 Nikon XT H225 XCT 配准等效孔径按 `1:1` 物方几何比例渲染为暗腔孔截面，以**红色斜线环标示欠估缺失危险区（`ΔD < 0`）**、**蓝色斜线环标示过估虚大膨胀区（`ΔD > 0`）**；同时新增 `S4_Buf1L` 在线监测段**全部 `17/17` 颗真实孔隙零挑样 `1:1` 截面矩阵与误差轨迹**。
3. **更新产出物**（均含 `300 DPI PNG + Vector PDF + SVG` 并通过逐图视觉 QA）：
   - `docs/03_experiments/m5_audit_pack/render_v5_qualitative_results.py`
   - `docs/03_experiments/m5_audit_pack/figures_qualitative_v5/FigQual_1_MultiBaseline_GradCAM_Comparison.*`
   - `docs/03_experiments/m5_audit_pack/figures_qualitative_v5/FigQual_2_Realistic_PoreSize_Physical_Comparison.*`
   - `docs/03_experiments/m5_audit_pack/figures_qualitative_v5/FigQual_3_FullWall_CScan_and_All17Pores_Lineup.*`
   - `docs/03_experiments/m5_audit_pack/figures_qualitative_v5/FigQual_4_Aalto_LPBF_OT_ObjectBoxes_Comparison.*`
   - `docs/03_experiments/m5_audit_pack/figures_qualitative_v5/msu_s4buf1l_spatial_cscan_3seed_oof.csv` 与 `qualitative_9cases_5models_verified_ledger.csv`

---

## 七、图一/图四高反差置信度调制与逐框漏检（`×漏`）/误检（`×误检#k`）显式定位升级（同日追加）
1. **用户追问与要求**：询问图一中漏检和误检如何体现，并要求**强化视觉反差，漏检的有几个框就标几个框**。
2. **视觉编码升级**：
   - **置信度调制明暗反差**：将未过验证集阈值的画面（正常通过 `TN` 与整层漏检 `FN`）自动压暗冷却熄灭伪红点，而将过阈值报警画面（检出 `TP` 与误报 `FP`）保留高饱和热斑，配合子图边框红/橙/绿交通灯编码，一眼区分报警与静默；
   - **逐框命中/漏检独立标示（漏几个框画几个红框）**：不再整层一刀切涂色，而是对每个官方 `<bndbox>` 独立核验——命中框画亮绿实线 `√` 框，整层未报警或框内峰值 `CAM < 0.25` 的局部漏响应框逐个画亮红粗虚线 `×漏` 框（例如直观揭示前代 `TM-V4d` 在 `Build 2 Layer 986` 命中右上 2 框但漏掉左下 2 框，直接解释其严重度坍缩至 `34 vs 206`，而 `TM-V5e` 全部 `4/4` 框命中）；
   - **假阳性伪影区显式框出**：在无缺陷负样本误报（`FP`）子图中，对 `CAM >= 0.58` 的连通高激活条纹/扫描纹伪影区自动标出亮红虚线 `×误检#k` 框，与 `TM-V5e` 的 `√ 0 误检` 静默底图形成强烈对比。
