# D:/PAPER 服务器实验严格审查报告

审查对象：
- 第一类原始实验：`/root/autodl-tmp/paperspine_pilot_20261215/`（2026-12-15，冻结）
- 第二类修订实验：`/root/autodl-tmp/hurdle_revision_20261216/`（2026-12-16，189/189 完成）
- 相关脚本、缓存、划分、汇总 CSV 与本地副本已逐行核对。

## 0. 总体结论

1. **没有发现“标签直接进入特征”的显式泄漏**：`jim_extracted_features_21d.csv` 的特征由图像/元数据计算，未见用 `Porosity Label` 或 `Porosity Size` 生成特征；`fit_apply_scaler` 只在 `train_idx` 上拟合；阈值只在 `val_idx` 上选；划分文件 train/val/test 两两不交；修订实验有代码哈希、manifest、逐帧预测和 split_audit。
2. **但存在多项严重的方法学/独立性问题**，足以影响论文结论：
   - S1/S2 是**随机帧级划分**，约 88%–90% 的测试帧存在同层相邻帧落在训练集，属于时间序列近重复泄漏，S1/S2 指标被系统性高估。
   - 71 个阳性帧只有 54 个不同孔径值；S3/S4 测试阳性中有 **15/71** 与训练集阳性具有完全相同的孔径值；Block 4 的 5 个阳性帧全部是同一个 0.9648 mm 值，且该值也出现在训练块中。测试集并非独立孔隙，回归指标存在目标值跨折重复/同一孔隙跨层重复的问题。
   - 存在 **零阳性验证折/测试折**：S3 折 7、10 与 S4 折 9 的验证块（Block 8）无阳性，阈值回退为 0.5；S3 折 8、S4 折 8 测试阳性为 0，AP/R² 为 NaN。这些折仍被计入部分均值（F1 计入 10 折，AP/MAE 只计入 9 或 5 折），分母不一致。
   - 原 pilot 中 **TTA 只用于 Ours，基线不用 TTA**；且 Ours 使用 3 通道物理工程图和 19/23/27 维特征，基线只用 1 通道图和 3/7 维特征。S1/S2/S3/S4 的“Ours 优于基线”不是公平对比。
   - 修订实验声称“所有变体保持相同回归 MLP 容量”，实际**回归头输入维度不同**：coupled 为 64，coax 为 83，asym/sym/learned 为 115；参数量 0.430M / 0.449M / 0.457M / 0.461M 不同。coupled vs decoupled、sym vs asym 的比较混杂了容量差异。
   - V0 与 V1 的损失函数也不同（`BaselineFocalMultiTaskLoss` vs `HurdleOrthogonalMultiTaskLoss`），并非只改变架构。
   - 最终修订结果中，**完整模型并未胜出**：S3 pooled MAE 最优是 `asym_single_noorth`（145.5 μm），S4 pooled MAE 最优是 `sym_bimodal_noorth`（58.5 μm），S3 pooled F1 最优是 `coupled_bimodal_coax`（0.636）。原 pilot S4 中 `Ours: SDH-Mamba` 的 PosMAE 为 848062 μm（约 848 mm），属于严重回归爆炸。
   - 原 pilot 的 S2/S3/S4 中，**Two-Part GBDT Hurdle (27D Pyro+IR)** 在多个协议上优于 Ours（S2 AP 93.64/MAE 10.3 μm；S3 MAE 42.2 μm；S4 AP 89.72/MAE 3.4 μm），而 Ours 在 S3 的 IR 版本 AP/MAE 均下降、S4 MAE 125.6 μm。论文不能写“全面优于基线”。

## 1. 数据与标签审计

- 总帧数 1564，层数 60（每层 6 层为一块，共 10 块），阳性帧 71（4.54%），不同孔径值 54。
- 阳性帧分布极不均衡：
  - Block 1（Layers 1–6）：44/159 阳性（27.7%），占全部阳性的 62%；
  - Block 2–10：每块 0–5 个阳性（0.6%–3.4%）；Block 8（Layers 43–48）为 0 阳性。
- 负样本异常：Frame 44，`Porosity Label=0` 但 `Porosity Size (mm)=0.237275`，标签与尺寸不一致。代码中 `true_all_size = labels * true_sizes` 把它当 0 处理，但原始数据需要清理或说明。
- 阳性帧中 67 个连续同尺寸簇；7 个尺寸值出现多帧，例如：
  - 0.9648 mm 出现在 frames 484, 510, 538, 539, 564, 613, 691, 722（layers 18–27，blocks 3/4/5）；
  - 0.9702 mm 出现在 frames 750, 776, 1029, 1071（layers 28–40）；
  - 0.9693 mm 出现在 layers 42 与 58；
  - 0.9677 mm 出现在 layers 49–51 多帧；
  - 0.9695 mm 出现在 layers 55–56。
- 这导致：
  - `split_audit.csv` 中 S3 fold 4：test_positive=5，但 `test_unique_positive_sizes=1`；
  - S3 测试阳性中 15 个与训练集阳性共享完全相同的孔径值；
  - 回归 `pos_mae` 在这些重复值上会被“同一目标值重复出现”影响，R² 在常数折上为 NaN；
  - 71/54 不能当作独立孔隙数（PROTOCOL 已承认，但论文中仍需明确）。

## 2. 数据泄露/独立性问题

### 2.1 严重：S1/S2 随机帧划分的相邻帧泄漏

`fixed_5seed_partitions.npz` 是帧级随机分层划分（train 1094 / val 235 / test 235，无索引重叠）。但帧按时间/层顺序排列，同一层内相邻帧间隔约 0.15 s，热图像高度相关。

实测（按索引相邻且同层）：
- seed 42：209/235（88.9%）测试帧至少有一个相邻帧在训练集；
- seed 100：212/235（90.2%）；
- seed 200：209/235（88.9%）；
- seed 300：208/235（88.5%）；
- seed 400：207/235（88.1%）。

这属于典型的**时间序列/近重复样本泄漏**，S1/S2 的 AP、F1、MAE 都会被高估。S1 还额外包含 `Layer, Time, Y, Z` 坐标，模型可利用坐标/帧邻近记忆，不能作为泛化证据。

### 2.2 中等：因果特征 `causal_innov` 的跨划分使用

`causal_innov` 用同一层前 1–5 帧的特征（不是标签）做差分。代码确实只取 `j < i` 且同层，方向是因果的；但在随机划分 S2 中，测试帧的 `causal_innov` 可能使用训练帧特征，属于**特征层面的 transductive 信息**；S3/S4 仅在测试块首帧可能用到前一块（训练块）的最后一帧。虽不是标签泄漏，但需在协议中说明，且 S2 结果不能视为纯独立测试。

### 2.3 中等：IR 匹配存在未来帧

IR 对齐按同层最近时间匹配，符号差范围 [-0.040, +0.040] s，中位 0；其中 **147 帧匹配到未来 IR 帧**（diff > 0，最大 40 ms）。若论文声称“在线/因果监测”，这 147 帧使用了未来最多 40 ms 的 IR 信息，属于轻微时间泄漏。应改为严格 `IR time <= pyro time` 或明确这是离线对齐。

### 2.4 严重：跨折重复孔径值/同一孔隙重复

见第 1 节。S3/S4 的测试块与训练块存在完全相同孔径值，且多帧/多层出现同一值，极可能是同一孔隙在多个帧/层的重复标注或同一事件重复采样。对于“未见层泛化”的独立测试，这会造成目标值泄漏，且阳性帧数被重复计数。

### 2.5 未发现但需保留的证据

- `fit_apply_scaler` 只使用 `train_idx` 的均值和方差（代码 `run_pilot_benchmark.py:227-232`），无全局标准化泄漏。
- `select_val_threshold` 只在 `val_idx` 上选阈值（`run_pilot_benchmark.py:675-684`），未使用测试标签。
- `run_revision.py` 显式断言 train/val/test 两两不交、并集等于总数；S4 额外断言层号严格递增。
- 特征提取 `jim_extracted_features_21d.csv` 中 `Porosity Label`/`Porosity Size` 只作为目标列，未见参与特征计算；`iso_R`、`ir_feats`、`causal_innov` 均由图像/传感器特征计算。
- 修订实验 manifest 中 source sha256 与服务器/本地副本一致；`revision_model.py` 与 `run_revision.py` 本地与服务器哈希一致。

## 3. 实验设计与公平性审计

### 3.1 严重：原 pilot 的 TTA 不对称

`run_pilot_full.py` / `run_pilot_worker.py` 中：
- 基线（PyroNet-2D、Res-RCNN、AnalyserPyro++、MFN-Mamba、Thermal-Mamba、GBDT）`use_tta=False`；
- Ours（SDH-Mamba、IR-SDH-Mamba）`use_tta=True`。

TTA 对 Ours 的 AP/F1/MAE 可能有增益，且推理时是两次前向，但 `measure_latency_ms` 只测单次前向，延迟被低估。**原 pilot 的所有 Ours vs 基线结论均不严格可比**。修订实验已统一 `tta=false`（manifest），这是正确的修正。

### 3.2 严重：输入表示与特征维度不匹配

- S1：Ours 使用 3 通道物理工程图 + 23D 特征；深度基线使用 1 通道图 + 7D 特征；GBDT 使用 7D 或 23D。
- S2/S3/S4：Ours 使用 3 通道 + 19D/27D；深度基线使用 1 通道 + 3D；GBDT 使用 19D/27D。
- 因此 Ours 的优势部分来自手工特征/通道，不是架构；同时 GBDT 27D 在 S2/S3/S4 的 MAE 优于 Ours，说明“特征工程 + 树模型”是强基线，必须公平对齐输入。

### 3.3 严重：修订实验容量不一致

`revision_model.py`：
- coupled 分支：`reg_in_dim = sub_dim = 64`，回归 MLP 输入 64；
- `ir_mode='none'`（coax）分支：`eq_cond_dim = coax_dim = 19`，`reg_in_dim = 64+19 = 83`；
- `ir_mode='sym'/'asym'`：`eq_cond_dim = total_phys_dim(27)+ir_emb_dim(24)=51`，`reg_in_dim = 64+51 = 115`。
- 分类侧 gate/add 输入维度也不同：coupled/asym 为 19，sym/learned 为 51。
- 实测参数量：`coupled_* = 0.430068M`，`coax = 0.448948M`，`asym = 0.45694M`，`sym = 0.461036M`，`learned = 0.46114M`。

因此 `coupled_bimodal_coax` vs `coax_bimodal_noorth` vs `asym_bimodal_*` 的差异混杂了“解耦/路由”和“回归头输入维度/参数量”两个因素。PROTOCOL 中“identical regression MLP capacity”的表述与代码不符，必须修正或重新对齐容量。

### 3.4 中等：V0 与 V1 损失函数不同

`UnifiedAblationMamba` 的 V0 使用 `BaselineFocalMultiTaskLoss`（alpha=0.75, reg_weight=1.5, 无 hurdle/log Huber），V1–V5 使用 `HurdleOrthogonalMultiTaskLoss`（alpha=0.80, reg_weight=2.5, 有 log Huber 和 hurdle 项）。V0→V1 同时改变头结构和损失，不能单独归因于“bounded hurdle”。

### 3.5 中等：验证集同时用于 checkpoint 选择和阈值选择

`run_gpu_deep` 每 2 个 epoch 在验证集上按 `val_obj = val_AP - 25*val_MAE` 选 best checkpoint，之后又在同一验证集上选 F1 最优阈值。这是常见的 mild optimism；在 S3/S4 验证块只有 1–5 个阳性时阈值极不稳定（实测阈值从 0.05 到 0.95，且多折触边被 clip）。严格做法是嵌套验证或固定 epoch/独立校准集。

### 3.6 严重：零阳性验证块导致阈值回退

S3 的验证块选择 `b_va = (b+1)%10 if b!=9 else 7`，没有检查验证块是否有阳性：
- S3 fold 7（test block 7, val block 8）：val_pos=0 → `select_val_threshold` 返回 0.5；
- S3 fold 10（test block 10, val block 8）：val_pos=0 → 返回 0.5；
- S4 fold 9（test block 9, val block 8）：val_pos=0 → 返回 0.5。

修订结果 `metrics.csv` 中 S3 fold 7、S3 fold 10、S4 fold 9 的所有 9 个变体 `val_th=0.5`，确认了这一点。这些折的 F1/FAR 没有经过有效校准，且被计入 F1 均值（F1 count=10），而 AP/MAE 因测试 0 阳性为 NaN 被跳过（count=9/5），汇总分母不一致。

另外 S3 fold 8（test block 8）与 S4 fold 8（test block 8）测试阳性为 0，AP/R² 为 NaN，但 F1/FAR 仍为 0/某个值；论文中不能把这些折当作有效检测评估。

### 3.7 中等：S3 块间分布极端不平衡

Block 1 阳性率 27.7%，其余块 0.6%–3.4%。S3 fold 1 测试 Block 1 有 44 个阳性，而训练集（排除 Block 1/2）只有 25 个阳性；测试 prevalence 远高于验证 Block 2（1.3%）。阈值在 Block 2 上校准后用于 Block 1，导致 fold 1 的 F1 很低（如 `asym_bimodal_orth` fold 1：AP 82.1%，但 F1 0.167，recall 9.1%）。因此：
- 不能只报 unweighted block mean AP（小折 1–2 个阳性，AP 可为 100% 或 60%，方差极大）；
- 必须同时报 pooled 指标，并单独报告 Block 1 / bulk (Layers 7–60)；
- `pooled_metrics.csv` 目前没有 pooled AP，只给了 pooled F1/FAR/MAE，应补齐。

### 3.8 中等：S4 样本量极小且曾发生回归爆炸

S4 仅 6 个前向步骤，测试共 17 个阳性（其中 1 个步骤 0 阳性）。原 pilot 中 `Ours: SDH-Mamba (19D Coax Coord-Free)` 的 S4 pooled PosMAE=848062 μm（848 mm），单步 Block 7/8 的 PosMAE 达 3603 mm / 1198 mm，R² 达 -3.4e13，属于 softplus 无界头的外推爆炸。修订版改为有界双峰头后 S4 PosMAE 降到 ~0.05–0.27 mm，但说明：
- 原 pilot 的“Ours”版本与修订版不是同一模型，论文必须明确版本；
- S4 17 个阳性不足以支撑强结论，只能作为探索性压力测试。

## 4. 结果层面的审查

### 4.1 原 pilot 关键结果（需谨慎引用）

- S1 Ours SDH AP 93.95、MAE 32.3 μm；但 TTA/特征不匹配，不能作为公平胜出。
- S2 Ours SDH 19D AP 93.03、MAE 33.4 μm；GBDT 27D AP 93.64、MAE 10.3 μm 更优。
- S3 Ours SDH 19D BlkMeanAP 94.02、BulkMAE 84.8 μm；但 pooled AP 73.71、pooled F1 0.574；GBDT 27D BulkMAE 42.2 μm 更优。
- S4 Ours SDH AP 93.44 但 MAE 848062 μm（爆炸）；GBDT 27D AP 89.72、MAE 3.4 μm。
- H2（IR 增益）：S2 Ours IR MAE 27.1 vs SDH 33.4（-18.7%，达到 ≥15% 阈值），但 S1/S3 IR 反而使 AP/MAE 变差；S4 IR MAE 125.6 优于爆炸的 SDH，但不如 GBDT。H2 仅部分/不稳定支持。

### 4.2 修订实验关键结果

- 9 变体 × 21 划分 = 189 次，35 epochs，单视图（tta=false），全部完成。
- S3 pooled MAE（μm）：`asym_single_noorth` 145.5 最优；`asym_softplus_noorth` 150.2；`sym_bimodal_noorth` 161.3；`asym_bimodal_noorth` 174.8；`asym_bimodal_orth` 195.4；`coax_bimodal_noorth` 199.4；`coupled_softplus_coax` 211.9；`coupled_bimodal_coax` 223.2。完整模型（asym_bimodal_orth）不是最优。
- S3 pooled F1：`coupled_bimodal_coax` 0.636 最高；`learned_task_gate` 0.614；`sym_bimodal_noorth` 0.587；`asym_bimodal_orth` 0.537。
- S4 pooled MAE（μm）：`sym_bimodal_noorth` 58.5 最优；`learned_task_gate` 61.9；`asym_bimodal_orth` 89.2；`coax_bimodal_noorth` 97.4；`asym_bimodal_noorth` 101.0；`asym_single_noorth` 115.2；`asym_softplus_noorth` 141.5；`coupled_softplus_coax` 143.5；`coupled_bimodal_coax` 274.3。
- S4 pooled F1：`asym_bimodal_orth` 0.882 最高；`coax_bimodal_noorth` 0.875；`coupled_softplus_coax` 0.839；`asym_bimodal_noorth` 0.833。
- 结论：**“非对称 + 双峰 + 正交 + 解耦”完整模型没有在所有协议上稳定胜出**；不同协议的最优变体不同（S3 MAE 单峰最好，S4 MAE 对称最好，S3 F1 耦合最好）。只能写成“探索性消融/架构必要性检验”，不能写“完整模型最优”或“各组件均必要”。

### 4.3 统计问题

- S3/S4 阳性数极少（S3 每折 0–44，多数 1–5；S4 每步 0–5，总 17），AP/F1/MAE 方差极大；`summary.csv` 的 std 已显示 S3 AP std 8–16、F1 std 0.33–0.41，说明均值不稳定。
- 原 pilot `summarize_5seed` 的 paired t-test 仅 5 个种子且多模型多重比较未校正；p 值不能作为强显著性证据。
- `RESULTS.md` 的 mean 表对 NaN 采用 pandas 默认跳过，导致不同变体/协议的有效折数不同（S3 pr_auc n=9，f1 n=10，pos_mae n=9；S4 pr_auc n=5，f1 n=6，pos_mae n=5），汇总表未显式列出 n，容易误读。
- `pooled_metrics.csv` 明确写了 “no cross-model significance claim”，这是正确的，但论文中若引用 pooled 差异需给出置信区间/配对检验。

## 5. 代码/可复现性问题

- `run_pilot_full.py` 与 `run_pilot_worker.py` 对 S3 的 `bulk_mask` 定义不同：`run_pilot_benchmark.py` 用 `layers >= 13`，`run_pilot_full.py`/worker 用 `layers >= 7`（最终 `s3_parallel_summary` 标为 L7–60，采用 >=7）。同名指标不同定义，需统一并在论文写清楚。
- S3 pooled 二值化：`run_pilot_full.py` 用 `np.median(val_ths)` 统一阈值，`run_pilot_worker.py` 用每折 `res["val_th"]`；两套实现结果不可直接互换。
- `ablation_single_fast.py`、`ab_companion_v4_v5lat.py` 设置了 `torch.backends.cudnn.benchmark = True`，与 `run_gpu_deep` 默认设置不同，可能引入运行间非确定性；严格复现应关闭 benchmark、开启 deterministic（或至少记录）。
- V5 存在两套实现：`v1_1_exploratory_asym.py` 的 `AsymIR_SDHMamba` 与 `run_final_ablation_and_diagnostics.py` 的 `UnifiedAblationMamba(ir_mode='asym')`；虽然当前逻辑近似一致，但双实现有漂移风险。修订实验 `revision_model.py` 是统一实现，较干净。
- `v5_latent_and_oof_diagnostics.csv` 中 `pi_bulk/z_inv_norm/z_eq_norm/subspace_abs_cos` 是用 seed-42 训练集（train_42）训练后对全部 1564 帧（含 train_42 与 test_42）前向得到的；这些 latent 诊断不是 held-out 指标，不能用于声称泛化分离度（OOF_LOGO10 列是另外的 OOF 预测，需区分）。
- 修订实验的 `manifest.json` 只记录运行前源文件哈希，不记录每个结果对应的代码版本；如果结果目录被续跑/修改脚本，存在混合版本风险。当前 189 个 JSON 时间戳集中在 12-16，未发现混合迹象。
- `run_revision.py` 的 `assert np.isfinite` 很好；原 pilot 没有该断言，导致 S4 848 mm 爆炸值直接进入汇总。

## 6. 建议的整改优先级

### P0（投稿前必须处理）
1. **重做 S1/S2 评估或明确降级**：随机帧划分存在相邻帧泄漏，不能作为主要泛化结果；至少改为“按层/按连续时间段分组”的划分，或明确 S1/S2 仅用于“同分布帧内插值”，S3/S4 才是泛化检验。论文中不要把 S2 的高分当作独立泛化。
2. **处理重复孔径/同一孔隙问题**：用 XCT 连通域/事件 ID 重新分组；若无法获得，至少在论文中报告“71 阳性帧 / 54 不同孔径值 / 多帧重复同一值”，并做“按孔径值分组”的敏感性分析（GroupKFold by size/pore event），证明结论不是由重复值驱动。
3. **修正零阳性折**：验证块选择必须保证有阳性（或对零阳性折不计入 F1 均值，并明确列出）；汇总表同时列出 n；S3/S4 的 NaN 折不要混入均值。建议报告 pooled 指标 + 每折明细，而非仅均值。
4. **公平对齐基线**：所有模型使用相同输入（同一 3ch/1ch、同一特征维度）、相同 TTA 设置、相同参数量/训练预算；原 pilot 的 TTA 不对称和特征不匹配必须重跑或撤回相关结论。
5. **修正容量声明**：要么把 coupled/coax/asym/sym 的回归头输入维度对齐（例如统一用相同 `reg_in_dim` 或相同投影后再比较），要么在论文中明确承认参数量不同并做参数量匹配的对照。PROTOCOL 的“identical regression MLP capacity”必须改写。
6. **修正结论表述**：当前数据不支持“完整 Asym-IR-SDH-Mamba 在所有协议上最优/各组件必要”；应写成“探索性消融显示……在不同协议下最优变体不一致；IR 对尺寸的增益在部分设置下出现但不稳定；S4 存在小样本不稳定”。保留负结果。

### P1（强烈建议）
7. 清理 Frame 44（label=0, size=0.237）标签不一致；说明处理方式（剔除或修正）。
8. 对 IR 匹配加严格因果约束（只用 `IR time <= pyro time`），或明确这是离线对齐并量化 147 帧未来 40 ms 的影响。
9. 统一 `bulk_mask` 定义（Layers >=7 vs >=13）、统一 S3/S4 pooled 阈值策略；重新生成 `s3_parallel_summary.csv` / `pooled_metrics.csv` 并在 README 中记录。
10. 在 `pooled_metrics.csv` 中补 pooled AP/AUC 与 bootstrap 95% CI；报告 S3 的 Block 1 与 Bulk 分开结果，避免 44 个阳性主导 pooled 指标。
11. 关闭 `cudnn.benchmark`，固定 deterministic；对 V5 只保留一套实现（revision_model.py）。
12. 明确区分 `v5_latent_and_oof_diagnostics.csv` 的 latent 诊断（全帧前向，非 held-out）与 OOF 预测指标。

### P2（加分项）
13. 用嵌套验证/独立校准集解决“同一验证集选 checkpoint + 选阈值”的乐观偏差。
14. 对 S3/S4 小样本报告每折结果与 Wilson/Clopper-Pearson 区间或 bootstrap，不把均值差异当显著。
15. 补充“按事件/按孔径值分组”的 GroupKFold、外部试件、XCT 独立孔隙 ID 的验证（PROTOCOL 已列为 pending，论文应明确未完成）。

## 7. 可直接用于论文/汇报的诚实表述

- “本研究在单一 Ti-6Al-4V 薄壁试件的 1564 帧、71 个阳性帧（54 个不同孔径值，无独立孔隙 ID）上进行探索性分析；S1/S2 为帧级随机划分，存在相邻帧相关性，S3/S4 为层块留出与前向链，属于已研究数据上的鲁棒性检查，不是独立外部确认。”
- “原 pilot 的深度基线对比存在 TTA 与输入特征不对齐，修订实验统一了单视图评估（tta=false）与统一特征/骨干；修订结果显示完整非对称双峰模型并非所有协议最优，S3/S4 的最优变体分别为 asym_single（MAE）与 sym/learned（MAE/F1），提示当前证据不足以断言完整架构的普遍必要性。”
- “Two-Part GBDT Hurdle 在多个协议上仍是强基线，尤其在尺寸 MAE 上；本文的贡献应聚焦于机制假设与非对称路由的探索性证据，而非 SOTA 宣称。”

## 8. 关键核查数字索引

- S1/S2 相邻帧泄漏：88.9%, 90.2%, 88.9%, 88.5%, 88.1%（5 个 seed）。
- S3/S4 零阳性验证折：S3 fold 7、10；S4 fold 9（val block 8，0 阳性）→ `val_th=0.5`。
- 零阳性测试折：S3 fold 8、S4 fold 8（Block 8，0 阳性）→ AP/R² NaN。
- 阳性/不同尺寸：71 / 54；连续同尺寸簇 67；S3 测试阳性与训练同尺寸 15/71。
- 重复尺寸示例：0.9648 mm 在 layers 18–27 的 8 帧；0.9702 mm 在 layers 28–40 的 4 帧。
- 修订参数量：coupled 0.430068M；coax 0.448948M；asym 0.45694M；sym 0.461036M；learned 0.46114M。
- 修订回归头输入维度：coupled 64；coax 83；asym/sym/learned 115。
- 修订 S3 pooled MAE 最优：`asym_single_noorth` 145.5 μm；S4 pooled MAE 最优：`sym_bimodal_noorth` 58.5 μm。
- 原 pilot S4 `Ours SDH-Mamba` PosMAE 848062 μm（异常）；`Two-Part GBDT 27D` S4 PosMAE 3.4 μm、AP 89.72%。
- 原 pilot S2 `Two-Part GBDT 27D` AP 93.64%、MAE 10.3 μm，优于 Ours IR-SDH 90.88%/27.1 μm。
