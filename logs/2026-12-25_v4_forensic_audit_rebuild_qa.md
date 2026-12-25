# 2026-12-25 独立实验审计（`Thermal_Mamba_V4_实验审计.md`）全量重构与无卡 CPU 预备验收记录

## 用户请求
- 用户提交独立深度审计报告 `Thermal_Mamba_V4_实验审计.md`，要求：“重新对服务器上的实验进行，完成之后我会打开GPU”。

## 执行与工程闭环摘要
1. **预注册锁定与零泄漏缓存重建（`step1_freeze_and_build_caches.py`）**：
   - 在服务器 `/root/autodl-tmp/audited_suite_20261225/` 建立全新隔离工作区，冻结原始数据文件 SHA-256 与环境快照 `metadata/PROTOCOL_PRE_REGISTRATION.json`（SHA-256: `0f2d377667f41ff0bd6b75bcdc71c09a8e61005bd378190e8fcb731bce4e9d71`）。
   - 彻底移除全局层内 5 帧历史预计算与 IR 非因果最近邻回退分支（`ir_future_count = 0`, `ir_missing_count = 0`），改为划分后在 `train / val / test` 各自内部独立计算层内因果历史特征（全 42 折 `cross_split_history_frames = 0`）。
   - 废弃依赖测试集孔径真值的 `S3b / S4b`，替换为纯几何无标签 1 层物理缓冲协议 `S3_Buf1L`（10 折）与 `S4_Buf1L`（6 折，`uses_test_truth = False`）；新增整层分组 5 折 `S_Layer5F`（层重叠 `= 0`）替代随机帧 `S2`；修正验证块选择使每一折 `val_pos >= 4`，并强制单列零阳性折 `B8` 误报率 `FAR%`。
   - 逐文件核实 Aalto 原始压缩包中 `1,550` 张缺省 XML 的 OT 图像与 `OT/Good`、`1,124` 张含 XML 图像与 `OT/Defects` 严格 `1:1` 对应（含 2 个零框 XML 文件记录在案）。
2. **三大表格套件无损 `float64` 全量重跑与第 44 帧敏感性审计（`step2_run_all_cpu_tabular_suites.py`）**：
   - 完成 MSU `1,038` 折 + 第 44 帧三种处理敏感性检验、Aalto `324` 折、MeltPoolNet `360` 折（修复 `'Mn (wt%)'` 拼写确保 `29/29` 与 `30/30` 特征零缺失，新增零重复输入 `CondGroup5F`、跨文献 `PaperGroup5F`、跨合金 `MaterialGroup5F`）。
   - 捕获并修复 pandas 默认 C 解析器在树模型概率尾数相差 1 ULP（`~1e-16`）时的 `0.0116%` 排序偏移，统一启用 `float_precision="round_trip"`。
3. **深度套件 CPU 干跑、权重保存重载与 Step 4 独立重算终审（`step3` & `step4`）**：
   - 验证全部 15 个 MSU 深度模型与 9 个 Aalto 深度模型实例化、参数量、`.pt` 最佳权重保存与重载（`max_prob_diff <= 4.99e-11`）、逐轮 `epochs/*.csv` 与无损预测 CSV 落盘，以及无测试集偷看的 `tm_nested_val_auto` 嵌套验证自动选模逻辑。
   - `step4_verify_and_summarize.py --mode cpu` 对全部 **1,726 份**已生成预测 CSV 逐份重算核验通过：`max_ap_recompute_diff_pct = 0.0`、`max_f1_recompute_diff = 0.0`、`max_mae_recompute_diff_unit <= 2.27e-13`，服务器生成 `CPU_ALL_DONE` 标记。
