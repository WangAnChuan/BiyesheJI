# 2026-12-26 零泄漏全 3 随机种子 GPU 实验套件（`audited_suite_20261225`）100% 完成与 `M5` 统计/图表同步记录

## 用户交互脉络
1. 用户开启 RTX 3090 GPU 启动 `launch_gpu_all.sh`（4 分片并行运行 `1,221` 次 MSU 深度训练 + `396` 次 Aalto 深度训练 = `1,617` 次独立 GPU 训练）。
2. 中途查询运行进度与模型优势：在 MSU 首轮（Seed 0，333 折）跑完时实时确认 `Thermal-Mamba V4d` 与零测试偷看盲选 `TM-Nested-Auto` 将跨工况孔径回归误差削减 `58%–73%`。
3. 早间短暂停机后重新开机：通过完整性校验（`cleaned_partial = 0`）5 秒内断点续跑完剩余 `105` 折 Aalto 训练、单进程无干扰硬件推理延迟实测及 `step4_verify_and_summarize.py --mode full` 全量终审，于 `2026-12-26 13:39` 生成 `GPU_ALL_DONE`。
4. 全量终审汇总表及 `47.7 MB` 逐样本无损预测归档（`audited_predictions_archive_20261226.tar.gz`，存于仓库外本地目录）全部拉回本地，第一时间通知用户关闭 GPU 服务器省费。

## 最终核验硬事实（`3,339` 份预测 CSV 零漂移）
- **精度重算审计（`verification_report_full.csv`）**：
  - `msu_tabular`（`1,038` 份）、`aalto_tabular`（`324` 份）、`meltpoolnet_tabular`（`360` 份）、`msu_deep`（`1,221` 份）、`aalto_deep`（`396` 份）合计 **`3,339` 份**测试集预测 CSV：`max_ap_recompute_diff_pct = 0.0`、`max_f1_recompute_diff = 0.0`、`max_mae_recompute_diff_unit <= 2.27e-13`，失败记录 `0` 条。
- **核心 3 随机种子实测结论（`Seeds = 0, 1000, 2000`）**：
  1. **MSU DED 跨工况孔径计量**：`TM-V4d`（`S3: 162.2 ± 14.6 µm`, `S3_Buf1L: 166.6 ± 10.6 µm`, `S_Layer5F: 132.6 ± 8.8 µm`）与零偷看盲选 `TM-Nested-Auto`（`S3: 161.0 ± 1.4 µm`, `S3_Buf1L: 163.4 ± 21.3 µm`, `S_Layer5F: 135.8 ± 9.3 µm`）较全部 6 款外部深度基线（`383.3–527.9 µm`）误差降低 `58%–73%`；`S4` 建造前推检测 `TM-V4d` 获全场最高 `PoolAP = 89.3 ± 3.2%`，`TM-Nested-Auto` 获全场最高 `MeanAP = 96.7 ± 2.0%`（零阳性 `Fold 8 FAR = 0.45%`）。
  2. **Aalto LPBF 同构件跨块与跨未见构件留一泛化**：`A2_IntraBuildBlock10F` 上 `TM-V4d` 获最高 `PoolAP = 93.81 ± 1.30%` / `ThCtrAP = 90.97 ± 2.09%`（对全部 6 款外部深度基线块级配对精确 Wilcoxon $p = 0.0039 \sim 0.0234$）；`A3_LOBO3F` 跨未见构件留一上，`TM-V4d` 在 `Build 0 (26.18%)`、`Build 1 (65.72%)`、`Build 2 (94.14%)` 全部三个独立构件上 PR-AUC 均夺第一（`MeanAP = 62.01 ± 4.00%`, `ThCtrAP = 71.05%`），`TM-Nested-Auto` 达 `PoolAP = 52.89%`、`F1_mid = 0.646`，大幅超越全部 12 类表格与外部深度基线（`PoolAP 28.3%–33.2%`, `F1_mid 0.063–0.253`）。
  3. **单进程 RTX 3090 硬件效率**：`TM-V4d` 参数量 `0.4546M`（较 `ResNet-18` 压缩 `24.8×`），`Batch=1` 延迟 `6.273 ms`（相对 LENS `150 ms` 周期具备 `23.9×` 实时安全余量）。
