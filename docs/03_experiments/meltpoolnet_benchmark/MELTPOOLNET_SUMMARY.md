# MeltpoolNet Cross-Material & Multi-Process Benchmark Summary

Elapsed: 1207.6s

## 1. 4-Class Melt-Pool Defect Mode Classification (`desirable / keyhole / LOF / balling`)

| Task                  | Protocol              | Model    |   N_Samples |   Acc_pct |   MacroF1_pct |   FoldF1_Std |   MacroAUC_pct |
|:----------------------|:----------------------|:---------|------------:|----------:|--------------:|-------------:|---------------:|
| Classification_4Class | M1_Random5Fold        | LR       |        1241 |     57.13 |         57.75 |         2.35 |          81.87 |
| Classification_4Class | M1_Random5Fold        | RF       |        1241 |     84.69 |         83.94 |         2.33 |          96.63 |
| Classification_4Class | M1_Random5Fold        | HGB      |        1241 |     85.41 |         83.88 |         2.39 |          96.8  |
| Classification_4Class | M1_Random5Fold        | XGB      |        1241 |     85.01 |         83.94 |         2.76 |          96.94 |
| Classification_4Class | M1_Random5Fold        | LGB      |        1241 |     85.41 |         84.47 |         1.27 |          96.9  |
| Classification_4Class | M1_Random5Fold        | CatBoost |        1241 |     80.42 |         79.73 |         2.66 |          95.13 |
| Classification_4Class | M2_CrossMaterial5Fold | LR       |        1241 |     39.32 |         34.47 |         9.79 |          65.74 |
| Classification_4Class | M2_CrossMaterial5Fold | RF       |        1241 |     41.42 |         32.83 |         6.99 |          63.91 |
| Classification_4Class | M2_CrossMaterial5Fold | HGB      |        1241 |     47.46 |         43.92 |        10.03 |          69.13 |
| Classification_4Class | M2_CrossMaterial5Fold | XGB      |        1241 |     45.93 |         39.05 |         6.73 |          67.26 |
| Classification_4Class | M2_CrossMaterial5Fold | LGB      |        1241 |     46.82 |         44.53 |        10.42 |          68.12 |
| Classification_4Class | M2_CrossMaterial5Fold | CatBoost |        1241 |     42.55 |         39.41 |         8.25 |          64.07 |


## 2. Melt-Pool Geometry Regression (`depth` & `width`, µm)

| Task             | Protocol              | Model    |   N_Samples |   MAE_um |      R2 |
|:-----------------|:----------------------|:---------|------------:|---------:|--------:|
| Regression_depth | M3_Random5Fold        | Ridge    |        1443 |   117.72 |  0.8413 |
| Regression_depth | M3_Random5Fold        | RF       |        1443 |    48.3  |  0.9446 |
| Regression_depth | M3_Random5Fold        | HGB      |        1443 |    81.98 |  0.6818 |
| Regression_depth | M3_Random5Fold        | XGB      |        1443 |    51.51 |  0.9363 |
| Regression_depth | M3_Random5Fold        | LGB      |        1443 |    95.42 |  0.7072 |
| Regression_depth | M3_Random5Fold        | CatBoost |        1443 |    56.78 |  0.9496 |
| Regression_depth | M4_CrossMaterial5Fold | Ridge    |        1443 |   204.87 |  0.4177 |
| Regression_depth | M4_CrossMaterial5Fold | RF       |        1443 |   166.63 |  0.1011 |
| Regression_depth | M4_CrossMaterial5Fold | HGB      |        1443 |   206.39 | -0.0693 |
| Regression_depth | M4_CrossMaterial5Fold | XGB      |        1443 |   166.58 |  0.1338 |
| Regression_depth | M4_CrossMaterial5Fold | LGB      |        1443 |   205.05 | -0.0926 |
| Regression_depth | M4_CrossMaterial5Fold | CatBoost |        1443 |   161.74 |  0.0747 |
| Regression_width | M3_Random5Fold        | Ridge    |        1148 |   143.82 |  0.9591 |
| Regression_width | M3_Random5Fold        | RF       |        1148 |    39.33 |  0.9931 |
| Regression_width | M3_Random5Fold        | HGB      |        1148 |    98.13 |  0.9538 |
| Regression_width | M3_Random5Fold        | XGB      |        1148 |    40.15 |  0.9954 |
| Regression_width | M3_Random5Fold        | LGB      |        1148 |   118.14 |  0.9437 |
| Regression_width | M3_Random5Fold        | CatBoost |        1148 |    40.22 |  0.9972 |
| Regression_width | M4_CrossMaterial5Fold | Ridge    |        1148 |   459.53 |  0.3438 |
| Regression_width | M4_CrossMaterial5Fold | RF       |        1148 |   312.13 |  0.0781 |
| Regression_width | M4_CrossMaterial5Fold | HGB      |        1148 |   477.15 | -0.2833 |
| Regression_width | M4_CrossMaterial5Fold | XGB      |        1148 |   330.44 |  0.0873 |
| Regression_width | M4_CrossMaterial5Fold | LGB      |        1148 |   478.84 | -0.2808 |
| Regression_width | M4_CrossMaterial5Fold | CatBoost |        1148 |   379.48 |  0.0338 |
