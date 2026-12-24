import os, json, time, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, mean_absolute_error, r2_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor

warnings.filterwarnings("ignore")

DATA_DIR = "/root/autodl-tmp/supplementary_datasets/meltpoolnet"
OUT_DIR = "/root/autodl-tmp/meltpoolnet_benchmark"

def clean_num(df, cols):
    cols = [c for c in cols if c in df.columns]; X = df[cols].copy()
    for c in cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    return X.values.astype(np.float32)

def run_classification():
    df = pd.read_csv(os.path.join(DATA_DIR, "meltpoolnet_classification.csv"))
    # Keep 4 main defect/process modes (exclude 8 ultra-rare spatter rows)
    valid_cls = ["desirable", "keyhole", "LOF", "balling"]
    df = df[df["meltpool shape"].isin(valid_cls)].reset_index(drop=True)

    num_cols = [
        "Power", "Velocity", "Hatch spacing", "layer thickness", "beam D",
        "density", "Cp", "k", "melting T", "absorption coefficient", "minimal absorptivity",
        "Zn (wt%)", "Mg (wt%)", "Si (wt%)", "Al (wt%)", "Sn (wt%)", "Zr (wt%)", "W (wt%)",
        "Ti (wt%)", "V (wt%)", "Co (wt%)", "Cu (wt%)", "Ta (wt%)", "Nb (wt%)",
        "Ni (wt.%)", "Cr (wt.%)", "Fe (wt.%)", "Mn (wt.%)", "Mo (wt.%)"
    ]
    X = clean_num(df, num_cols)
    le = LabelEncoder()
    y = le.fit_transform(df["meltpool shape"].values)
    groups = df["Material"].values

    models = {
        "LR": lambda: LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=42),
        "RF": lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=2),
        "HGB": lambda: HistGradientBoostingClassifier(max_iter=300, random_state=42),
        "XGB": lambda: xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss", random_state=42, n_jobs=2),
        "LGB": lambda: lgb.LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, class_weight="balanced", random_state=42, verbose=-1, n_jobs=2),
        "CatBoost": lambda: CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05, auto_class_weights="Balanced", random_seed=42, verbose=0, thread_count=2),
    }

    rows = []
    for proto_name, splitter in [
        ("M1_Random5Fold", list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y))),
        ("M2_CrossMaterial5Fold", list(GroupKFold(n_splits=5).split(X, y, groups))),
    ]:
        for mname, mfn in models.items():
            y_trues, y_preds, y_probs = [], [], []
            fold_f1s = []
            for tr, te in splitter:
                imp = SimpleImputer(strategy="median")
                sc = StandardScaler()
                X_tr = sc.fit_transform(imp.fit_transform(X[tr]))
                X_te = sc.transform(imp.transform(X[te]))
                clf = mfn()
                clf.fit(X_tr, y[tr])
                pred = clf.predict(X_te).ravel()
                prob = clf.predict_proba(X_te)
                y_trues.append(y[te])
                y_preds.append(pred)
                y_probs.append(prob)
                fold_f1s.append(f1_score(y[te], pred, average="macro", zero_division=0))
            yt = np.concatenate(y_trues)
            yp = np.concatenate(y_preds)
            ypr = np.concatenate(y_probs, axis=0)
            acc = accuracy_score(yt, yp) * 100
            mf1 = f1_score(yt, yp, average="macro", zero_division=0) * 100
            try:
                auc = roc_auc_score(yt, ypr, multi_class="ovr", average="macro") * 100
            except Exception:
                auc = float("nan")
            rows.append({
                "Task": "Classification_4Class",
                "Protocol": proto_name,
                "Model": mname,
                "N_Samples": len(yt),
                "Acc_pct": round(acc, 2),
                "MacroF1_pct": round(mf1, 2),
                "FoldF1_Std": round(float(np.std(fold_f1s) * 100), 2),
                "MacroAUC_pct": round(auc, 2),
            })
    return pd.DataFrame(rows)

def run_regression():
    df = pd.read_csv(os.path.join(DATA_DIR, "meltpoolnet_regression.csv"))
    num_cols = [
        "Power", "Velocity", "powder flowrate", "layer thickness", "beam D", "Hatch spacing",
        "density", "Cp", "k", "melting T", "minimum absorptivity",
        "Ti (wt%)", "V (wt%)", "Al (wt%)", "Ni (wt.%)", "Cr (wt.%)", "Fe (wt.%)", "Mo (wt.%)"
    ]
    rows = []
    for target in ["depth of meltpool", "width of melt pool"]:
        sub = df.copy()
        sub[target] = pd.to_numeric(sub[target], errors="coerce")
        sub = sub[sub[target].notna() & (sub[target] > 0)].reset_index(drop=True)
        X = clean_num(sub, num_cols)
        y = sub[target].values.astype(np.float32)
        groups = sub["Material"].values

        models = {
            "Ridge": lambda: Ridge(alpha=1.0),
            "RF": lambda: RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=2),
            "HGB": lambda: HistGradientBoostingRegressor(max_iter=300, random_state=42),
            "XGB": lambda: xgb.XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=2),
            "LGB": lambda: lgb.LGBMRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=2),
            "CatBoost": lambda: CatBoostRegressor(iterations=300, depth=6, learning_rate=0.05, random_seed=42, verbose=0, thread_count=2),
        }
        from sklearn.model_selection import KFold
        for proto_name, splitter in [
            ("M3_Random5Fold", list(KFold(n_splits=5, shuffle=True, random_state=42).split(X, y))),
            ("M4_CrossMaterial5Fold", list(GroupKFold(n_splits=5).split(X, y, groups))),
        ]:
            for mname, mfn in models.items():
                yt_all, yp_all = [], []
                for tr, te in splitter:
                    imp = SimpleImputer(strategy="median")
                    sc = StandardScaler()
                    X_tr = sc.fit_transform(imp.fit_transform(X[tr]))
                    X_te = sc.transform(imp.transform(X[te]))
                    reg = mfn()
                    reg.fit(X_tr, y[tr])
                    pred = np.clip(reg.predict(X_te), 0, None)
                    yt_all.append(y[te])
                    yp_all.append(pred)
                yt = np.concatenate(yt_all)
                yp = np.concatenate(yp_all)
                rows.append({
                    "Task": f"Regression_{target.split()[0]}",
                    "Protocol": proto_name,
                    "Model": mname,
                    "N_Samples": len(yt),
                    "MAE_um": round(float(mean_absolute_error(yt, yp)), 2),
                    "R2": round(float(r2_score(yt, yp)), 4),
                })
    return pd.DataFrame(rows)

def main():
    t0 = time.time()
    df_cls = run_classification()
    df_reg = run_regression()
    df_cls.to_csv(os.path.join(OUT_DIR, "meltpoolnet_classification_summary.csv"), index=False)
    df_reg.to_csv(os.path.join(OUT_DIR, "meltpoolnet_regression_summary.csv"), index=False)

    md = ["# MeltpoolNet Cross-Material & Multi-Process Benchmark Summary\n"]
    md.append(f"Elapsed: {time.time()-t0:.1f}s\n")
    md.append("## 1. 4-Class Melt-Pool Defect Mode Classification (`desirable / keyhole / LOF / balling`)\n")
    md.append(df_cls.to_markdown(index=False))
    md.append("\n\n## 2. Melt-Pool Geometry Regression (`depth` & `width`, µm)\n")
    md.append(df_reg.to_markdown(index=False))
    with open(os.path.join(OUT_DIR, "MELTPOOLNET_SUMMARY.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))

if __name__ == "__main__":
    main()
