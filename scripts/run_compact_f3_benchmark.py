"""
Compact F3 Benchmark Script (17 Features) under S1 Season-Blocked CV
Evaluates Ridge, Random Forest, XGBoost (unconstrained), and XGBoost (monotone on stage)
on the compact 17-feature set for both PDI and Spore Share A.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb

def calc_kge(y_true, y_pred):
    r = np.corrcoef(y_true, y_pred)[0, 1] if np.std(y_true) > 0 and np.std(y_pred) > 0 else 0.0
    alpha = np.std(y_pred) / (np.std(y_true) + 1e-12)
    beta = np.mean(y_pred) / (np.mean(y_true) + 1e-12)
    return float(1.0 - np.sqrt((r - 1.0)**2 + (alpha - 1.0)**2 + (beta - 1.0)**2))

def run_compact_f3_benchmark():
    print("=" * 70)
    print("RUNNING COMPACT F3 (17 FEATURES) BENCHMARK UNDER S1 CV")
    print("=" * 70)
    
    df = pd.read_csv("data/processed/features_F3_compact.csv")
    
    meta_cols = ["block", "year", "season", "week_in_season", "A", "PDI"]
    feat_cols = [c for c in df.columns if c not in meta_cols]
    print(f"Features ({len(feat_cols)}): {feat_cols}")
    
    targets = ["PDI", "A"]
    models = ["ridge", "rf", "xgb", "xgb_monotone"]
    
    groups = df["block"].values
    unique_groups = np.unique(groups)
    
    records = []
    
    for target in targets:
        y = df[target].values
        X = df[feat_cols].values
        
        for mname in models:
            y_pred = np.zeros(len(y))
            
            for g in unique_groups:
                tr = groups != g
                te = groups == g
                
                X_tr, y_tr = X[tr], y[tr]
                X_te = X[te]
                
                if mname == "ridge":
                    m = Pipeline([
                        ("scaler", StandardScaler()),
                        ("model", Ridge(alpha=1.0, random_state=42))
                    ])
                elif mname == "rf":
                    m = RandomForestRegressor(
                        min_samples_leaf=3,
                        n_estimators=100,
                        random_state=42,
                        n_jobs=1
                    )
                elif mname == "xgb":
                    m = xgb.XGBRegressor(
                        max_depth=3,
                        n_estimators=100,
                        learning_rate=0.05,
                        min_child_weight=3,
                        random_state=42,
                        verbosity=0,
                        n_jobs=1
                    )
                elif mname == "xgb_monotone":
                    constraints = tuple([1 if c == "stage" else 0 for c in feat_cols]) if target == "PDI" else None
                    m = xgb.XGBRegressor(
                        max_depth=3,
                        n_estimators=100,
                        learning_rate=0.05,
                        min_child_weight=3,
                        monotone_constraints=constraints,
                        random_state=42,
                        verbosity=0,
                        n_jobs=1
                    )
                    
                m.fit(X_tr, y_tr)
                y_pred[te] = m.predict(X_te)
                
            rmse = np.sqrt(mean_squared_error(y, y_pred))
            mae = mean_absolute_error(y, y_pred)
            r2 = r2_score(y, y_pred)
            kge = calc_kge(y, y_pred)
            
            records.append({
                "feature_set": "F3_compact",
                "n_features": len(feat_cols),
                "target": target,
                "model": mname,
                "rmse": round(rmse, 4),
                "mae": round(mae, 4),
                "r2": round(r2, 4),
                "nse": round(r2, 4),
                "kge": round(kge, 4)
            })
            
    df_out = pd.DataFrame(records)
    print("\n--- RESULTS TABLE ---")
    print(df_out.to_string(index=False))
    
    df_out.to_csv("results/f3_compact_benchmark_table.csv", index=False)
    print("\nSaved to: results/f3_compact_benchmark_table.csv")
    return df_out

if __name__ == "__main__":
    run_compact_f3_benchmark()
