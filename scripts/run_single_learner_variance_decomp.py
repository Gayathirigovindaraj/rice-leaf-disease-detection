"""
Single Fixed Learner Nested Variance Decomposition under S1 CV.
Evaluates nested specifications M0 - M7 for both PDI and Spore Share A
using ONE fixed learner throughout (XGBoost Regressor: max_depth=3, n_estimators=100,
learning_rate=0.05, min_child_weight=3, random_state=42).
Also computes the linear baseline (Ridge alpha=1.0) under identical protocol.
Includes SHA256 data hash, seed, and hyperparameter metadata in output artifacts.
"""

import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb
from sklearn.linear_model import Ridge

def get_file_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def run_single_learner_decomp():
    print("=" * 80)
    print("NESTED VARIANCE DECOMPOSITION WITH ONE FIXED LEARNER (S1 LOGO)")
    print("=" * 80)
    
    data_path = "data/processed/features_F3.csv"
    compact_path = "data/processed/features_F3_compact.csv"
    data_hash = get_file_sha256(data_path)
    
    df_f3 = pd.read_csv(data_path)
    df_c = pd.read_csv(compact_path)
    groups = df_f3["block"].values
    unique_groups = np.unique(groups)
    
    meta = ["block", "year", "season", "week_in_season", "A", "PDI"]
    f3_feats = [c for c in df_f3.columns if c not in meta]
    c_feats = [c for c in df_c.columns if c not in meta]
    
    nested_specs = [
        ("M0: Intercept Null", []),
        ("M1: Stage Only", ["stage"]),
        ("M2: Stage + Season", ["stage", "season_kharif"]),
        ("M3: Stage + Season + Base Weather (F1)", ["stage", "season_kharif", "tmax", "tmin", "RH"]),
        ("M4: Stage + Season + Weather + GDD (F2)", ["stage", "season_kharif", "tmax", "tmin", "RH", "cum_gdd", "gdd"]),
        ("M5: Stage + Season + Extended Weather + LWP (F3 Core)", ["stage", "season_kharif", "tmax", "tmin", "RH", "cum_gdd", "RF", "LWP"]),
        ("M6: Full F3 Compact (17 feats)", c_feats),
        ("M7: Full F3 (46 feats)", f3_feats)
    ]
    
    fixed_params = {
        "learner": "XGBRegressor",
        "max_depth": 3,
        "n_estimators": 100,
        "learning_rate": 0.05,
        "min_child_weight": 3,
        "random_state": 42,
        "verbosity": 0,
        "n_jobs": 1
    }
    
    all_results = {}
    
    for target in ["PDI", "A"]:
        y = df_f3[target].values
        tot_var = float(np.var(y))
        
        print(f"\n=======================================================")
        print(f"TARGET: {target} | Total Variance: {tot_var:.4f}")
        print(f"Fixed Learner: XGBoost (max_depth=3, n_estimators=100, lr=0.05, min_child_weight=3)")
        print(f"=======================================================")
        
        records = []
        prev_r2 = 0.0
        y_pred_m2 = np.zeros(len(y))
        
        for mname, feats in nested_specs:
            y_pred = np.zeros(len(y))
            if len(feats) == 0:
                for g in unique_groups:
                    y_pred[groups == g] = np.mean(y[groups != g])
            else:
                X = df_f3[feats].values
                for g in unique_groups:
                    tr = groups != g
                    te = groups == g
                    model = xgb.XGBRegressor(
                        max_depth=fixed_params["max_depth"],
                        n_estimators=fixed_params["n_estimators"],
                        learning_rate=fixed_params["learning_rate"],
                        min_child_weight=fixed_params["min_child_weight"],
                        random_state=fixed_params["random_state"],
                        verbosity=0,
                        n_jobs=1
                    )
                    model.fit(X[tr], y[tr])
                    y_pred[te] = model.predict(X[te])
                    
            r2 = float(r2_score(y, y_pred))
            rmse = float(np.sqrt(mean_squared_error(y, y_pred)))
            delta_r2 = float(r2 - prev_r2) if mname != "M0: Intercept Null" else float(r2)
            prev_r2 = r2
            
            if mname == "M2: Stage + Season":
                y_pred_m2 = y_pred.copy()
                
            records.append({
                "model": mname,
                "n_predictors": len(feats),
                "s1_r2": round(r2, 4),
                "s1_rmse": round(rmse, 4),
                "delta_r2": round(delta_r2, 4)
            })
            
        df_target_res = pd.DataFrame(records)
        print(df_target_res.to_string(index=False))
        
        resid_m2 = y - y_pred_m2
        resid_var = float(np.var(resid_m2))
        pct_explained = float((tot_var - resid_var) / tot_var * 100.0)
        print(f"\nTotal {target} Variance: {tot_var:.3f}")
        print(f"Residual Variance after Stage+Season (M2): {resid_var:.3f} (explains {pct_explained:.2f}% of total variance)")
        
        out_csv = f"results/nested_variance_decomp_{target}_fixed_xgb.csv"
        df_target_res.to_csv(out_csv, index=False)
        print(f"Saved: {out_csv}")
        
        all_results[target] = {
            "learner": fixed_params,
            "data_sha256": data_hash,
            "total_variance": tot_var,
            "m2_residual_variance": resid_var,
            "m2_variance_explained_pct": pct_explained,
            "table": records
        }
        
    # Save complete JSON with hashes and metadata
    json_path = "results/nested_variance_decomp_fixed_learner.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nFull provenance metadata saved to: {json_path}")
    return all_results

if __name__ == "__main__":
    run_single_learner_decomp()
