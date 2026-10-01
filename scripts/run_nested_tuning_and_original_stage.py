"""
Exact Original Stage-Only Evaluation & Rigorous Nested Tuning (Inner Blocked CV)
Part A: Rerun exact original stage-only command:
        XGBoost(max_depth=3, n_estimators=50, default learning_rate=0.3, random_state=42)
        on feature ['stage'] under S1 LOGO CV.
Part B: Nested Tuning (Inner Blocked CV) for M1, M2, and M3:
        Outer loop: 8-fold LOGO.
        Inner loop: 7-fold LOGO on training blocks to select (max_depth, lr, n_est, min_child_weight).
        Refits with best inner parameters and evaluates on outer test block.
"""

import hashlib
import json
import itertools
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import LeaveOneGroupOut
import xgboost as xgb

def run_nested_tuning():
    print("=" * 80)
    print("PART A: EXACT ORIGINAL STAGE-ONLY RE-RUN")
    print("=" * 80)
    
    df_f3 = pd.read_csv("data/processed/features_F3.csv")
    y = df_f3["PDI"].values
    groups = df_f3["block"].values
    unique_groups = np.unique(groups)
    
    # 1. Exact original command: max_depth=3, n_estimators=50, default learning_rate (0.3), random_state=42
    # Feature: ['stage']
    logo = LeaveOneGroupOut()
    
    configs = [
        ("XGB (max_depth=3, n_est=50, default lr=0.3, random_state=42)", 
         {"max_depth": 3, "n_estimators": 50, "random_state": 42, "verbosity": 0, "n_jobs": 1}),
        ("XGB (max_depth=3, n_est=50, lr=0.05, random_state=42)", 
         {"max_depth": 3, "n_estimators": 50, "learning_rate": 0.05, "random_state": 42, "verbosity": 0, "n_jobs": 1}),
        ("XGB (max_depth=3, n_est=50, lr=0.10, random_state=42)", 
         {"max_depth": 3, "n_estimators": 50, "learning_rate": 0.10, "random_state": 42, "verbosity": 0, "n_jobs": 1}),
    ]
    
    orig_records = []
    for label, params in configs:
        y_pred = np.zeros(len(y))
        X_stage = df_f3[["stage"]].values
        for tr, te in logo.split(X_stage, y, groups=groups):
            m = xgb.XGBRegressor(**params)
            m.fit(X_stage[tr], y[tr])
            y_pred[te] = m.predict(X_stage[te])
            
        r2 = float(r2_score(y, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y, y_pred)))
        orig_records.append({
            "configuration": label,
            "features": "['stage']",
            "s1_r2": round(r2, 4),
            "s1_rmse": round(rmse, 4)
        })
        
    df_orig = pd.DataFrame(orig_records)
    print(df_orig.to_string(index=False))
    
    # -------------------------------------------------------------
    # PART B: NESTED TUNING (INNER BLOCKED CV) FOR M1, M2, M3
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PART B: NESTED TUNING (INNER BLOCKED CV) FOR M1, M2, M3")
    print("=" * 80)
    
    grid = {
        "max_depth": [2, 3, 4],
        "learning_rate": [0.05, 0.10],
        "n_estimators": [50, 100],
        "min_child_weight": [1, 3]
    }
    
    # Generate all candidate parameter combinations (3 * 2 * 2 * 2 = 24)
    keys = list(grid.keys())
    param_combos = [dict(zip(keys, v)) for v in itertools.product(*grid.values())]
    print(f"Total parameter combinations in inner grid: {len(param_combos)}", flush=True)
    
    m_specs = [
        ("M1: Stage Only", ["stage"]),
        ("M2: Stage + Season", ["stage", "season_kharif"]),
        ("M3: Stage + Season + Base Weather", ["stage", "season_kharif", "tmax", "tmin", "RH"])
    ]
    
    nested_results = []
    
    for m_name, feats in m_specs:
        print(f"\nRunning Nested Tuning for: {m_name}")
        print(f"Feature columns: {feats}")
        X = df_f3[feats].values
        
        y_pred_outer = np.zeros(len(y))
        outer_fold_details = []
        
        for outer_fold, (tr_idx, te_idx) in enumerate(logo.split(X, y, groups=groups)):
            test_block = groups[te_idx][0]
            X_tr, y_tr, g_tr = X[tr_idx], y[tr_idx], groups[tr_idx]
            X_te, y_te = X[te_idx], y[te_idx]
            
            # Inner Loop: 7-fold LOGO on X_tr
            best_inner_rmse = float("inf")
            best_params = None
            
            for p in param_combos:
                inner_cv_preds = np.zeros(len(y_tr))
                for in_tr, in_te in logo.split(X_tr, y_tr, groups=g_tr):
                    model = xgb.XGBRegressor(
                        max_depth=p["max_depth"],
                        learning_rate=p["learning_rate"],
                        n_estimators=p["n_estimators"],
                        min_child_weight=p["min_child_weight"],
                        random_state=42,
                        verbosity=0,
                        n_jobs=1
                    )
                    model.fit(X_tr[in_tr], y_tr[in_tr])
                    inner_cv_preds[in_te] = model.predict(X_tr[in_te])
                    
                inner_rmse = float(np.sqrt(mean_squared_error(y_tr, inner_cv_preds)))
                if inner_rmse < best_inner_rmse:
                    best_inner_rmse = inner_rmse
                    best_params = p
                    
            # Refit on full outer training set with best selected parameters
            best_model = xgb.XGBRegressor(
                max_depth=best_params["max_depth"],
                learning_rate=best_params["learning_rate"],
                n_estimators=best_params["n_estimators"],
                min_child_weight=best_params["min_child_weight"],
                random_state=42,
                verbosity=0,
                n_jobs=1
            )
            best_model.fit(X_tr, y_tr)
            y_pred_outer[te_idx] = best_model.predict(X_te)
            
            outer_fold_details.append({
                "outer_test_block": int(test_block),
                "best_inner_params": best_params,
                "best_inner_rmse": round(best_inner_rmse, 3)
            })
            print(f"  Fold {outer_fold+1}/8 (test block {test_block}): best inner RMSE={best_inner_rmse:.3f}, params={best_params}", flush=True)
            
        outer_r2 = float(r2_score(y, y_pred_outer))
        outer_rmse = float(np.sqrt(mean_squared_error(y, y_pred_outer)))
        
        # Per-block R2
        per_block_r2s = []
        for b in unique_groups:
            idx = groups == b
            mse_b = mean_squared_error(y[idx], y_pred_outer[idx])
            var_b = np.var(y[idx])
            per_block_r2s.append(round(float(1.0 - mse_b / (var_b + 1e-6)), 3))
            
        print(f"-> Outer S1 R2: {outer_r2:.4f}, Outer S1 RMSE: {outer_rmse:.4f}")
        
        nested_results.append({
            "model": m_name,
            "features": feats,
            "n_features": len(feats),
            "outer_s1_r2": round(outer_r2, 4),
            "outer_s1_rmse": round(outer_rmse, 4),
            "per_block_within_r2": per_block_r2s,
            "selected_params_summary": [d["best_inner_params"] for d in outer_fold_details]
        })
        
    df_nested = pd.DataFrame([
        {
            "model": r["model"],
            "features": str(r["features"]),
            "n_features": r["n_features"],
            "outer_s1_r2": r["outer_s1_r2"],
            "outer_s1_rmse": r["outer_s1_rmse"],
            "per_block_within_r2": str(r["per_block_within_r2"])
        }
        for r in nested_results
    ])
    
    print("\n--- NESTED TUNING FINAL COMPARISON ---")
    print(df_nested.to_string(index=False))
    
    out_csv = "results/nested_tuning_m1_m2_m3_table.csv"
    df_nested.to_csv(out_csv, index=False)
    
    out_json = "results/nested_tuning_m1_m2_m3_details.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "original_stage_only": orig_records,
            "nested_tuning": nested_results
        }, f, indent=2)
    print(f"\nSaved CSV: {out_csv}")
    print(f"Saved JSON: {out_json}")
    return orig_records, nested_results

if __name__ == "__main__":
    run_nested_tuning()
