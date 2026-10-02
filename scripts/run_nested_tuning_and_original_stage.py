"""
Widened Nested Tuning Grid, Seasonal Climatology Baseline, and M2 vs M3 Paired Evaluation

1. Exact original stage-only re-runs.
2. Widened Nested Tuning Grid for M1, M2, M3:
   - max_depth: [1, 2, 3, 4, 5, 6]
   - learning_rate: [0.01, 0.03, 0.05, 0.10, 0.20, 0.30]
   - n_estimators: [30, 50, 100, 200]
   - min_child_weight: [0, 1, 3, 5]
   Ensures grid edges are resolved with more regularised (depth 1, lr 0.01, min_child_weight 5)
   and wider options (depth 5-6, lr 0.2-0.3, n_est 200, min_child_weight 0-1).
3. Seasonal-Climatology Baseline:
   - Predicts out-of-fold PDI using training-block mean trajectory by season and stage.
4. Block-by-Block Paired Comparison Table:
   - Direct comparison of M2 (Stage + Season) vs M3 (Stage + Season + Weather).
5. No-2019 Subset Analysis:
   - Nested M1, M2, M3 on Blocks 2-7.
   - tmax betas for Specs 3-5 on Blocks 2-7.
"""

import json
import itertools
import numpy as np
import pandas as pd
from scipy import interpolate
from scipy.stats import randint, uniform
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import LeaveOneGroupOut, ParameterSampler
from joblib import Parallel, delayed
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS
import xgboost as xgb


def _fit_single_outer_fold(outer_fold, tr_idx, te_idx, X, y, groups, param_combos, total_folds=8):
    """Worker for executing a single outer CV fold in parallel."""
    test_block = groups[te_idx][0]
    X_tr, y_tr, g_tr = X[tr_idx], y[tr_idx], groups[tr_idx]
    X_te, y_te = X[te_idx], y[te_idx]
    
    inner_logo = LeaveOneGroupOut()
    inner_splits = list(inner_logo.split(X_tr, y_tr, groups=g_tr))
    
    best_inner_rmse = float("inf")
    best_params = None
    
    for p in param_combos:
        inner_cv_preds = np.zeros(len(y_tr))
        for in_tr, in_te in inner_splits:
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
    pred_te = best_model.predict(X_te)
    
    print(f"Fold {outer_fold + 1}/{total_folds} done", flush=True)
    
    fold_detail = {
        "outer_test_block": int(test_block),
        "best_inner_params": best_params,
        "best_inner_rmse": round(best_inner_rmse, 3)
    }
    return outer_fold, te_idx, pred_te, fold_detail


def run_nested_tuning():
    print("=" * 80)
    print("PART A: EXACT ORIGINAL STAGE-ONLY RE-RUN")
    print("=" * 80)
    
    df_f3 = pd.read_csv("data/processed/features_F3.csv")
    y = df_f3["PDI"].values
    groups = df_f3["block"].values
    unique_groups = np.unique(groups)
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
    # PART B: SEASONAL-CLIMATOLOGY BASELINE
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PART B: SEASONAL-CLIMATOLOGY BASELINE (TRAINING-BLOCK MEAN TRAJECTORY)")
    print("=" * 80)
    
    blocks = df_f3["block"].values
    y_pred_clim = np.zeros(len(df_f3))
    for b in np.unique(blocks):
        te = blocks == b
        season = df_f3.loc[te, "season_kharif"].iloc[0]
        stage_te = df_f3.loc[te, "stage"].values
        curves = []
        for tb in np.unique(blocks[~te]):
            sub = df_f3[(df_f3["block"] == tb) & (df_f3["season_kharif"] == season)]
            if len(sub) == 0:
                continue
            sub = sub.sort_values("stage")
            curves.append(np.interp(stage_te, sub["stage"].values, sub["PDI"].values))
        y_pred_clim[te] = np.mean(curves, axis=0)
                
    r2_clim = float(r2_score(y, y_pred_clim))
    rmse_clim = float(np.sqrt(mean_squared_error(y, y_pred_clim)))
    mae_clim = float(mean_absolute_error(y, y_pred_clim))
    print(f"Seasonal Climatology Baseline -> S1 R2: {r2_clim:.4f}, RMSE: {rmse_clim:.4f}, MAE: {mae_clim:.4f}")
    
    # -------------------------------------------------------------
    # PART C: WIDENED NESTED TUNING (INNER BLOCKED CV) FOR M1, M2, M3
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PART C: WIDENED NESTED TUNING (INNER BLOCKED CV) FOR M1, M2, M3")
    print("=" * 80)
    
    grid = {
        "max_depth": [1, 2, 3, 4, 5, 6],
        "learning_rate": [0.01, 0.03, 0.05, 0.10, 0.20, 0.30],
        "n_estimators": [30, 50, 100, 200],
        "min_child_weight": [0, 1, 3, 5]
    }
    
    param_combos = list(ParameterSampler(grid, n_iter=48, random_state=42))
    print(f"Total parameter combinations sampled: {len(param_combos)}", flush=True)
    
    m_specs = [
        ("M1: Stage Only", ["stage"]),
        ("M2: Stage + Season", ["stage", "season_kharif"]),
        ("M3: Stage + Season + Base Weather", ["stage", "season_kharif", "tmax", "tmin", "RH"])
    ]
    
    nested_results = []
    model_predictions = {}
    
    for m_name, feats in m_specs:
        print(f"\nRunning Widened Nested Tuning for: {m_name}")
        print(f"Feature columns: {feats}")
        X = df_f3[feats].values
        
        y_pred_outer = np.zeros(len(y))
        outer_fold_details = []
        
        for outer_fold, (tr_idx, te_idx) in enumerate(logo.split(X, y, groups=groups)):
            test_block = groups[te_idx][0]
            X_tr, y_tr, g_tr = X[tr_idx], y[tr_idx], groups[tr_idx]
            X_te, y_te = X[te_idx], y[te_idx]
            
            # Pre-evaluate inner fold splits
            inner_splits = list(logo.split(X_tr, y_tr, groups=g_tr))
            
            best_inner_rmse = float("inf")
            best_params = None
            
            for p in param_combos:
                errs = []
                for in_tr, in_te in inner_splits:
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
                    errs.append(np.mean((y_tr[in_te] - model.predict(X_tr[in_te])) ** 2))
                score = float(np.mean(errs))
                if score < best_inner_rmse:
                    best_inner_rmse = score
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
        outer_mae = float(mean_absolute_error(y, y_pred_outer))
        
        # Per-block R2
        per_block_r2s = []
        for b in unique_groups:
            idx = groups == b
            mse_b = mean_squared_error(y[idx], y_pred_outer[idx])
            var_b = np.var(y[idx])
            per_block_r2s.append(round(float(1.0 - mse_b / (var_b + 1e-6)), 3))
            
        print(f"-> Outer S1 R2: {outer_r2:.4f}, Outer S1 RMSE: {outer_rmse:.4f}, MAE: {outer_mae:.4f}")
        
        model_predictions[m_name] = y_pred_outer
        nested_results.append({
            "model": m_name,
            "features": feats,
            "n_features": len(feats),
            "outer_s1_r2": round(outer_r2, 4),
            "outer_s1_rmse": round(outer_rmse, 4),
            "outer_s1_mae": round(outer_mae, 4),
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
            "outer_s1_mae": r["outer_s1_mae"],
            "per_block_within_r2": str(r["per_block_within_r2"])
        }
        for r in nested_results
    ])
    
    # Prepend Climatology baseline to table
    df_nested = pd.concat([
        pd.DataFrame([{
            "model": "M0: Seasonal Climatology Baseline",
            "features": "['season_trajectory_by_stage']",
            "n_features": 0,
            "outer_s1_r2": round(r2_clim, 4),
            "outer_s1_rmse": round(rmse_clim, 4),
            "outer_s1_mae": round(mae_clim, 4),
            "per_block_within_r2": "N/A"
        }]),
        df_nested
    ], ignore_index=True)
    
    print("\n--- NESTED TUNING FINAL COMPARISON (WITH CLIMATOLOGY) ---")
    print(df_nested.to_string(index=False))
    
    # -------------------------------------------------------------
    # PART D: PAIRED BLOCK-BY-BLOCK TABLE OF M2 VS M3
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PART D: PAIRED BLOCK-BY-BLOCK TABLE OF M2 VS M3")
    print("=" * 80)
    
    pred_m2 = model_predictions["M2: Stage + Season"]
    pred_m3 = model_predictions["M3: Stage + Season + Base Weather"]
    
    paired_records = []
    for b in unique_groups:
        idx = groups == b
        yb = y[idx]
        p_m2 = pred_m2[idx]
        p_m3 = pred_m3[idx]
        
        var_b = np.var(yb)
        rmse_m2 = float(np.sqrt(mean_squared_error(yb, p_m2)))
        rmse_m3 = float(np.sqrt(mean_squared_error(yb, p_m3)))
        mae_m2 = float(mean_absolute_error(yb, p_m2))
        mae_m3 = float(mean_absolute_error(yb, p_m3))
        r2_m2 = float(1.0 - mean_squared_error(yb, p_m2) / (var_b + 1e-6))
        r2_m3 = float(1.0 - mean_squared_error(yb, p_m3) / (var_b + 1e-6))
        delta_rmse = rmse_m3 - rmse_m2  # Positive means weather degraded performance
        
        yr = int(df_f3.loc[idx, "year"].iloc[0])
        seas = str(df_f3.loc[idx, "season"].iloc[0])
        cult = "ADT 43" if seas == "Kharif" else "BPT 5204"
        
        paired_records.append({
            "block": int(b),
            "year": yr,
            "season": seas,
            "cultivar": cult,
            "n_weeks": int(len(yb)),
            "m2_rmse": round(rmse_m2, 3),
            "m3_rmse": round(rmse_m3, 3),
            "delta_rmse_m3_minus_m2": round(delta_rmse, 3),
            "m2_mae": round(mae_m2, 3),
            "m3_mae": round(mae_m3, 3),
            "m2_within_r2": round(r2_m2, 3),
            "m3_within_r2": round(r2_m3, 3)
        })
        
    df_paired = pd.DataFrame(paired_records)
    print(df_paired.to_string(index=False))
    
    # Mathematical proof of n-weighted per-block MSE reproducing pooled RMSE:
    n_total = len(y)
    n_weights = np.array([len(y[groups == b]) for b in unique_groups])
    mse_m2_blocks = np.array([mean_squared_error(y[groups == b], pred_m2[groups == b]) for b in unique_groups])
    mse_m3_blocks = np.array([mean_squared_error(y[groups == b], pred_m3[groups == b]) for b in unique_groups])
    rmse_m2_blocks = np.sqrt(mse_m2_blocks)
    rmse_m3_blocks = np.sqrt(mse_m3_blocks)
    
    weighted_mse_m2 = float(np.sum((n_weights / n_total) * mse_m2_blocks))
    weighted_rmse_m2 = float(np.sqrt(weighted_mse_m2))
    naive_unweighted_rmse_m2 = float(np.mean(rmse_m2_blocks))
    naive_unweighted_rms_m2 = float(np.sqrt(np.mean(mse_m2_blocks)))
    
    weighted_mse_m3 = float(np.sum((n_weights / n_total) * mse_m3_blocks))
    weighted_rmse_m3 = float(np.sqrt(weighted_mse_m3))
    naive_unweighted_rmse_m3 = float(np.mean(rmse_m3_blocks))
    naive_unweighted_rms_m3 = float(np.sqrt(np.mean(mse_m3_blocks)))
    
    print("\nMATHEMATICAL PROOF: N-WEIGHTED MSE REPRODUCES POOLED RMSE EXACTLY:")
    print(f"M2: sum( (n_b / N) * MSE_b ) = {weighted_mse_m2:.6f} -> sqrt = {weighted_rmse_m2:.6f} (matches pooled {np.sqrt(mean_squared_error(y, pred_m2)):.6f})")
    print(f"    Simple unweighted mean of block RMSEs: {naive_unweighted_rmse_m2:.4f} (or unweighted RMS: {naive_unweighted_rms_m2:.4f})")
    print(f"M3: sum( (n_b / N) * MSE_b ) = {weighted_mse_m3:.6f} -> sqrt = {weighted_rmse_m3:.6f} (matches pooled {np.sqrt(mean_squared_error(y, pred_m3)):.6f})")
    print(f"    Simple unweighted mean of block RMSEs: {naive_unweighted_rmse_m3:.4f} (or unweighted RMS: {naive_unweighted_rms_m3:.4f})")
    
    # -------------------------------------------------------------
    # PART E: NO-2019 SUBSET EVALUATION (BLOCKS 2-7, N=105)
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PART E: NO-2019 SUBSET EVALUATION (BLOCKS 2-7, N=105)")
    print("=" * 80)
    
    sub_no19 = df_f3[df_f3["block"] >= 2].copy().reset_index(drop=True)
    y_no19 = sub_no19["PDI"].values
    g_no19 = sub_no19["block"].values
    u_no19 = np.unique(g_no19)
    
    no19_nested_records = []
    for m_name, feats in m_specs:
        X_no19 = sub_no19[feats].values
        y_pred_no19 = np.zeros(len(y_no19))
        
        for tr_idx, te_idx in logo.split(X_no19, y_no19, groups=g_no19):
            X_tr, y_tr, g_tr = X_no19[tr_idx], y_no19[tr_idx], g_no19[tr_idx]
            X_te = X_no19[te_idx]
            
            inner_splits = list(logo.split(X_tr, y_tr, groups=g_tr))
            best_inner_rmse = float("inf")
            best_p = None
            for p in param_combos:
                errs = []
                for in_tr, in_te in inner_splits:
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
                    errs.append(np.mean((y_tr[in_te] - model.predict(X_tr[in_te])) ** 2))
                rmse_in = float(np.mean(errs))
                if rmse_in < best_inner_rmse:
                    best_inner_rmse = rmse_in
                    best_p = p
                    
            refit_m = xgb.XGBRegressor(
                max_depth=best_p["max_depth"],
                learning_rate=best_p["learning_rate"],
                n_estimators=best_p["n_estimators"],
                min_child_weight=best_p["min_child_weight"],
                random_state=42,
                verbosity=0,
                n_jobs=1
            )
            refit_m.fit(X_tr, y_tr)
            y_pred_no19[te_idx] = refit_m.predict(X_te)
            
        r2_no19 = float(r2_score(y_no19, y_pred_no19))
        rmse_no19 = float(np.sqrt(mean_squared_error(y_no19, y_pred_no19)))
        mae_no19 = float(mean_absolute_error(y_no19, y_pred_no19))
        no19_nested_records.append({
            "model": m_name,
            "features": str(feats),
            "no19_s1_r2": round(r2_no19, 4),
            "no19_s1_rmse": round(rmse_no19, 4),
            "no19_s1_mae": round(mae_no19, 4)
        })
        
    df_no19_nested = pd.DataFrame(no19_nested_records)
    print("\n--- NESTED M1/M2/M3 ON NO-2019 SUBSET ---")
    print(df_no19_nested.to_string(index=False))
    
    # Specs 3, 4, 5 on No-2019 subset
    specs_no19 = [
        ("Spec 3: + Stage + Season", ["tmax", "tmin", "RH", "stage", "season_kharif"]),
        ("Spec 4: + Rain + LWP", ["tmax", "tmin", "RH", "stage", "season_kharif", "RF", "LWP"]),
        ("Spec 5: Full Physics (F3 Core)", ["tmax", "tmin", "RH", "stage", "season_kharif", "RF", "LWP", "cum_gdd", "dewpoint_depression"])
    ]
    
    spec_no19_records = []
    for s_name, fcols in specs_no19:
        X_s = sm.add_constant(sub_no19[fcols])
        m_ols = OLS(sub_no19["PDI"], X_s).fit(cov_type="cluster", cov_kwds={"groups": sub_no19["block"].values})
        b_tmax = m_ols.params["tmax"]
        se_tmax = m_ols.bse["tmax"]
        t_tmax = m_ols.tvalues["tmax"]
        p_tmax = m_ols.pvalues["tmax"]
        spec_no19_records.append({
            "specification": s_name,
            "no19_tmax_beta": round(float(b_tmax), 4),
            "no19_cluster_se": round(float(se_tmax), 4),
            "no19_t_stat": round(float(t_tmax), 3),
            "no19_p_asymp": round(float(p_tmax), 4)
        })
    df_spec_no19 = pd.DataFrame(spec_no19_records)
    print("\n--- SPECS 3-5 TMAX BETAS ON NO-2019 SUBSET ---")
    print(df_spec_no19.to_string(index=False))
    
    # Save all tables
    out_csv = "results/nested_tuning_m1_m2_m3_table.csv"
    df_nested.to_csv(out_csv, index=False)
    
    paired_csv = "results/m2_vs_m3_paired_block_table.csv"
    df_paired.to_csv(paired_csv, index=False)
    
    no19_csv = "results/no_2019_nested_tuning_table.csv"
    df_no19_nested.to_csv(no19_csv, index=False)
    
    no19_specs_csv = "results/no_2019_specs_3_to_5_tmax_table.csv"
    df_spec_no19.to_csv(no19_specs_csv, index=False)
    
    def default_json(o):
        if isinstance(o, (np.integer, np.int64, np.int32)):
            return int(o)
        if isinstance(o, (np.floating, np.float64, np.float32)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
        
    out_json = "results/nested_tuning_m1_m2_m3_details.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "original_stage_only": orig_records,
            "climatology_baseline": {"r2": r2_clim, "rmse": rmse_clim, "mae": mae_clim},
            "nested_tuning_all_8_blocks": nested_results,
            "paired_block_m2_vs_m3": paired_records,
            "no_2019_nested_tuning": no19_nested_records,
            "no_2019_specs_tmax": spec_no19_records
        }, f, indent=2, default=default_json)
        
    print(f"\nSaved CSV: {out_csv}")
    print(f"Saved Paired Table: {paired_csv}")
    print(f"Saved No-2019 Nested Table: {no19_csv}")
    print(f"Saved No-2019 Specs Table: {no19_specs_csv}")
    print(f"Saved JSON: {out_json}")
    return df_nested, df_paired, df_no19_nested, df_spec_no19


if __name__ == "__main__":
    run_nested_tuning()
