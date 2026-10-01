"""
Within-Block Detrended PDI Skill and 500-Rep Block Bootstrap for Leakage Gap
Part A: Within-block detrended PDI skill under S1 CV.
Part B: 500 block-bootstrap resamples evaluating S0 RMSE, S1 RMSE, and Leakage Gap (F2 XGBoost).
"""

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, LeaveOneGroupOut
from scipy import stats
import xgboost as xgb

def run_detrended_and_bootstrap(random_state: int = 42):
    print("=" * 70)
    print("RUNNING WITHIN-BLOCK DETRENDED PDI SKILL & 500-REP BLOCK BOOTSTRAP")
    print("=" * 70)
    
    np.random.seed(random_state)
    df_f3 = pd.read_csv("data/processed/features_F3.csv")
    df_f2 = pd.read_csv("data/processed/features_F2.csv")
    
    # -------------------------------------------------------------
    # PART A: WITHIN-BLOCK DETRENDED PDI SKILL UNDER S1
    # -------------------------------------------------------------
    df_detrend = df_f3.copy()
    df_detrend["pdi_stage_trend"] = 0.0
    for b in df_detrend["block"].unique():
        idx = df_detrend["block"] == b
        p = np.polyfit(df_detrend.loc[idx, "stage"], df_detrend.loc[idx, "PDI"], deg=1)
        df_detrend.loc[idx, "pdi_stage_trend"] = np.polyval(p, df_detrend.loc[idx, "stage"])
        
    df_detrend["pdi_residual"] = df_detrend["PDI"] - df_detrend["pdi_stage_trend"]
    
    specs = [
        ("F1 Weather (tmax, tmin, RH)", ["tmax", "tmin", "RH"]),
        ("F3 Weather (tmax, tmin, RH, RF, LWP, Tdew_dep)", ["tmax", "tmin", "RH", "RF", "LWP", "dewpoint_depression"])
    ]
    
    detrended_results = []
    groups = df_detrend["block"].values
    unique_groups = np.unique(groups)
    
    for sname, feats in specs:
        y_obs = df_detrend["pdi_residual"].values
        y_pred = np.zeros(len(y_obs))
        
        for g in unique_groups:
            tr = groups != g
            te = groups == g
            X_tr = df_detrend.loc[tr, feats].values
            y_tr = y_obs[tr]
            X_te = df_detrend.loc[te, feats].values
            
            reg = Ridge(alpha=1.0)
            reg.fit(X_tr, y_tr)
            y_pred[te] = reg.predict(X_te)
            
        r2 = float(r2_score(y_obs, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_obs, y_pred)))
        r, _ = stats.pearsonr(y_obs, y_pred)
        
        detrended_results.append({
            "features": sname,
            "n_features": len(feats),
            "r2": r2,
            "rmse": rmse,
            "pearson_r": float(r)
        })
        
    print("\n--- PART A: WITHIN-BLOCK DETRENDED PDI SKILL ---")
    print(json.dumps(detrended_results, indent=2))
    
    # -------------------------------------------------------------
    # PART B: 500 BLOCK BOOTSTRAP REPS FOR LEAKAGE GAP
    # Evaluates XGBoost on F2 (9 features: weather + stage + season + GDD)
    # -------------------------------------------------------------
    print("\n--- PART B: RUNNING 500 BLOCK BOOTSTRAP REPS (XGBoost on F2) ---")
    f2_cols = ["tmax", "tmin", "RH", "week_after_transplant", "season_length", "stage", "season_kharif", "gdd", "cum_gdd"]
    
    X = df_f2[f2_cols].values
    y = df_f2["PDI"].values
    
    # 1. Precompute S1 (Out-of-Block) predictions
    y_pred_s1 = np.zeros(len(y))
    logo = LeaveOneGroupOut()
    for tr, te in logo.split(X, y, groups=groups):
        m = xgb.XGBRegressor(max_depth=3, n_estimators=100, learning_rate=0.05, min_child_weight=3, random_state=42, verbosity=0, n_jobs=1)
        m.fit(X[tr], y[tr])
        y_pred_s1[te] = m.predict(X[te])
        
    # 2. Precompute S0 (Random 5-fold) predictions
    y_pred_s0 = np.zeros(len(y))
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for tr, te in kf.split(X):
        m = xgb.XGBRegressor(max_depth=3, n_estimators=100, learning_rate=0.05, min_child_weight=3, random_state=42, verbosity=0, n_jobs=1)
        m.fit(X[tr], y[tr])
        y_pred_s0[te] = m.predict(X[te])
        
    # 3. 500 Block-Bootstrap iterations on paired predictions
    B = 500
    s0_rmses = np.zeros(B)
    s1_rmses = np.zeros(B)
    delta_r2s = np.zeros(B)
    delta_rmses = np.zeros(B)
    
    for b in range(B):
        # Sample clusters with replacement
        boot_blocks = np.random.choice(unique_groups, size=len(unique_groups), replace=True)
        boot_indices = np.concatenate([np.where(groups == bg)[0] for bg in boot_blocks])
        
        y_b = y[boot_indices]
        p_s0_b = y_pred_s0[boot_indices]
        p_s1_b = y_pred_s1[boot_indices]
        
        r2_0 = r2_score(y_b, p_s0_b)
        rmse_0 = np.sqrt(mean_squared_error(y_b, p_s0_b))
        
        r2_1 = r2_score(y_b, p_s1_b)
        rmse_1 = np.sqrt(mean_squared_error(y_b, p_s1_b))
        
        s0_rmses[b] = rmse_0
        s1_rmses[b] = rmse_1
        delta_r2s[b] = r2_0 - r2_1
        delta_rmses[b] = rmse_1 - rmse_0
        
    bootstrap_results = {
        "bootstrap_reps": B,
        "model": "XGBoost",
        "feature_set": "F2 (+ Phenology, 9 features)",
        "s0_rmse_mean": float(np.mean(s0_rmses)),
        "s0_rmse_ci_95": [float(np.percentile(s0_rmses, 2.5)), float(np.percentile(s0_rmses, 97.5))],
        "s1_rmse_mean": float(np.mean(s1_rmses)),
        "s1_rmse_ci_95": [float(np.percentile(s1_rmses, 2.5)), float(np.percentile(s1_rmses, 97.5))],
        "leakage_gap_delta_r2_mean": float(np.mean(delta_r2s)),
        "leakage_gap_delta_r2_ci_95": [float(np.percentile(delta_r2s, 2.5)), float(np.percentile(delta_r2s, 97.5))],
        "leakage_gap_delta_rmse_mean": float(np.mean(delta_rmses)),
        "leakage_gap_delta_rmse_ci_95": [float(np.percentile(delta_rmses, 2.5)), float(np.percentile(delta_rmses, 97.5))]
    }
    
    print("\n--- BOOTSTRAP RESULTS ---")
    print(json.dumps(bootstrap_results, indent=2))
    
    output_data = {
        "detrended_pdi": detrended_results,
        "bootstrap_500": bootstrap_results
    }
    
    with open("results/detrended_and_bootstrap_500_summary.json", "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)
        
    print("\nSaved to: results/detrended_and_bootstrap_500_summary.json")
    return output_data

if __name__ == "__main__":
    run_detrended_and_bootstrap()
