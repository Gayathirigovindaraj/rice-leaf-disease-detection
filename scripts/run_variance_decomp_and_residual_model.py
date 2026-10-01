"""
Nested Variance Decomposition and Residual Models under S1 (Leave-One-Season-Out)
Covers:
  1. Nested Variance Decomposition for PDI (M0 - M7)
  2. Nested Variance Decomposition for Spore Share A (M0 - M7)
  3. Residual Model for PDI (Stage+Season Residual ~ Weather Specs)
  4. Residual Model for Spore Share A (Stage+Season Residual ~ Weather Specs)
  5. Weekly Increment Model (Delta PDI ~ Lagged Weather) under S1
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from scipy import stats
import xgboost as xgb

def run_variance_decomp_and_residuals():
    print("=" * 70)
    print("NESTED VARIANCE DECOMPOSITION & RESIDUAL MODELS (PDI & SPORE SHARE A)")
    print("=" * 70)
    
    df_f3 = pd.read_csv("data/processed/features_F3.csv")
    df_compact = pd.read_csv("data/processed/features_F3_compact.csv")
    
    groups = df_f3["block"].values
    unique_groups = np.unique(groups)
    
    meta_cols = ["block", "year", "season", "week_in_season", "A", "PDI"]
    all_f3_feats = [c for c in df_f3.columns if c not in meta_cols]
    compact_feats = [c for c in df_compact.columns if c not in meta_cols]
    
    # -------------------------------------------------------------
    # 1. NESTED MODEL SPECIFICATIONS (M0 - M7)
    # -------------------------------------------------------------
    nested_specs = [
        ("M0: Intercept Null", []),
        ("M1: Stage Only", ["stage"]),
        ("M2: Stage + Season", ["stage", "season_kharif"]),
        ("M3: Stage + Season + Base Weather (F1)", ["stage", "season_kharif", "tmax", "tmin", "RH"]),
        ("M4: Stage + Season + Weather + GDD (F2)", ["stage", "season_kharif", "tmax", "tmin", "RH", "gdd", "cum_gdd"]),
        ("M5: Stage + Season + Extended Weather + LWP (F3 Core)", ["stage", "season_kharif", "tmax", "tmin", "RH", "cum_gdd", "RF", "LWP"]),
        ("M6: Full F3 Compact (17 feats)", compact_feats),
        ("M7: Full F3 (46 feats)", all_f3_feats),
    ]
    
    for target in ["PDI", "A"]:
        print(f"\n=== PART 1: NESTED VARIANCE DECOMPOSITION UNDER S1 ({target}) ===")
        y = df_f3[target].values
        tot_var = float(np.var(y))
        
        records = []
        prev_r2 = 0.0
        
        # Track predictions for M2 (Stage + Season)
        y_pred_m2 = np.zeros(len(y))
        
        for mname, feats in nested_specs:
            y_pred = np.zeros(len(y))
            
            if len(feats) == 0:
                # M0: Intercept Null (training mean)
                for g in unique_groups:
                    te = groups == g
                    tr = groups != g
                    y_pred[te] = np.mean(y[tr])
            else:
                # Fit Ridge / XGBoost depending on spec (using Ridge for standard linear decomposition)
                # To match benchmark M6/M7, we use Ridge for linear specs and benchmark tree/regularized model
                # Ridge regression provides consistent linear nested decomposition
                for g in unique_groups:
                    te = groups == g
                    tr = groups != g
                    X_tr = df_f3.loc[tr, feats].values
                    y_tr = y[tr]
                    X_te = df_f3.loc[te, feats].values
                    
                    reg = Ridge(alpha=1.0)
                    reg.fit(X_tr, y_tr)
                    y_pred[te] = reg.predict(X_te)
                    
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
            
        df_nested = pd.DataFrame(records)
        print(df_nested.to_string(index=False))
        
        resid_m2 = y - y_pred_m2
        resid_var = float(np.var(resid_m2))
        pct_explained = float((tot_var - resid_var) / tot_var * 100.0)
        print(f"\nTotal {target} Variance: {tot_var:.3f}")
        print(f"Residual Variance after Stage+Season: {resid_var:.3f} (explains {pct_explained:.1f}% of total variance)")
        
        if target == "PDI":
            df_nested.to_csv("results/variance_decomposition_nested_s1.csv", index=False)
        else:
            df_nested.to_csv("results/variance_decomposition_spore_A_nested_s1.csv", index=False)
            
        # ---------------------------------------------------------
        # PART 2: RESIDUAL MODEL (STAGE+SEASON RESIDUAL ~ WEATHER)
        # ---------------------------------------------------------
        print(f"\n=== PART 2: RESIDUAL MODEL OF {target} (STAGE+SEASON RESIDUAL ~ WEATHER) UNDER S1 ===")
        weather_specs = [
            ("Weather Baseline (tmax, tmin, RH)", ["tmax", "tmin", "RH"]),
            ("Weather Extended (tmax, tmin, RH, RF, PET, WS)", ["tmax", "tmin", "RH", "RF", "PET", "WS"]),
            ("Weather + Moisture Proxies (tmax, tmin, RH, RF, LWP, dewpoint_depression)", 
             ["tmax", "tmin", "RH", "RF", "LWP", "dewpoint_depression"]),
            ("Weather + Moisture + Lags (Compact Weather)", 
             [c for c in compact_feats if c not in ["stage", "season_kharif", "cum_gdd"]])
        ]
        
        resid_records = []
        for wname, wfeats in weather_specs:
            e_obs = resid_m2
            e_pred = np.zeros(len(e_obs))
            
            for g in unique_groups:
                te = groups == g
                tr = groups != g
                X_tr = df_f3.loc[tr, wfeats].values
                e_tr = e_obs[tr]
                X_te = df_f3.loc[te, wfeats].values
                
                reg = Ridge(alpha=1.0)
                reg.fit(X_tr, e_tr)
                e_pred[te] = reg.predict(X_te)
                
            r2_res = float(r2_score(e_obs, e_pred))
            rmse_res = float(np.sqrt(mean_squared_error(e_obs, e_pred)))
            r, _ = stats.pearsonr(e_obs, e_pred)
            
            resid_records.append({
                "weather_specification": wname,
                "n_weather_features": len(wfeats),
                "residual_r2_s1": round(r2_res, 4),
                "residual_rmse_s1": round(rmse_res, 4),
                "pearson_r": round(float(r), 3)
            })
            
        df_resid = pd.DataFrame(resid_records)
        print(df_resid.to_string(index=False))
        if target == "PDI":
            df_resid.to_csv("results/residual_pdi_weather_model_s1.csv", index=False)
        else:
            df_resid.to_csv("results/residual_spore_A_weather_model_s1.csv", index=False)

    # -------------------------------------------------------------
    # PART 3: WEEKLY INCREMENTS (DELTA PDI) MODEL WITH LAGGED WEATHER
    # -------------------------------------------------------------
    print("\n" + "=" * 70)
    print("PART 3: WEEKLY INCREMENTS (DELTA PDI = PDI_t - PDI_{t-1}) WITH LAGGED WEATHER")
    print("=" * 70)
    
    # Compute weekly delta PDI and align with lagged weather within each block
    delta_rows = []
    for b in unique_groups:
        sub = df_f3[df_f3["block"] == b].copy().reset_index(drop=True)
        for t in range(1, len(sub)):
            delta_pdi = sub.loc[t, "PDI"] - sub.loc[t - 1, "PDI"]
            delta_rows.append({
                "block": b,
                "week": t + 1,
                "delta_PDI": delta_pdi,
                "PDI_prev": sub.loc[t - 1, "PDI"],
                "stage": sub.loc[t, "stage"],
                "season_kharif": sub.loc[t, "season_kharif"],
                # Lagged weather (week t-1)
                "tmax_lag1": sub.loc[t - 1, "tmax"],
                "tmin_lag1": sub.loc[t - 1, "tmin"],
                "RH_lag1": sub.loc[t - 1, "RH"],
                "RF_lag1": sub.loc[t - 1, "RF"],
                "LWP_lag1": sub.loc[t - 1, "LWP"],
                "dewpoint_dep_lag1": sub.loc[t - 1, "dewpoint_depression"],
                # Current weather (week t)
                "tmax": sub.loc[t, "tmax"],
                "tmin": sub.loc[t, "tmin"],
                "RH": sub.loc[t, "RH"],
                "RF": sub.loc[t, "RF"],
                "LWP": sub.loc[t, "LWP"]
            })
            
    df_delta = pd.DataFrame(delta_rows)
    print(f"Total delta PDI weekly transitions: N = {len(df_delta)} across 8 blocks.")
    print(f"Mean delta PDI per week: {df_delta['delta_PDI'].mean():.2f}% (std: {df_delta['delta_PDI'].std():.2f}%, min: {df_delta['delta_PDI'].min():.2f}%, max: {df_delta['delta_PDI'].max():.2f}%)")
    
    delta_specs = [
        ("Spec 1: Lagged Weather Baseline", ["tmax_lag1", "tmin_lag1", "RH_lag1"]),
        ("Spec 2: Lagged Weather Extended (Rain + Proxies)", 
         ["tmax_lag1", "tmin_lag1", "RH_lag1", "RF_lag1", "LWP_lag1", "dewpoint_dep_lag1"]),
        ("Spec 3: Lagged Weather + Crop Stage", 
         ["tmax_lag1", "tmin_lag1", "RH_lag1", "RF_lag1", "LWP_lag1", "dewpoint_dep_lag1", "stage"]),
        ("Spec 4: Lagged Weather + Stage + Previous PDI (Autoregressive Inoculum)", 
         ["tmax_lag1", "tmin_lag1", "RH_lag1", "RF_lag1", "LWP_lag1", "stage", "PDI_prev"]),
        ("Spec 5: Lagged + Contemporaneous Weather + Stage + Previous PDI",
         ["tmax_lag1", "tmin_lag1", "RH_lag1", "RF_lag1", "LWP_lag1", "tmax", "tmin", "RH", "RF", "LWP", "stage", "PDI_prev"])
    ]
    
    delta_groups = df_delta["block"].values
    y_delta = df_delta["delta_PDI"].values
    
    delta_records = []
    for sname, dfeats in delta_specs:
        y_pred_delta = np.zeros(len(y_delta))
        
        for g in unique_groups:
            te = delta_groups == g
            tr = delta_groups != g
            X_tr = df_delta.loc[tr, dfeats].values
            y_tr = y_delta[tr]
            X_te = df_delta.loc[te, dfeats].values
            
            reg = Ridge(alpha=1.0)
            reg.fit(X_tr, y_tr)
            y_pred_delta[te] = reg.predict(X_te)
            
        r2 = float(r2_score(y_delta, y_pred_delta))
        rmse = float(np.sqrt(mean_squared_error(y_delta, y_pred_delta)))
        r, _ = stats.pearsonr(y_delta, y_pred_delta)
        
        delta_records.append({
            "model_specification": sname,
            "n_predictors": len(dfeats),
            "s1_r2": round(r2, 4),
            "s1_rmse": round(rmse, 4),
            "pearson_r": round(float(r), 3)
        })
        
    df_delta_out = pd.DataFrame(delta_records)
    print("\n--- RESULTS: WEEKLY DELTA PDI INCREMENT MODELS UNDER S1 ---")
    print(df_delta_out.to_string(index=False))
    df_delta_out.to_csv("results/weekly_delta_pdi_lagged_weather_model_s1.csv", index=False)
    print("\nSaved to: results/weekly_delta_pdi_lagged_weather_model_s1.csv")

if __name__ == "__main__":
    run_variance_decomp_and_residuals()
