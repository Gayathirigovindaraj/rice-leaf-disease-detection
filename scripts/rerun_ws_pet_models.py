"""
Rerun Models and Feature Sets Including WS and PET With and Without Outlier Rows.
Task 1:
  1. Identify all models/feature sets including WS or PET.
  2. Set rows 59, 60, 91, 94, 96, 97 to missing in WS/PET (and drop from those models only).
  3. Report metrics with (N=144) and without (N=138).
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from scipy import stats
import xgboost as xgb

def main():
    print("=" * 80)
    print("ANALYSIS OF MODELS AND FEATURE SETS INCLUDING WS AND PET")
    print("=" * 80)
    
    df_raw = pd.read_csv("data/raw/rbsd.csv").iloc[:144].copy()
    df_f3 = pd.read_csv("data/processed/features_F3.csv")
    
    outlier_rows = [59, 60, 91, 94, 96, 97]
    print(f"Identified outlier rows in WS/PET: {outlier_rows}")
    
    meta_cols = ["block", "year", "season", "week_in_season", "A", "PDI"]
    all_f3_feats = [c for c in df_f3.columns if c not in meta_cols]
    
    # 1. Extended Weather Residual Models
    ext_weather_feats = ["tmax", "tmin", "RH", "RF", "PET", "WS"]
    
    print("\n--- PART A: EXTENDED WEATHER RESIDUAL MODEL (Ridge under S1 CV) ---")
    print(f"Features: {ext_weather_feats}")
    
    for target in ["PDI", "A"]:
        print(f"\nTarget: {target}")
        y_full = df_f3[target].values
        groups_full = df_f3["block"].values
        u_groups = np.unique(groups_full)
        
        # M2 (Stage + Season)
        y_pred_m2_full = np.zeros(len(y_full))
        for g in u_groups:
            te = groups_full == g
            tr = groups_full != g
            reg = Ridge(alpha=1.0)
            reg.fit(df_f3.loc[tr, ["stage", "season_kharif"]].values, y_full[tr])
            y_pred_m2_full[te] = reg.predict(df_f3.loc[te, ["stage", "season_kharif"]].values)
            
        e_full = y_full - y_pred_m2_full
        
        # Fit Weather Extended on residuals (Full N=144)
        e_pred_full = np.zeros(len(e_full))
        for g in u_groups:
            te = groups_full == g
            tr = groups_full != g
            reg = Ridge(alpha=1.0)
            reg.fit(df_f3.loc[tr, ext_weather_feats].values, e_full[tr])
            e_pred_full[te] = reg.predict(df_f3.loc[te, ext_weather_feats].values)
            
        r2_full = float(r2_score(e_full, e_pred_full))
        rmse_full = float(np.sqrt(mean_squared_error(e_full, e_pred_full)))
        r_full, _ = stats.pearsonr(e_full, e_pred_full)
        
        # Fit Weather Extended on residuals (Without outlier rows, N=138)
        clean_mask = ~df_f3.index.isin(outlier_rows)
        df_clean = df_f3[clean_mask].copy().reset_index(drop=True)
        y_clean = df_clean[target].values
        groups_clean = df_clean["block"].values
        u_groups_clean = np.unique(groups_clean)
        
        y_pred_m2_clean = np.zeros(len(y_clean))
        for g in u_groups_clean:
            te = groups_clean == g
            tr = groups_clean != g
            reg = Ridge(alpha=1.0)
            reg.fit(df_clean.loc[tr, ["stage", "season_kharif"]].values, y_clean[tr])
            y_pred_m2_clean[te] = reg.predict(df_clean.loc[te, ["stage", "season_kharif"]].values)
            
        e_clean = y_clean - y_pred_m2_clean
        
        e_pred_clean = np.zeros(len(e_clean))
        for g in u_groups_clean:
            te = groups_clean == g
            tr = groups_clean != g
            reg = Ridge(alpha=1.0)
            reg.fit(df_clean.loc[tr, ext_weather_feats].values, e_clean[tr])
            e_pred_clean[te] = reg.predict(df_clean.loc[te, ext_weather_feats].values)
            
        r2_clean = float(r2_score(e_clean, e_pred_clean))
        rmse_clean = float(np.sqrt(mean_squared_error(e_clean, e_pred_clean)))
        r_clean, _ = stats.pearsonr(e_clean, e_pred_clean)
        
        print(f"  Full (N=144):    Residual R2 = {r2_full:7.4f}, RMSE = {rmse_full:6.2f}, Pearson r = {r_full:7.4f}")
        print(f"  Clean (N=138):   Residual R2 = {r2_clean:7.4f}, RMSE = {rmse_clean:6.2f}, Pearson r = {r_clean:7.4f}")
        
    print("\n--- PART B: FULL F3 (46 FEATURES) UNDER S1 CV (Ridge, RF, XGB) ---")
    for target in ["PDI", "A"]:
        print(f"\nTarget: {target}")
        y_full = df_f3[target].values
        groups_full = df_f3["block"].values
        u_groups = np.unique(groups_full)
        
        clean_mask = ~df_f3.index.isin(outlier_rows)
        df_clean = df_f3[clean_mask].copy().reset_index(drop=True)
        y_clean = df_clean[target].values
        groups_clean = df_clean["block"].values
        u_groups_clean = np.unique(groups_clean)
        
        # 1. Ridge on F3 (46 feats)
        p_ridge_full = np.zeros(len(y_full))
        for g in u_groups:
            tr = groups_full != g
            te = groups_full == g
            m = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0, random_state=42))])
            m.fit(df_f3.loc[tr, all_f3_feats].values, y_full[tr])
            p_ridge_full[te] = m.predict(df_f3.loc[te, all_f3_feats].values)
            
        p_ridge_clean = np.zeros(len(y_clean))
        for g in u_groups_clean:
            tr = groups_clean != g
            te = groups_clean == g
            m = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0, random_state=42))])
            m.fit(df_clean.loc[tr, all_f3_feats].values, y_clean[tr])
            p_ridge_clean[te] = m.predict(df_clean.loc[te, all_f3_feats].values)
            
        print(f"  Ridge F3 (46 feats):")
        print(f"    Full (N=144):  R2 = {r2_score(y_full, p_ridge_full):.4f}, RMSE = {np.sqrt(mean_squared_error(y_full, p_ridge_full)):.2f}")
        print(f"    Clean (N=138): R2 = {r2_score(y_clean, p_ridge_clean):.4f}, RMSE = {np.sqrt(mean_squared_error(y_clean, p_ridge_clean)):.2f}")
        
        # 2. Random Forest on F3 (46 feats)
        p_rf_full = np.zeros(len(y_full))
        for g in u_groups:
            tr = groups_full != g
            te = groups_full == g
            m = RandomForestRegressor(n_estimators=100, max_depth=5, min_samples_leaf=3, random_state=42, n_jobs=1)
            m.fit(df_f3.loc[tr, all_f3_feats].values, y_full[tr])
            p_rf_full[te] = m.predict(df_f3.loc[te, all_f3_feats].values)
            
        p_rf_clean = np.zeros(len(y_clean))
        for g in u_groups_clean:
            tr = groups_clean != g
            te = groups_clean == g
            m = RandomForestRegressor(n_estimators=100, max_depth=5, min_samples_leaf=3, random_state=42, n_jobs=1)
            m.fit(df_clean.loc[tr, all_f3_feats].values, y_clean[tr])
            p_rf_clean[te] = m.predict(df_clean.loc[te, all_f3_feats].values)
            
        print(f"  Random Forest F3 (46 feats):")
        print(f"    Full (N=144):  R2 = {r2_score(y_full, p_rf_full):.4f}, RMSE = {np.sqrt(mean_squared_error(y_full, p_rf_full)):.2f}")
        print(f"    Clean (N=138): R2 = {r2_score(y_clean, p_rf_clean):.4f}, RMSE = {np.sqrt(mean_squared_error(y_clean, p_rf_clean)):.2f}")

        # 3. XGBoost on F3 (46 feats)
        p_xgb_full = np.zeros(len(y_full))
        for g in u_groups:
            tr = groups_full != g
            te = groups_full == g
            m = xgb.XGBRegressor(max_depth=3, n_estimators=100, learning_rate=0.05, min_child_weight=3, random_state=42, verbosity=0, n_jobs=1)
            m.fit(df_f3.loc[tr, all_f3_feats].values, y_full[tr])
            p_xgb_full[te] = m.predict(df_f3.loc[te, all_f3_feats].values)
            
        p_xgb_clean = np.zeros(len(y_clean))
        for g in u_groups_clean:
            tr = groups_clean != g
            te = groups_clean == g
            m = xgb.XGBRegressor(max_depth=3, n_estimators=100, learning_rate=0.05, min_child_weight=3, random_state=42, verbosity=0, n_jobs=1)
            m.fit(df_clean.loc[tr, all_f3_feats].values, y_clean[tr])
            p_xgb_clean[te] = m.predict(df_clean.loc[te, all_f3_feats].values)
            
        print(f"  XGBoost F3 (46 feats):")
        print(f"    Full (N=144):  R2 = {r2_score(y_full, p_xgb_full):.4f}, RMSE = {np.sqrt(mean_squared_error(y_full, p_xgb_full)):.2f}")
        print(f"    Clean (N=138): R2 = {r2_score(y_clean, p_xgb_clean):.4f}, RMSE = {np.sqrt(mean_squared_error(y_clean, p_xgb_clean)):.2f}")

if __name__ == "__main__":
    main()
