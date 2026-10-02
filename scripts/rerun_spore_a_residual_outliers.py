"""
Rerun Residual Model for Spore Share A With and Without WS/PET Outlier Rows.
Task 5:
  1. Identify and list rows where WS > 10 or PET > 10 or PET == 0 in data/raw/rbsd.csv (first 144 rows).
  2. Rerun Spore A residual model (Stage+Season residual ~ Weather) under S1 CV:
     - With all 144 rows
     - Without outlier rows (138 rows)
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from scipy import stats

def run_spore_a_residual_analysis():
    print("=" * 80)
    print("1. LISTING ROWS WHERE WS > 10 OR PET > 10 OR PET == 0 IN rbsd.csv")
    print("=" * 80)
    
    df_raw = pd.read_csv("data/raw/rbsd.csv").iloc[:144].copy()
    
    # Identify outlier condition
    outlier_mask = (df_raw["WS"] > 10) | (df_raw["PET"] > 10) | (df_raw["PET"] == 0)
    outlier_df = df_raw[outlier_mask].copy()
    
    print(f"Total rows matching condition: {len(outlier_df)} out of 144 rows.\n")
    cols_to_show = ["tmax", "tmin", "RH", "RF", "PET", "WS", "A", "PDI"]
    print("Index | Row# | " + " | ".join(f"{c:>6}" for c in cols_to_show) + " | Reason")
    print("-" * 80)
    for idx, row in outlier_df.iterrows():
        reasons = []
        if row["WS"] > 10:
            reasons.append(f"WS={row['WS']:.1f}>10")
        if row["PET"] > 10:
            reasons.append(f"PET={row['PET']:.1f}>10")
        if row["PET"] == 0:
            reasons.append("PET==0")
        reason_str = ", ".join(reasons)
        vals_str = " | ".join(f"{row[c]:6.2f}" if isinstance(row[c], float) else f"{row[c]:>6}" for c in cols_to_show)
        print(f"{idx:>5} | {idx+1:>4} | {vals_str} | {reason_str}")
        
    print("\n" + "=" * 80)
    print("2. RERUN SPORE A RESIDUAL MODEL WITH AND WITHOUT OUTLIER ROWS (UNDER S1 CV)")
    print("=" * 80)
    
    df_f3 = pd.read_csv("data/processed/features_F3.csv")
    df_compact = pd.read_csv("data/processed/features_F3_compact.csv")
    
    meta_cols = ["block", "year", "season", "week_in_season", "A", "PDI"]
    compact_feats = [c for c in df_compact.columns if c not in meta_cols]
    weather_compact = [c for c in compact_feats if c not in ["stage", "season_kharif", "cum_gdd"]]
    
    weather_specs = [
        ("Weather Baseline (tmax, tmin, RH)", ["tmax", "tmin", "RH"]),
        ("Weather Extended (tmax, tmin, RH, RF, PET, WS)", ["tmax", "tmin", "RH", "RF", "PET", "WS"]),
        ("Weather + Moisture Proxies (tmax, tmin, RH, RF, LWP, dewpoint_depression)", 
         ["tmax", "tmin", "RH", "RF", "LWP", "dewpoint_depression"]),
        ("Weather + Moisture + Lags (Compact Weather)", weather_compact)
    ]
    
    def evaluate_spore_a_residuals(df_subset, label):
        y = df_subset["A"].values
        groups = df_subset["block"].values
        unique_groups = np.unique(groups)
        
        # Step 1: Fit M2 (Stage + Season) under S1 CV
        y_pred_m2 = np.zeros(len(y))
        for g in unique_groups:
            te = groups == g
            tr = groups != g
            X_tr = df_subset.loc[tr, ["stage", "season_kharif"]].values
            y_tr = y[tr]
            X_te = df_subset.loc[te, ["stage", "season_kharif"]].values
            
            reg = Ridge(alpha=1.0)
            reg.fit(X_tr, y_tr)
            y_pred_m2[te] = reg.predict(X_te)
            
        r2_m2 = float(r2_score(y, y_pred_m2))
        rmse_m2 = float(np.sqrt(mean_squared_error(y, y_pred_m2)))
        e_obs = y - y_pred_m2
        
        results = []
        for wname, wfeats in weather_specs:
            e_pred = np.zeros(len(e_obs))
            for g in unique_groups:
                te = groups == g
                tr = groups != g
                X_tr = df_subset.loc[tr, wfeats].values
                e_tr = e_obs[tr]
                X_te = df_subset.loc[te, wfeats].values
                
                reg = Ridge(alpha=1.0)
                reg.fit(X_tr, e_tr)
                e_pred[te] = reg.predict(X_te)
                
            r2_res = float(r2_score(e_obs, e_pred))
            rmse_res = float(np.sqrt(mean_squared_error(e_obs, e_pred)))
            r, _ = stats.pearsonr(e_obs, e_pred)
            
            results.append({
                "dataset": label,
                "weather_specification": wname,
                "n_feats": len(wfeats),
                "m2_r2": round(r2_m2, 4),
                "m2_rmse": round(rmse_m2, 4),
                "residual_r2": round(r2_res, 4),
                "residual_rmse": round(rmse_res, 4),
                "pearson_r": round(float(r), 4)
            })
        return pd.DataFrame(results)
    
    # 1. Full dataset (N = 144)
    df_res_full = evaluate_spore_a_residuals(df_f3, "Full (N=144)")
    
    # 2. Outliers removed (N = 138)
    clean_idx = ~outlier_mask
    df_clean = df_f3[clean_idx].copy().reset_index(drop=True)
    df_res_clean = evaluate_spore_a_residuals(df_clean, "Clean (N=138)")
    
    # Side-by-side comparison
    df_compare = pd.concat([df_res_full, df_res_clean], ignore_index=True)
    print("\n--- SPORE SHARE A RESIDUAL MODEL COMPARISON ---")
    print(df_compare[["dataset", "weather_specification", "residual_r2", "residual_rmse", "pearson_r"]].to_string(index=False))
    
    # Save comparison to results
    df_compare.to_csv("results/spore_a_residual_outliers_comparison.csv", index=False)
    print("\nSaved comparison to: results/spore_a_residual_outliers_comparison.csv")

if __name__ == "__main__":
    run_spore_a_residual_analysis()
