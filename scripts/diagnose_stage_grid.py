"""
Diagnostic Investigation of M-level Feature Columns and Stage-Only Hyperparameter Grid
1. Prints exact feature columns for M0 - M7.
2. Runs a systematic hyperparameter grid on M1 (Stage only) and M2 (Stage + Season)
   under Leave-One-Season-Out (S1 LOGO CV) on PDI.
3. Tests whether any stage/phenology configuration produces R2 ~ 0.7186, RMSE ~ 7.340
   and compares against F2 XGB (R2 0.7187, RMSE 7.339).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.linear_model import Ridge, LinearRegression
import xgboost as xgb

def run_diagnosis():
    df_f3 = pd.read_csv("data/processed/features_F3.csv")
    df_c = pd.read_csv("data/processed/features_F3_compact.csv")
    df_f2 = pd.read_csv("data/processed/features_F2.csv")
    
    groups = df_f3["block"].values
    unique_groups = np.unique(groups)
    y = df_f3["PDI"].values
    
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
    
    print("=" * 80)
    print("EXACT FEATURE COLUMNS FOR EVERY M-LEVEL SPECIFICATION")
    print("=" * 80)
    for mname, feats in nested_specs:
        print(f"\n{mname} (p = {len(feats)}):")
        print(f"  {feats}")
        
    print("\n" + "=" * 80)
    print("SYSTEMATIC HYPERPARAMETER GRID FOR M1 (STAGE ONLY) & M2 (STAGE + SEASON)")
    print("=" * 80)
    
    grid = [
        {"max_depth": 1, "learning_rate": 0.05, "n_estimators": 100, "min_child_weight": 3},
        {"max_depth": 2, "learning_rate": 0.05, "n_estimators": 100, "min_child_weight": 3},
        {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 100, "min_child_weight": 3},
        {"max_depth": 3, "learning_rate": 0.10, "n_estimators": 100, "min_child_weight": 3},
        {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 50,  "min_child_weight": 3},
        {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 200, "min_child_weight": 3},
        {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 100, "min_child_weight": 1},
        {"max_depth": 4, "learning_rate": 0.10, "n_estimators": 100, "min_child_weight": 1},
        {"max_depth": 6, "learning_rate": 0.10, "n_estimators": 100, "min_child_weight": 1},
    ]
    
    records = []
    
    # Also evaluate Linear/Ridge for reference
    for model_type, feats, name in [("Ridge (alpha=1.0)", ["stage"], "M1: Stage Only"),
                                    ("Ridge (alpha=1.0)", ["stage", "season_kharif"], "M2: Stage + Season"),
                                    ("OLS Linear", ["stage"], "M1: Stage Only"),
                                    ("OLS Linear", ["stage", "season_kharif"], "M2: Stage + Season")]:
        y_pred = np.zeros(len(y))
        for g in unique_groups:
            tr = groups != g
            te = groups == g
            if "Ridge" in model_type:
                reg = Ridge(alpha=1.0).fit(df_f3.loc[tr, feats].values, y[tr])
            else:
                reg = LinearRegression().fit(df_f3.loc[tr, feats].values, y[tr])
            y_pred[te] = reg.predict(df_f3.loc[te, feats].values)
            
        r2 = float(r2_score(y, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y, y_pred)))
        records.append({
            "model_type": model_type,
            "spec": name,
            "max_depth": "N/A",
            "lr": "N/A",
            "n_est": "N/A",
            "mcw": "N/A",
            "s1_r2": round(r2, 4),
            "s1_rmse": round(rmse, 4)
        })
        
    for p in grid:
        for feats, spec_name in [(["stage"], "M1: Stage Only"), (["stage", "season_kharif"], "M2: Stage + Season")]:
            y_pred = np.zeros(len(y))
            X = df_f3[feats].values
            for g in unique_groups:
                tr = groups != g
                te = groups == g
                m = xgb.XGBRegressor(
                    max_depth=p["max_depth"],
                    learning_rate=p["learning_rate"],
                    n_estimators=p["n_estimators"],
                    min_child_weight=p["min_child_weight"],
                    random_state=42,
                    verbosity=0,
                    n_jobs=1
                )
                m.fit(X[tr], y[tr])
                y_pred[te] = m.predict(X[te])
                
            r2 = float(r2_score(y, y_pred))
            rmse = float(np.sqrt(mean_squared_error(y, y_pred)))
            records.append({
                "model_type": "XGBRegressor",
                "spec": spec_name,
                "max_depth": p["max_depth"],
                "lr": p["learning_rate"],
                "n_est": p["n_estimators"],
                "mcw": p["min_child_weight"],
                "s1_r2": round(r2, 4),
                "s1_rmse": round(rmse, 4)
            })
            
    df_grid = pd.DataFrame(records)
    print(df_grid.to_string(index=False))
    
    # Now check what happens if "stage only" was actually "phenology only" (stage + week + season_length)
    print("\n" + "=" * 80)
    print("TESTING PHENOLOGY COMBINATIONS (Could earlier 'stage only' have included other phenology?)")
    print("=" * 80)
    pheno_combos = [
        ("stage alone", ["stage"]),
        ("stage + week_in_season", ["stage", "week_in_season"]),
        ("stage + season_length", ["stage", "season_length"]),
        ("stage + week + season_length", ["stage", "week_after_transplant", "season_length"]),
        ("F2 Phenology (stage, week, season_len, season_kharif, gdd, cum_gdd)", 
         ["stage", "week_after_transplant", "season_length", "season_kharif", "gdd", "cum_gdd"]),
        ("F2 All (weather + phenology, 9 feats)", 
         ["tmax", "tmin", "RH", "week_after_transplant", "season_length", "stage", "season_kharif", "gdd", "cum_gdd"])
    ]
    
    pheno_records = []
    for pname, pfeats in pheno_combos:
        y_pred = np.zeros(len(y))
        X = df_f2[pfeats].values if all(c in df_f2.columns for c in pfeats) else df_f3[pfeats].values
        for g in unique_groups:
            tr = groups != g
            te = groups == g
            m = xgb.XGBRegressor(max_depth=3, learning_rate=0.05, n_estimators=100, min_child_weight=3, random_state=42, verbosity=0, n_jobs=1)
            m.fit(X[tr], y[tr])
            y_pred[te] = m.predict(X[te])
        r2 = float(r2_score(y, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y, y_pred)))
        pheno_records.append({
            "feature_set": pname,
            "n_feats": len(pfeats),
            "s1_r2": round(r2, 4),
            "s1_rmse": round(rmse, 4)
        })
    df_pheno = pd.DataFrame(pheno_records)
    print(df_pheno.to_string(index=False))
    
    df_grid.to_csv("results/stage_hyperparameter_grid_diagnosis.csv", index=False)
    df_pheno.to_csv("results/phenology_feature_diagnosis.csv", index=False)

if __name__ == "__main__":
    run_diagnosis()
