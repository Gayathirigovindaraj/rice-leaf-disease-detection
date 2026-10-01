"""
Re-evaluates Three-Tier Leakage for LogisticGrowthODE using real src.models.LogisticGrowthODE
Tiers:
  - Tier 1: Raw 249 rows, 5-Fold Random CV
  - Tier 2: Clean 144 rows, 5-Fold Random CV (within-season/block leakage)
  - Tier 3: Clean 144 rows, Leave-One-Season-Out (8 blocks)
Reconciles with Phase 3 models_benchmark_table.csv.
"""

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.metrics import r2_score, mean_squared_error
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import LogisticGrowthODE

def run_ode_tiers():
    print("=" * 80)
    print("RERUNNING THREE-TIER LEAKAGE FOR MECHANISTIC-LITE LOGISTIC ODE")
    print("=" * 80)
    
    df_raw = pd.read_csv("data/raw/rbsd.csv")
    df_clean = df_raw.iloc[:144].copy()
    
    # In df_clean, assign block IDs
    block_map = []
    blocks_meta = [(0, 0, 21), (1, 22, 38), (2, 39, 56), (3, 57, 73),
                   (4, 74, 91), (5, 92, 108), (6, 109, 126), (7, 127, 143)]
    df_clean["block"] = 0
    for b, s, e in blocks_meta:
        df_clean.loc[s:e, "block"] = b
        
    # Tier 1: Raw 249 rows, 5-fold random CV
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_raw = df_raw["PDI"].values
    y_pred_t1 = np.zeros(len(y_raw))
    
    # We assign pseudo-blocks for raw df based on row index
    df_raw_b = df_raw.copy()
    df_raw_b["block"] = 0
    for b, s, e in blocks_meta:
        df_raw_b.loc[s:e, "block"] = b
    # For rows 144..248, assign block 2..7
    for b, s, e in [(2, 144, 161), (3, 162, 178), (4, 179, 196), (5, 197, 213), (6, 214, 231), (7, 232, 248)]:
        df_raw_b.loc[s:e, "block"] = b
        
    for tr, te in kf.split(df_raw_b):
        ode = LogisticGrowthODE()
        ode.fit(df_raw_b.iloc[tr], target_col="PDI")
        # Predict on te
        for b in df_raw_b.iloc[te]["block"].unique():
            idx = df_raw_b.iloc[te].index[df_raw_b.iloc[te]["block"] == b]
            grp = df_raw_b.loc[idx]
            sim = ode._sim_block(ode.params, grp["tmax"].values, grp["tmin"].values, grp["RH"].values, 
                                 grp["RF"].values if "RF" in grp.columns else np.zeros(len(grp)), 
                                 max(0.005, grp["PDI"].values[0] / 100.0)) * 100.0
            y_pred_t1[idx] = sim
            
    t1_r2 = float(r2_score(y_raw, y_pred_t1))
    t1_rmse = float(np.sqrt(mean_squared_error(y_raw, y_pred_t1)))
    
    # Tier 2: Clean 144 rows, 5-fold random CV
    y_clean = df_clean["PDI"].values
    y_pred_t2 = np.zeros(len(y_clean))
    for tr, te in kf.split(df_clean):
        ode = LogisticGrowthODE()
        ode.fit(df_clean.iloc[tr], target_col="PDI")
        for b in df_clean.iloc[te]["block"].unique():
            idx = df_clean.iloc[te].index[df_clean.iloc[te]["block"] == b]
            grp = df_clean.loc[idx]
            sim = ode._sim_block(ode.params, grp["tmax"].values, grp["tmin"].values, grp["RH"].values, 
                                 grp["RF"].values if "RF" in grp.columns else np.zeros(len(grp)), 
                                 max(0.005, grp["PDI"].values[0] / 100.0)) * 100.0
            y_pred_t2[idx] = sim
            
    t2_r2 = float(r2_score(y_clean, y_pred_t2))
    t2_rmse = float(np.sqrt(mean_squared_error(y_clean, y_pred_t2)))
    
    # Tier 3: Clean 144 rows, Leave-One-Season-Out (8 blocks)
    logo = LeaveOneGroupOut()
    y_pred_t3 = np.zeros(len(y_clean))
    for tr, te in logo.split(df_clean, groups=df_clean["block"]):
        ode = LogisticGrowthODE()
        ode.fit(df_clean.iloc[tr], target_col="PDI")
        grp = df_clean.iloc[te]
        sim = ode._sim_block(ode.params, grp["tmax"].values, grp["tmin"].values, grp["RH"].values, 
                             grp["RF"].values if "RF" in grp.columns else np.zeros(len(grp)), 
                             max(0.005, grp["PDI"].values[0] / 100.0)) * 100.0
        y_pred_t3[te] = sim
        
    t3_r2 = float(r2_score(y_clean, y_pred_t3))
    t3_rmse = float(np.sqrt(mean_squared_error(y_clean, y_pred_t3)))
    
    print(f"Tier 1 (Raw Random):   R2 = {t1_r2:.4f}, RMSE = {t1_rmse:.4f}")
    print(f"Tier 2 (Clean Random): R2 = {t2_r2:.4f}, RMSE = {t2_rmse:.4f}")
    print(f"Tier 3 (Clean LOGO):   R2 = {t3_r2:.4f}, RMSE = {t3_rmse:.4f}")
    print(f"Within-season/block leakage gap (Tier 2 - Tier 3): {t2_r2 - t3_r2:.4f}")
    print(f"Total compound leakage gap (Tier 1 - Tier 3):       {t1_r2 - t3_r2:.4f}")
    
    ode_results = {
        "target": "PDI",
        "model": "ode (MechanisticLiteODE)",
        "tier1_raw_r2": round(t1_r2, 4),
        "tier1_raw_rmse": round(t1_rmse, 4),
        "tier2_clean_r2": round(t2_r2, 4),
        "tier2_clean_rmse": round(t2_rmse, 4),
        "tier3_blocked_r2": round(t3_r2, 4),
        "tier3_blocked_rmse": round(t3_rmse, 4),
        "gap_within_season_leakage_r2": round(t2_r2 - t3_r2, 4),
        "gap_total_r2": round(t1_r2 - t3_r2, 4),
        "gap_total_rmse_penalty": round(t3_rmse - t1_rmse, 4)
    }
    
    with open("results/ode_three_tier_reconciled.json", "w", encoding="utf-8") as f:
        json.dump(ode_results, f, indent=2)
    print("\nSaved reconciled ODE results: results/ode_three_tier_reconciled.json")
    return ode_results

if __name__ == "__main__":
    run_ode_tiers()
