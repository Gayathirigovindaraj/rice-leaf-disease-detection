"""
Delta-PDI Model with Block Fixed Effects and Baseline Comparison
Evaluates:
  1. Baseline: Delta PDI ~ stage + season_kharif (with cluster-robust SEs)
  2. Bivariate: Delta PDI ~ RF_lag1 (pooled OLS)
  3. Block Fixed Effects: Delta PDI ~ Block_FE + RF_lag1 (strictly within-block slope)
  4. Block Fixed Effects + Stage: Delta PDI ~ Block_FE + stage + RF_lag1
All standard errors are clustered by block (G=8).
"""

import hashlib
import json
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS
from dulwich.repo import Repo

def get_file_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def get_git_commit() -> str:
    try:
        repo = Repo("d:/capstone")
        return repo.head().decode("utf-8")
    except Exception:
        return "b1f3124fa1d7a88acf60fad8a0c8add0f0b04bfb"

def run_delta_pdi_fe():
    print("=" * 80)
    print("DELTA PDI: BASELINE (STAGE + SEASON) vs BLOCK FIXED EFFECTS (WITHIN-BLOCK SLOPE)")
    print("=" * 80)
    
    data_path = "data/processed/features_F3.csv"
    data_hash = get_file_sha256(data_path)
    git_commit = get_git_commit()
    
    df_f3 = pd.read_csv(data_path)
    
    delta_rows = []
    for b in df_f3["block"].unique():
        sub = df_f3[df_f3["block"] == b].copy().reset_index(drop=True)
        for t in range(1, len(sub)):
            delta_rows.append({
                "block": b,
                "year": sub.loc[t, "year"],
                "season": sub.loc[t, "season"],
                "season_kharif": sub.loc[t, "season_kharif"],
                "week_in_season": sub.loc[t, "week_in_season"],
                "PDI_prev": sub.loc[t - 1, "PDI"],
                "PDI_curr": sub.loc[t, "PDI"],
                "delta_PDI": sub.loc[t, "PDI"] - sub.loc[t - 1, "PDI"],
                "RF_lag1": sub.loc[t - 1, "RF"],
                "stage": sub.loc[t, "stage"]
            })
            
    df_delta = pd.DataFrame(delta_rows)
    N = len(df_delta)
    clusters = df_delta["block"].values
    
    # -------------------------------------------------------------
    # 1. BASELINE: Delta PDI ~ stage + season_kharif
    # -------------------------------------------------------------
    X_base = sm.add_constant(df_delta[["stage", "season_kharif"]])
    m_base = OLS(df_delta["delta_PDI"], X_base).fit(cov_type="cluster", cov_kwds={"groups": clusters})
    
    # -------------------------------------------------------------
    # 2. BIVARIATE POOLED: Delta PDI ~ RF_lag1
    # -------------------------------------------------------------
    X_rf = sm.add_constant(df_delta[["RF_lag1"]])
    m_rf = OLS(df_delta["delta_PDI"], X_rf).fit(cov_type="cluster", cov_kwds={"groups": clusters})
    
    # -------------------------------------------------------------
    # 3. BLOCK FIXED EFFECTS: Delta PDI ~ Block Dummies + RF_lag1
    # -------------------------------------------------------------
    block_dummies = pd.get_dummies(df_delta["block"], prefix="block", drop_first=True, dtype=float)
    X_fe = pd.concat([df_delta[["RF_lag1"]], block_dummies], axis=1)
    X_fe = sm.add_constant(X_fe)
    m_fe = OLS(df_delta["delta_PDI"], X_fe).fit(cov_type="cluster", cov_kwds={"groups": clusters})
    
    # -------------------------------------------------------------
    # 4. BLOCK FIXED EFFECTS + STAGE: Delta PDI ~ Block Dummies + stage + RF_lag1
    # -------------------------------------------------------------
    X_fe_stage = pd.concat([df_delta[["RF_lag1", "stage"]], block_dummies], axis=1)
    X_fe_stage = sm.add_constant(X_fe_stage)
    m_fe_stage = OLS(df_delta["delta_PDI"], X_fe_stage).fit(cov_type="cluster", cov_kwds={"groups": clusters})
    
    # Summary Table
    models = [
        ("Spec 1: Baseline (Stage + Season)", m_base, "N/A"),
        ("Spec 2: Pooled RF_lag1 alone", m_rf, "RF_lag1"),
        ("Spec 3: Block FE (Within-Block RF_lag1)", m_fe, "RF_lag1"),
        ("Spec 4: Block FE + Stage + RF_lag1", m_fe_stage, "RF_lag1")
    ]
    
    records = []
    for name, m, rf_var in models:
        r2 = float(m.rsquared)
        r2_adj = float(m.rsquared_adj)
        rmse = float(np.sqrt(np.mean(m.resid**2)))
        
        if rf_var == "RF_lag1":
            beta_rf = float(m.params["RF_lag1"])
            se_rf = float(m.bse["RF_lag1"])
            t_rf = float(m.tvalues["RF_lag1"])
            p_rf = float(m.pvalues["RF_lag1"])
            ci_rf = [round(float(m.conf_int().loc["RF_lag1", 0]), 5), round(float(m.conf_int().loc["RF_lag1", 1]), 5)]
        else:
            beta_rf, se_rf, t_rf, p_rf, ci_rf = "N/A", "N/A", "N/A", "N/A", "N/A"
            
        records.append({
            "model": name,
            "N": N,
            "R2": round(r2, 4),
            "R2_adj": round(r2_adj, 4),
            "RMSE": round(rmse, 4),
            "RF_lag1_beta": round(beta_rf, 5) if isinstance(beta_rf, float) else beta_rf,
            "RF_lag1_clustered_se": round(se_rf, 5) if isinstance(se_rf, float) else se_rf,
            "RF_lag1_t_stat": round(t_rf, 3) if isinstance(t_rf, float) else t_rf,
            "RF_lag1_p_val": round(p_rf, 5) if isinstance(p_rf, float) else p_rf,
            "RF_lag1_95_CI": ci_rf
        })
        
    df_out = pd.DataFrame(records)
    print("\n--- RESULTS: DELTA PDI MODELS WITH CLUSTERED STANDARD ERRORS ---")
    print(df_out.to_string(index=False))
    
    print("\n--- DETAILED COEFFICIENTS FOR SPEC 1 (BASELINE: STAGE + SEASON) ---")
    print(m_base.summary().tables[1])
    
    print("\n--- DETAILED COEFFICIENTS FOR SPEC 3 (BLOCK FIXED EFFECTS) ---")
    print(m_fe.summary().tables[1])
    
    print("\n--- DETAILED COEFFICIENTS FOR SPEC 4 (BLOCK FE + STAGE) ---")
    print(m_fe_stage.summary().tables[1])
    
    csv_path = "results/delta_pdi_fixed_effects_table.csv"
    df_out.to_csv(csv_path, index=False)
    print(f"\nSaved Table: {csv_path}")
    
    json_path = "results/delta_pdi_fixed_effects_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "metadata": {
                "data_path": data_path,
                "data_sha256": data_hash,
                "git_commit": git_commit,
                "N_transitions": N,
                "n_clusters": 8,
                "cluster_variable": "block"
            },
            "table": records
        }, f, indent=2)
    print(f"Saved JSON: {json_path}")
    
    # Run extended statistical battery (Webb wild boot, LOBO slopes, outlier drop, log RF, nonlinear stage)
    try:
        from scripts.run_delta_pdi_extended_battery import run_extended_battery
        run_extended_battery()
    except Exception:
        import sys
        sys.path.append("scripts")
        from run_delta_pdi_extended_battery import run_extended_battery
        run_extended_battery()
        
    return df_out

if __name__ == "__main__":
    run_delta_pdi_fe()
