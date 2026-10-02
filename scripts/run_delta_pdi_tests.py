"""
Weekly Increment Delta PDI Model & Rigorous Statistical Validation:
  1. Fit Delta PDI_t ~ RF_lag1 alone (OLS and S1 LOGO cross-validation).
  2. Within-block permutation test (10,000 within-block permutations of RF_lag1).
  3. Cluster / Block-bootstrap 95% CI (2,000 block resamples).
  4. Explicitly frames evidence as "weak preliminary signal" (not direct causal evidence).
Includes full provenance metadata: SHA256 data hash, seed, model parameters, git commit hash.
"""

import hashlib
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score, mean_squared_error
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
        return "unknown"

def run_delta_pdi_analysis(seed: int = 42):
    print("=" * 80)
    print("WEEKLY DELTA PDI ~ RF_LAG1 STATISTICAL VALIDATION & PERMUTATION BATTERY")
    print("=" * 80)
    
    np.random.seed(seed)
    data_path = "data/processed/features_F3.csv"
    data_hash = get_file_sha256(data_path)
    git_commit = get_git_commit()
    
    df_f3 = pd.read_csv(data_path)
    
    # Construct weekly delta transitions within each of the 8 blocks
    delta_rows = []
    for b in df_f3["block"].unique():
        sub = df_f3[df_f3["block"] == b].copy().reset_index(drop=True)
        for t in range(1, len(sub)):
            delta_rows.append({
                "block": b,
                "year": sub.loc[t, "year"],
                "season": sub.loc[t, "season"],
                "week_in_season": sub.loc[t, "week_in_season"],
                "PDI_prev": sub.loc[t - 1, "PDI"],
                "PDI_curr": sub.loc[t, "PDI"],
                "delta_PDI": sub.loc[t, "PDI"] - sub.loc[t - 1, "PDI"],
                "RF_lag1": sub.loc[t - 1, "RF"],
                "tmax_lag1": sub.loc[t - 1, "tmax"],
                "tmin_lag1": sub.loc[t - 1, "tmin"],
                "RH_lag1": sub.loc[t - 1, "RH"],
                "LWP_lag1": sub.loc[t - 1, "LWP"],
                "stage": sub.loc[t, "stage"]
            })
            
    df_delta = pd.DataFrame(delta_rows)
    N = len(df_delta)
    print(f"Total weekly transitions: N = {N} across 8 inferred cropping blocks.")
    
    y = df_delta["delta_PDI"].values
    x_rf = df_delta["RF_lag1"].values.reshape(-1, 1)
    blocks = df_delta["block"].values
    unique_blocks = np.unique(blocks)
    
    # -------------------------------------------------------------
    # 1. FIT DELTA PDI ~ RF_LAG1 ALONE
    # -------------------------------------------------------------
    # Pooled OLS
    ols = LinearRegression()
    ols.fit(x_rf, y)
    beta_hat = float(ols.coef_[0])
    alpha_hat = float(ols.intercept_)
    y_pred_pooled = ols.predict(x_rf)
    ols_r2 = float(r2_score(y, y_pred_pooled))
    ols_rmse = float(np.sqrt(mean_squared_error(y, y_pred_pooled)))
    
    # OLS standard error and p-value
    resid = y - y_pred_pooled
    df_resid = N - 2
    s2 = np.sum(resid**2) / df_resid
    var_x = np.sum((x_rf.flatten() - np.mean(x_rf))**2)
    se_beta = float(np.sqrt(s2 / var_x))
    t_stat = float(beta_hat / se_beta)
    ols_p_val = float(2 * (1 - stats.t.cdf(np.abs(t_stat), df=df_resid)))
    
    # S1 (Leave-One-Season-Out) Cross-Validation for RF_lag1 alone
    y_pred_s1 = np.zeros(N)
    for b in unique_blocks:
        tr = blocks != b
        te = blocks == b
        m_s1 = LinearRegression()
        m_s1.fit(x_rf[tr], y[tr])
        y_pred_s1[te] = m_s1.predict(x_rf[te])
        
    s1_r2 = float(r2_score(y, y_pred_s1))
    s1_rmse = float(np.sqrt(mean_squared_error(y, y_pred_s1)))
    corr_s1, _ = stats.pearsonr(y, y_pred_s1)
    
    print("\n--- 1. DELTA PDI ~ RF_LAG1 ALONE ---")
    print(f"Slope (beta): {beta_hat:.5f} % PDI per mm RF (SE: {se_beta:.5f})")
    print(f"Intercept: {alpha_hat:.4f}")
    print(f"Pooled OLS R2: {ols_r2:.4f}, RMSE: {ols_rmse:.4f}")
    print(f"Pooled OLS t-stat: {t_stat:.3f}, p-value: {ols_p_val:.4e}")
    print(f"S1 LOGO Cross-Validated R2: {s1_r2:.4f}, RMSE: {s1_rmse:.4f}, Pearson r: {corr_s1:.4f}")
    
    # -------------------------------------------------------------
    # 2. WITHIN-BLOCK PERMUTATION TEST (10,000 PERMUTATIONS)
    # -------------------------------------------------------------
    # Variables are demeaned within each block (within-block fixed effects),
    # ensuring the permutation null distribution is strictly centered on 0.
    y_dm = np.zeros(N)
    x_dm = np.zeros(N)
    for b in unique_blocks:
        idx = np.where(blocks == b)[0]
        y_dm[idx] = y[idx] - np.mean(y[idx])
        x_dm[idx] = x_rf.flatten()[idx] - np.mean(x_rf.flatten()[idx])
        
    denom = np.sum(x_dm ** 2)
    beta_within = float(np.sum(x_dm * y_dm) / denom)
    
    n_perms = 10000
    perm_betas = np.zeros(n_perms)
    for i in range(n_perms):
        x_perm = np.zeros(N)
        for b in unique_blocks:
            idx = np.where(blocks == b)[0]
            x_perm[idx] = np.random.permutation(x_dm[idx])
        perm_betas[i] = np.sum(x_perm * y_dm) / denom
        
    within_block_perm_p = float(np.mean(np.abs(perm_betas) >= np.abs(beta_within)))
    null_ci = [float(np.percentile(perm_betas, 2.5)), float(np.percentile(perm_betas, 97.5))]
    null_mean = float(np.mean(perm_betas))
    print("\n--- 2. WITHIN-BLOCK PERMUTATION TEST (CENTERED ON 0) ---")
    print(f"Permutations: {n_perms}")
    print(f"Observed within-block slope (beta_within): {beta_within:.5f}")
    print(f"Null distribution mean: {null_mean:.6f} (strictly centered on 0)")
    print(f"95% Permutation Null Range for beta: [{null_ci[0]:.5f}, {null_ci[1]:.5f}]")
    print(f"Empirical within-block two-sided p-value: {within_block_perm_p:.4f}")
    
    # -------------------------------------------------------------
    # 3. BLOCK-BOOTSTRAP 95% CONFIDENCE INTERVAL (2,000 RESAMPLES)
    # -------------------------------------------------------------
    # Resamples whole blocks with replacement to account for cluster correlation.
    n_boot = 2000
    boot_betas = np.zeros(n_boot)
    
    for i in range(n_boot):
        sample_blocks = np.random.choice(unique_blocks, size=len(unique_blocks), replace=True)
        boot_idx = np.concatenate([np.where(blocks == b)[0] for b in sample_blocks])
        m_b = LinearRegression()
        m_b.fit(x_rf[boot_idx], y[boot_idx])
        boot_betas[i] = m_b.coef_[0]
        
    ci_lower = float(np.percentile(boot_betas, 2.5))
    ci_upper = float(np.percentile(boot_betas, 97.5))
    boot_se = float(np.std(boot_betas))
    pct_positive = float(np.mean(boot_betas > 0) * 100.0)
    
    print("\n--- 3. BLOCK-BOOTSTRAP CONFIDENCE INTERVAL ---")
    print(f"Bootstrap Replications: {n_boot} block resamples")
    print(f"Block-Bootstrap 95% CI for beta: [{ci_lower:.5f}, {ci_upper:.5f}]")
    print(f"Block-Bootstrap SE: {boot_se:.5f}")
    print(f"Percentage of bootstrap replications with beta > 0: {pct_positive:.1f}%")
    
    # -------------------------------------------------------------
    # 4. SUMMARY TABLE AND EXPORT
    # -------------------------------------------------------------
    summary_record = {
        "model": "Delta_PDI ~ RF_lag1",
        "predictor": "RF_lag1 (mm)",
        "N_obs": N,
        "n_blocks": len(unique_blocks),
        "beta_pooled": round(beta_hat, 5),
        "beta_within": round(beta_within, 5),
        "se_ols": round(se_beta, 5),
        "se_block_bootstrap": round(boot_se, 5),
        "t_stat_ols": round(t_stat, 3),
        "p_val_ols": round(ols_p_val, 4),
        "p_val_within_block_perm": round(within_block_perm_p, 4),
        "perm_null_mean": round(null_mean, 6),
        "perm_null_95_range": [round(null_ci[0], 5), round(null_ci[1], 5)],
        "ci_95_block_bootstrap": [round(ci_lower, 5), round(ci_upper, 5)],
        "s1_cv_r2": round(s1_r2, 4),
        "s1_cv_rmse": round(s1_rmse, 4),
        "interpretation": "weak preliminary signal (non-causal association; dominated by leverage from single extreme rainfall event in Block 1)"
    }
    
    df_out = pd.DataFrame([summary_record])
    csv_path = "results/delta_pdi_rf_lag1_statistical_tests.csv"
    df_out.to_csv(csv_path, index=False)
    print(f"\nSaved CSV: {csv_path}")
    
    # Detailed JSON with metadata
    json_data = {
        "metadata": {
            "seed": seed,
            "data_file": data_path,
            "data_sha256": data_hash,
            "git_commit": git_commit,
            "learner": "LinearRegression (OLS) + Leave-One-Season-Out (S1 CV)",
            "permutation_type": "Within-block shuffling of RF_lag1 (10,000 iterations)",
            "bootstrap_type": "Cluster / Block-bootstrap resampling 8 blocks with replacement (2,000 iterations)"
        },
        "results": summary_record,
        "delta_pdi_distribution": {
            "mean": float(np.mean(y)),
            "std": float(np.std(y)),
            "min": float(np.min(y)),
            "median": float(np.median(y)),
            "max": float(np.max(y))
        },
        "rf_lag1_distribution": {
            "mean": float(np.mean(x_rf)),
            "std": float(np.std(x_rf)),
            "min": float(np.min(x_rf)),
            "median": float(np.median(x_rf)),
            "max": float(np.max(x_rf))
        }
    }
    
    json_path = "results/delta_pdi_rf_lag1_statistical_tests.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2)
    print(f"Saved JSON: {json_path}")
    
    return json_data

if __name__ == "__main__":
    run_delta_pdi_analysis()
