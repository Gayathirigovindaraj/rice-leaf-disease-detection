"""
Webb 6-Point Wild Cluster Bootstrap for Nested OLS Specifications
Estimates cluster-robust standard errors and Webb (2014) 6-point wild cluster
bootstrap p-values for tmax across Specs 1-5, clustering on season block.
Computes p-values as (count + 1) / (B + 1) and labels borderline results (p ~ 0.05).
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

def run_webb_wild_cluster_bootstrap(
    df: pd.DataFrame,
    specs: list,
    target_col: str = "PDI",
    test_var: str = "tmax",
    B: int = 9999,
    random_state: int = 42
) -> pd.DataFrame:
    np.random.seed(random_state)
    groups = df["block"].values
    unique_groups = np.unique(groups)
    G = len(unique_groups)
    N = len(df)
    
    # Cluster dummy indicator matrix
    D = np.zeros((N, G))
    group_map = {g: i for i, g in enumerate(unique_groups)}
    for row_idx, g in enumerate(groups):
        D[row_idx, group_map[g]] = 1.0
        
    # Webb 6-point distribution weights
    webb_weights = np.array([
        -np.sqrt(1.5), -1.0, -np.sqrt(0.5),
        np.sqrt(0.5), 1.0, np.sqrt(1.5)
    ])
    
    # Pre-draw common random weights across all specifications
    common_draws = np.random.choice(webb_weights, size=(B, G))
    
    records = []
    nested_specs_records = []
    
    for sname, feat_cols in specs:
        # Full unrestricted model
        X_df = sm.add_constant(df[feat_cols])
        X = X_df.values
        p = X.shape[1]
        y = df[target_col].values
        
        var_idx = list(X_df.columns).index(test_var)
        
        # OLS projection matrix
        XtX = X.T @ X
        XtX_inv = np.linalg.inv(XtX)
        H = XtX_inv @ X.T
        beta_hat = H @ y
        e_orig = y - X @ beta_hat
        
        # Cluster-robust sandwich variance (CRV1)
        S_orig = (X * e_orig[:, None]).T @ D  # shape (p, G)
        meat_orig = S_orig @ S_orig.T
        df_c = (G / (G - 1.0)) * ((N - 1.0) / (N - p))
        V_orig = df_c * (XtX_inv @ meat_orig @ XtX_inv)
        se_orig = np.sqrt(V_orig[var_idx, var_idx])
        t_orig = beta_hat[var_idx] / se_orig
        
        # Restricted model under H0: beta_test_var = 0
        feats_r = [c for c in feat_cols if c != test_var]
        if len(feats_r) > 0:
            Xr_df = sm.add_constant(df[feats_r])
            Xr = Xr_df.values
            Hr = np.linalg.inv(Xr.T @ Xr) @ Xr.T
            beta_r = Hr @ y
            y_hat_r = Xr @ beta_r
        else:
            Xr = np.ones((N, 1))
            beta_r = np.mean(y)
            y_hat_r = np.full(N, beta_r)
            
        e_r = y - y_hat_r
        
        t_boot = np.zeros(B)
        for b in range(B):
            v_b = common_draws[b]
            w_b = D @ v_b
            y_star = y_hat_r + w_b * e_r
            beta_star = H @ y_star
            e_star = y_star - X @ beta_star
            
            S_b = (X * e_star[:, None]).T @ D
            meat_b = S_b @ S_b.T
            V_b = df_c * (XtX_inv @ meat_b @ XtX_inv)
            se_star = np.sqrt(max(1e-12, V_b[var_idx, var_idx]))
            t_boot[b] = beta_star[var_idx] / se_star
            
        count_exceed = int(np.sum(np.abs(t_boot) >= np.abs(t_orig)))
        p_webb = float((count_exceed + 1.0) / (B + 1.0))
        p_asymp = float(2.0 * (1.0 - stats.norm.cdf(np.abs(t_orig))))
        se_mc = float(np.sqrt(p_webb * (1.0 - p_webb) / B))
        
        if p_webb < 0.01:
            inference = "Significant (p < 0.01)"
        elif 0.03 <= p_webb <= 0.07:
            inference = "Borderline (p ~ 0.05)"
        elif p_webb < 0.03:
            inference = "Significant (p < 0.05)"
        else:
            inference = "Not Significant (p > 0.05)"
            
        records.append({
            "specification": sname,
            "tmax_coef": round(beta_hat[var_idx], 4),
            "cluster_se": round(se_orig, 4),
            "t_stat": round(t_orig, 3),
            "p_asymptotic": round(p_asymp, 4),
            "count_exceed": count_exceed,
            "B": B,
            "p_webb_wild_boot": round(p_webb, 4),
            "se_monte_carlo": round(se_mc, 5),
            "inference": inference
        })
        
        # R2 and R2 adjusted
        ss_tot = np.sum((y - np.mean(y))**2)
        ss_res = np.sum(e_orig**2)
        r2 = float(1.0 - ss_res / ss_tot)
        r2_adj = float(1.0 - (ss_res / (N - p)) / (ss_tot / (N - 1.0)))
        ci_low = float(beta_hat[var_idx] - 1.96 * se_orig)
        ci_high = float(beta_hat[var_idx] + 1.96 * se_orig)
        
        nested_specs_records.append({
            "specification": sname,
            "predictors": ", ".join(feat_cols),
            "n_predictors": len(feat_cols),
            "tmax_coef": round(beta_hat[var_idx], 4),
            "tmax_se": round(se_orig, 4),
            "t_statistic": round(t_orig, 3),
            "p_value_asymp": round(p_asymp, 4),
            "p_value_webb_boot": round(p_webb, 4),
            "se_monte_carlo": round(se_mc, 5),
            "ci_95_lower": round(ci_low, 4),
            "ci_95_upper": round(ci_high, 4),
            "r_squared": round(r2, 4),
            "r_squared_adj": round(r2_adj, 4)
        })
        
    df_out = pd.DataFrame(records)
    df_nested = pd.DataFrame(nested_specs_records)
    
    print("\n" + "=" * 70)
    print(f"WEBB 6-POINT WILD CLUSTER BOOTSTRAP RESULTS (G = 8 Clusters, B = {B})")
    print("=" * 70)
    print(df_out.to_string(index=False))
    
    df_out.to_csv("results/webb_wild_cluster_bootstrap_table.csv", index=False)
    df_nested.to_csv("results/tmax_nested_specs_table.csv", index=False)
    print("\nSaved: results/webb_wild_cluster_bootstrap_table.csv")
    print("Saved: results/tmax_nested_specs_table.csv")
    return df_out

if __name__ == "__main__":
    df = pd.read_csv("data/processed/features_F3.csv")
    specs = [
        ("Spec 1: Paper Baseline", ["tmax", "tmin", "RH"]),
        ("Spec 2: + Stage", ["tmax", "tmin", "RH", "stage"]),
        ("Spec 3: + Stage + Season", ["tmax", "tmin", "RH", "stage", "season_kharif"]),
        ("Spec 4: + Rain + LWP", ["tmax", "tmin", "RH", "stage", "season_kharif", "RF", "LWP"]),
        ("Spec 5: Full Physics (F3 Core)", ["tmax", "tmin", "RH", "stage", "season_kharif", "RF", "LWP", "cum_gdd", "dewpoint_depression"])
    ]
    run_webb_wild_cluster_bootstrap(df, specs, B=9999)
