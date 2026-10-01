import numpy as np
import pandas as pd
import statsmodels.api as sm

def run_fast_wild_cluster_bootstrap(df, specs, target_col="PDI", test_var="tmax", B=999, random_state=42):
    np.random.seed(random_state)
    groups = df["block"].values
    unique_groups = np.unique(groups)
    G = len(unique_groups)
    N = len(df)
    
    # Cluster dummy matrix
    D = np.zeros((N, G))
    group_map = {g: i for i, g in enumerate(unique_groups)}
    for row_idx, g in enumerate(groups):
        D[row_idx, group_map[g]] = 1.0
        
    records = []
    
    for sname, feat_cols in specs:
        # Full model
        X_df = sm.add_constant(df[feat_cols])
        X = X_df.values
        p = X.shape[1]
        y = df[target_col].values
        
        var_idx = list(X_df.columns).index(test_var)
        
        # Precompute OLS projection
        XtX = X.T @ X
        XtX_inv = np.linalg.inv(XtX)
        H = XtX_inv @ X.T
        beta_hat = H @ y
        e_orig = y - X @ beta_hat
        
        # Original cluster-robust SE
        S_orig = (X * e_orig[:, None]).T @ D # (p, G)
        meat_orig = S_orig @ S_orig.T
        df_c = (G / (G - 1.0)) * ((N - 1.0) / (N - p))
        V_orig = df_c * (XtX_inv @ meat_orig @ XtX_inv)
        se_orig = np.sqrt(V_orig[var_idx, var_idx])
        t_orig = beta_hat[var_idx] / se_orig
        
        # Restricted model under H0: beta_tmax = 0
        feats_r = [c for c in feat_cols if c != test_var]
        if len(feats_r) > 0:
            Xr_df = sm.add_constant(df[feats_r])
            Xr = Xr_df.values
            pr = Xr.shape[1]
            Hr = np.linalg.inv(Xr.T @ Xr) @ Xr.T
            beta_r = Hr @ y
            y_hat_r = Xr @ beta_r
        else:
            Xr = np.ones((N, 1))
            beta_r = np.mean(y)
            y_hat_r = np.full(N, beta_r)
            
        e_r = y - y_hat_r
        
        # Wild bootstrap draws
        t_boot = np.zeros(B)
        rademacher_matrix = np.random.choice([-1.0, 1.0], size=(B, G))
        
        for b in range(B):
            v_b = rademacher_matrix[b]
            w_b = D @ v_b
            y_star = y_hat_r + w_b * e_r
            beta_star = H @ y_star
            e_star = y_star - X @ beta_star
            
            S_b = (X * e_star[:, None]).T @ D
            meat_b = S_b @ S_b.T
            V_b = df_c * (XtX_inv @ meat_b @ XtX_inv)
            se_star = np.sqrt(max(1e-12, V_b[var_idx, var_idx]))
            t_boot[b] = beta_star[var_idx] / se_star
            
        from scipy import stats
        p_wild = float(np.mean(np.abs(t_boot) >= np.abs(t_orig)))
        p_asymp = float(2.0 * (1.0 - stats.norm.cdf(np.abs(t_orig))))

        
        records.append({
            "specification": sname,
            "tmax_coef": round(beta_hat[var_idx], 4),
            "cluster_se": round(se_orig, 4),
            "t_stat": round(t_orig, 3),
            "p_asymptotic": round(p_asymp, 4),
            "p_wild_cluster_boot": round(p_wild, 4)
        })
        
    df_out = pd.DataFrame(records)
    print(df_out.to_string(index=False))
    df_out.to_csv("results/wild_cluster_bootstrap_table.csv", index=False)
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
    run_fast_wild_cluster_bootstrap(df, specs)
