"""
Literature Meta-Table Loader and Random-Effects Meta-Regression for RBSD Pipeline.
Phase 6: Stage 2 Damage Function Prior Elicitation.

Implements:
  1. Meta-table validation and loading (variety, location, severity, yield loss, source)
  2. Random-effects meta-regression (DerSimonian-Laird / Mixed Linear Model)
  3. Prior elicitation: beta coefficients and covariance matrix
  4. Monte Carlo coefficient sampling respecting biological bounds (non-negative loss)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf


REQUIRED_COLUMNS = [
    "study_id",        # Citation or Author, Year (e.g., 'Savary_2000', 'Sunder_2014')
    "location",        # Trial site / region
    "variety",         # Rice cultivar / variety
    "severity_metric", # 'PDI' or 'AUDPC'
    "severity_val",    # Severity value (0-100% for PDI or AUDPC)
    "yield_loss_pct",  # Observed or estimated relative yield loss % (100 * (1 - Y/Y_healthy))
]


def validate_meta_table(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Validate schema and ranges of the literature meta-table.
    """
    errors = []
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            errors.append(f"Missing required column: '{col}'")
            
    if errors:
        return False, errors
        
    # Check severity ranges
    if (df["severity_val"] < 0).any() or (df["severity_val"] > 10000).any():
        errors.append("Column 'severity_val' contains invalid or negative numbers.")
        
    # Check yield loss ranges (0 to 100%)
    if (df["yield_loss_pct"] < 0).any() or (df["yield_loss_pct"] > 100).any():
        errors.append("Column 'yield_loss_pct' must be bounded between 0% and 100%.")
        
    valid_metrics = {"PDI", "AUDPC", "REL_AUDPC"}
    invalid_metrics = set(df["severity_metric"].str.upper()) - valid_metrics
    if invalid_metrics:
        errors.append(f"Invalid severity_metric found: {invalid_metrics}. Expected one of {valid_metrics}")
        
    return len(errors) == 0, errors


def load_meta_table(csv_path: str | Path) -> pd.DataFrame:
    """
    Load literature meta-table from CSV with validation.
    Ignores comment lines starting with '#'.
    """
    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f"Meta-table file not found at: {p}")
        
    df = pd.read_csv(p, comment="#")
    valid, errors = validate_meta_table(df)
    if not valid:
        raise ValueError(f"Meta-table validation failed with errors:\n" + "\n".join(errors))
        
    return df



def fit_random_effects_meta_regression(
    df: pd.DataFrame,
    severity_metric: str = "PDI",
    fit_intercept: bool = True
) -> Dict[str, Any]:
    """
    Fit random-effects meta-regression on literature damage data:
      YL_{ij} = (beta_0 + u_i) + beta_1 * severity_{ij} + eps_{ij}
      
    Where:
      - u_i ~ N(0, tau^2) represents between-study heterogeneity
      - eps_{ij} ~ N(0, sigma^2) represents within-study residual
      
    Returns:
      Dictionary with beta_hat, cov_matrix, tau2, p-values, and model diagnostics.
    """
    sub = df[df["severity_metric"].str.upper() == severity_metric.upper()].copy()
    if len(sub) == 0:
        raise ValueError(f"No records found in meta-table for metric: '{severity_metric}'")
        
    n_studies = sub["study_id"].nunique()
    n_obs = len(sub)
    
    # If multiple studies exist, fit MixedLM with random intercepts by study
    if n_studies > 1:
        formula = "yield_loss_pct ~ severity_val" if fit_intercept else "yield_loss_pct ~ severity_val - 1"
        try:
            model = smf.mixedlm(formula, sub, groups=sub["study_id"])
            fit = model.fit(reml=True)
            
            beta_hat = fit.params
            cov_matrix = fit.cov_params()
            
            # Extract fixed effects
            fixed_names = ["Intercept", "severity_val"] if fit_intercept else ["severity_val"]
            beta_fixed = np.array([beta_hat[name] for name in fixed_names])
            cov_fixed = cov_matrix.loc[fixed_names, fixed_names].values
            
            tau2 = float(fit.cov_re.iloc[0, 0]) if hasattr(fit, "cov_re") else 0.0
            sigma2 = float(fit.scale)
            
            p_values = {name: float(fit.pvalues[name]) for name in fixed_names}
            
        except Exception as e:
            # Fallback to OLS with cluster-robust standard errors if MixedLM fails to converge on small N
            X = sm.add_constant(sub["severity_val"]) if fit_intercept else sub[["severity_val"]]
            ols_fit = sm.OLS(sub["yield_loss_pct"], X).fit(cov_type="cluster", cov_kwds={"groups": sub["study_id"]})
            beta_fixed = ols_fit.params.values
            cov_fixed = ols_fit.cov_params().values
            tau2 = 0.0
            sigma2 = float(ols_fit.mse_resid)
            fixed_names = ["Intercept", "severity_val"] if fit_intercept else ["severity_val"]
            p_values = {name: float(ols_fit.pvalues[name]) for name in fixed_names}
    else:
        # Single study fallback: standard OLS
        X = sm.add_constant(sub["severity_val"]) if fit_intercept else sub[["severity_val"]]
        ols_fit = sm.OLS(sub["yield_loss_pct"], X).fit()
        beta_fixed = ols_fit.params.values
        cov_fixed = ols_fit.cov_params().values
        tau2 = 0.0
        sigma2 = float(ols_fit.mse_resid)
        fixed_names = ["Intercept", "severity_val"] if fit_intercept else ["severity_val"]
        p_values = {name: float(ols_fit.pvalues[name]) for name in fixed_names}
        
    return {
        "severity_metric": severity_metric,
        "n_studies": n_studies,
        "n_obs": n_obs,
        "param_names": fixed_names,
        "beta": beta_fixed,
        "cov_matrix": cov_fixed,
        "tau2": tau2,
        "sigma2": sigma2,
        "p_values": p_values,
        "fit_intercept": fit_intercept
    }


def sample_damage_coefficients(
    meta_fit: Dict[str, Any],
    n_draws: int = 1000,
    random_state: int = 42
) -> np.ndarray:
    """
    Draw K parameter vectors beta^(k) ~ N(beta_hat, Sigma_beta) from the meta-regression posterior.
    Enforces biological realism: slope >= 0 (disease severity cannot enhance yield).
    
    Returns:
      Array of shape (n_draws, n_params)
    """
    rng = np.random.default_rng(random_state)
    beta_hat = meta_fit["beta"]
    cov_mat = meta_fit["cov_matrix"]
    
    # Ensure positive semi-definite covariance
    cov_mat_sym = (cov_mat + cov_mat.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(cov_mat_sym)
    eigvals = np.clip(eigvals, 1e-8, None)
    cov_mat_psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    
    draws = rng.multivariate_normal(beta_hat, cov_mat_psd, size=n_draws)
    
    # Agronomic constraint: slope (last parameter, severity_val) must be non-negative
    slope_idx = -1
    draws[:, slope_idx] = np.clip(draws[:, slope_idx], 0.0, None)
    
    if meta_fit["fit_intercept"]:
        # Intercept should typically be near zero or non-negative
        draws[:, 0] = np.clip(draws[:, 0], 0.0, 20.0)
        
    return draws
