"""
Stage 2 Yield-Loss Modeling and Sensitivity Scenario Analysis.
Phase 6 of RBSD Pipeline.

IMPORTANT NOTICE:
  This module implements scenario-based sensitivity analysis (assumed slope range 0.2 - 0.8)
  and provisional two-stage uncertainty propagation.
  All outputs are marked as PROVISIONAL and NOT FOR CITATION until the user supplies
  and verifies a formal literature meta-table.
  
Key Agronomic Confounding Note:
  In the Annamalai University field trials (Selvaraj et al., 2026), season is PERFECTLY CONFOUNDED
  with cultivar:
    - Kharif: Sown with cultivar ADT 43 (susceptible).
    - Rabi: Sown with cultivar BPT 5204 (susceptible).
  Consequently, differences in disease severity and yield loss between Kharif and Rabi
  CANNOT be causally attributed to weather/moisture alone because the cultivars differ completely.

"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import LeaveOneGroupOut

from src.data_io import load_config, load_clean_data
from src.features import load_feature_set
from src.meta_table import load_meta_table, fit_random_effects_meta_regression, sample_damage_coefficients


def compute_audpc(
    time_series: np.ndarray,
    severity_series: np.ndarray
) -> float:
    """
    Standard trapezoidal AUDPC integration:
      AUDPC = sum_{i=1}^{n-1} 0.5 * (D_i + D_{i+1}) * (t_{i+1} - t_i)
    """
    if len(time_series) < 2:
        return 0.0
    dt = np.diff(time_series)
    d_mean = 0.5 * (severity_series[:-1] + severity_series[1:])
    return float(np.sum(d_mean * dt))


def compute_season_audpc_metrics(
    df_block: pd.DataFrame,
    time_col: str = "week_after_transplant",
    pdi_col: str = "PDI"
) -> Dict[str, float]:
    """
    Compute AUDPC, maximum possible AUDPC (100% severity), relative AUDPC, and terminal PDI.
    """
    t = df_block[time_col].values
    d = df_block[pdi_col].values
    
    audpc_val = compute_audpc(t, d)
    t_span = t[-1] - t[0] if len(t) > 1 else 1.0
    audpc_max = 100.0 * t_span
    rel_audpc = (audpc_val / audpc_max) if audpc_max > 0 else 0.0
    terminal_pdi = float(d[-1])
    
    return {
        "audpc": audpc_val,
        "audpc_max": audpc_max,
        "relative_audpc": rel_audpc,
        "terminal_pdi": terminal_pdi,
        "duration_weeks": float(t_span)
    }


def compute_all_blocks_observed_audpc(
    df: pd.DataFrame,
    group_col: str = "block",
    time_col: str = "week_after_transplant",
    pdi_col: str = "PDI"
) -> pd.DataFrame:
    """
    Compute observed disease progress metrics for all seasonal blocks.
    """
    records = []
    for b_id, grp in df.groupby(group_col):
        grp_sorted = grp.sort_values(time_col)
        m = compute_season_audpc_metrics(grp_sorted, time_col=time_col, pdi_col=pdi_col)
        records.append({
            "block": int(b_id),
            "year": int(grp_sorted["year"].iloc[0]),
            "season": grp_sorted["season"].iloc[0],
            "cultivar": "ADT 43" if grp_sorted["season"].iloc[0] == "Kharif" else "BPT 5204",
            "n_weeks": len(grp_sorted),
            **m
        })
    return pd.DataFrame(records)


def run_stage1_out_of_block_predictions(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "PDI",
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Train best honest model (XGBoost Monotone on stage) with Leave-One-Season-Out (S1)
    to obtain honest out-of-block predictions and out-of-block residual distributions.
    """
    X = df[feature_cols].values
    y = df[target_col].values
    groups = df["block"].values
    
    logo = LeaveOneGroupOut()
    y_pred_oob = np.zeros_like(y, dtype=float)
    fold_residuals = []
    
    monotone_constraints = None
    if "stage" in feature_cols:
        constraints = [1 if col == "stage" else 0 for col in feature_cols]
        monotone_constraints = tuple(constraints)
        
    for tr, te in logo.split(X, y, groups=groups):
        model = xgb.XGBRegressor(
            max_depth=3,
            n_estimators=100,
            learning_rate=0.05,
            min_child_weight=3,
            monotone_constraints=monotone_constraints,
            random_state=random_state,
            verbosity=0,
            n_jobs=1
        )
        model.fit(X[tr], y[tr])
        y_pred_oob[te] = model.predict(X[te])
        fold_residuals.append(y[tr] - model.predict(X[tr]))
        
    y_pred_oob = np.clip(y_pred_oob, 0.0, 100.0)
    all_residuals = y - y_pred_oob
    
    return {
        "y_true": y,
        "y_pred_oob": y_pred_oob,
        "residuals": all_residuals,
        "rmse_oob": float(np.sqrt(np.mean(all_residuals**2))),
        "mae_oob": float(np.mean(np.abs(all_residuals)))
    }


def run_slope_sensitivity_scenarios(
    df: pd.DataFrame,
    stage1_res: Dict[str, Any],
    slopes: List[float] = [0.2, 0.4, 0.6, 0.8],
    y_healthy_t_ha: float = 5.0
) -> pd.DataFrame:
    """
    Run sensitivity analysis across assumed damage slopes (0.2 to 0.8 % loss per 1% PDI).
    Evaluated under S1 out-of-block predicted terminal PDI.
    """
    df_copy = df.copy()
    df_copy["pdi_pred_oob"] = stage1_res["y_pred_oob"]
    
    blocks = sorted(df_copy["block"].unique())
    records = []
    
    for b in blocks:
        sub = df_copy[df_copy["block"] == b].sort_values("week_after_transplant")
        pdi_term_obs = float(sub["PDI"].iloc[-1])
        pdi_term_pred = float(sub["pdi_pred_oob"].iloc[-1])
        season = sub["season"].iloc[0]
        year = int(sub["year"].iloc[0])
        cultivar = "ADT 43" if season == "Kharif" else "BPT 5204"
        
        row = {
            "block": b,
            "year": year,
            "season": season,
            "cultivar": cultivar,
            "terminal_pdi_obs": pdi_term_obs,
            "terminal_pdi_pred_oob": pdi_term_pred
        }
        
        for s in slopes:
            yl_obs = min(100.0, s * pdi_term_obs)
            yl_pred = min(100.0, s * pdi_term_pred)
            tha_pred = y_healthy_t_ha * (yl_pred / 100.0)
            row[f"loss_pct_slope_{s:.1f}"] = round(yl_pred, 2)
            row[f"loss_tha_slope_{s:.1f}"] = round(tha_pred, 3)
            
        records.append(row)
        
    return pd.DataFrame(records)


def run_monte_carlo_yield_loss_propagation(
    df: pd.DataFrame,
    stage1_res: Dict[str, Any],
    meta_fit: Dict[str, Any],
    y_healthy_t_ha: float = 5.0,
    n_draws: int = 1000,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Two-Stage Monte Carlo Uncertainty Propagation (K = 1000 draws).
    PROVISIONAL: Uses placeholder meta-table priors.
    """
    rng = np.random.default_rng(random_state)
    beta_draws = sample_damage_coefficients(meta_fit, n_draws=n_draws, random_state=random_state)
    has_intercept = meta_fit["fit_intercept"]
    res_std = float(np.std(stage1_res["residuals"]))
    
    df_copy = df.copy()
    df_copy["pdi_pred_oob"] = stage1_res["y_pred_oob"]
    blocks = sorted(df_copy["block"].unique())
    block_records = []
    
    all_yl_draws = {}
    all_yl_stage1_only = {}
    all_yl_stage2_only = {}
    
    mean_beta = np.mean(beta_draws, axis=0)
    
    for b in blocks:
        sub = df_copy[df_copy["block"] == b].sort_values("week_after_transplant")
        pdi_oob = sub["pdi_pred_oob"].values
        pdi_obs = sub["PDI"].values
        season = sub["season"].iloc[0]
        cultivar = "ADT 43" if season == "Kharif" else "BPT 5204"
        
        obs_terminal_pdi = pdi_obs[-1]
        
        yl_draws = np.zeros(n_draws)
        yl_s1_draws = np.zeros(n_draws)
        yl_s2_draws = np.zeros(n_draws)
        
        for k in range(n_draws):
            noise_k = rng.normal(0, res_std, size=len(pdi_oob))
            pdi_draw = np.clip(pdi_oob + noise_k, 0.0, 100.0)
            
            d_terminal_k = pdi_draw[-1]
            d_terminal_mean = pdi_oob[-1]
            b_draw = beta_draws[k]
            
            if has_intercept:
                yl_full = b_draw[0] + b_draw[1] * d_terminal_k
                yl_s1 = mean_beta[0] + mean_beta[1] * d_terminal_k
                yl_s2 = b_draw[0] + b_draw[1] * d_terminal_mean
            else:
                yl_full = b_draw[0] * d_terminal_k
                yl_s1 = mean_beta[0] * d_terminal_k
                yl_s2 = b_draw[0] * d_terminal_mean
                
            yl_draws[k] = np.clip(yl_full, 0.0, 100.0)
            yl_s1_draws[k] = np.clip(yl_s1, 0.0, 100.0)
            yl_s2_draws[k] = np.clip(yl_s2, 0.0, 100.0)
            
        all_yl_draws[b] = yl_draws
        all_yl_stage1_only[b] = yl_s1_draws
        all_yl_stage2_only[b] = yl_s2_draws
        
        loss_t_ha_draws = y_healthy_t_ha * (yl_draws / 100.0)
        
        yl_median = float(np.median(yl_draws))
        yl_q05 = float(np.percentile(yl_draws, 5))
        yl_q95 = float(np.percentile(yl_draws, 95))
        
        tha_median = float(np.median(loss_t_ha_draws))
        tha_q05 = float(np.percentile(loss_t_ha_draws, 5))
        tha_q95 = float(np.percentile(loss_t_ha_draws, 95))
        
        var_total = float(np.var(yl_draws))
        var_s1 = float(np.var(yl_s1_draws))
        var_s2 = float(np.var(yl_s2_draws))
        
        sum_var = var_s1 + var_s2
        pct_var_stage1 = float((var_s1 / sum_var * 100.0) if sum_var > 0 else 50.0)
        pct_var_stage2 = float((var_s2 / sum_var * 100.0) if sum_var > 0 else 50.0)
        
        block_records.append({
            "block": b,
            "year": int(sub["year"].iloc[0]),
            "season": season,
            "cultivar": cultivar,
            "terminal_pdi_obs": float(obs_terminal_pdi),
            "terminal_pdi_pred_median": float(np.median(pdi_oob[-1])),
            "yield_loss_pct_median_provisional": yl_median,
            "yield_loss_pct_q05_provisional": yl_q05,
            "yield_loss_pct_q95_provisional": yl_q95,
            "yield_loss_t_ha_median_provisional": tha_median,
            "pct_var_stage1_disease": pct_var_stage1,
            "pct_var_stage2_damage_prior": pct_var_stage2
        })
        
    df_block_summary = pd.DataFrame(block_records)
    
    return {
        "summary_table": df_block_summary,
        "all_yl_draws": all_yl_draws,
        "all_yl_stage1": all_yl_stage1_only,
        "all_yl_stage2": all_yl_stage2_only,
        "y_healthy_t_ha": y_healthy_t_ha,
        "n_draws": n_draws
    }


def plot_figure7_yield_loss_uncertainty(
    mc_results: Dict[str, Any],
    sensitivity_df: pd.DataFrame,
    output_path: str = "results/fig7_yield_loss_uncertainty.png"
) -> str:
    """
    Generate publication-ready Figure 7:
      Panel A: Sensitivity Scenarios (Slopes 0.2 - 0.8) and Provisional Distributions
      Panel B: Uncertainty Variance Decomposition (Disease Model vs Damage Prior)
    """
    df_sum = mc_results["summary_table"]
    all_draws = mc_results["all_yl_draws"]
    y_healthy = mc_results["y_healthy_t_ha"]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.4, 1.0]})
    
    # Title with explicit PROVISIONAL disclaimer
    fig.suptitle("PROVISIONAL SCENARIO ANALYSIS — NOT FOR CITATION — AWAITING USER-VERIFIED META-TABLE",
                 fontsize=11, fontweight="bold", color="#c0392b", y=0.98)
    
    # Panel A: Box/violins by season block with cultivar labels
    blocks = df_sum["block"].values
    labels = [f"B{row['block']}: {row['year']} {row['season'][:1]}\n({row['cultivar']})" for _, row in df_sum.iterrows()]
    colors = ["#e67e22" if s == "Kharif" else "#2980b9" for s in df_sum["season"]]
    
    draw_data = [all_draws[b] for b in blocks]
    parts = ax1.violinplot(draw_data, positions=np.arange(len(blocks)), showmeans=False, showextrema=False, widths=0.7)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(colors[i])
        pc.set_edgecolor("black")
        pc.set_alpha(0.60)
        
    for i, b in enumerate(blocks):
        med = df_sum.loc[df_sum["block"] == b, "yield_loss_pct_median_provisional"].values[0]
        q05 = df_sum.loc[df_sum["block"] == b, "yield_loss_pct_q05_provisional"].values[0]
        q95 = df_sum.loc[df_sum["block"] == b, "yield_loss_pct_q95_provisional"].values[0]
        ax1.errorbar(i, med, yerr=[[med - q05], [q95 - med]], fmt="o", color="black", ecolor="black", elinewidth=1.8, capsize=4)
        
    ax1.set_xticks(np.arange(len(blocks)))
    ax1.set_xticklabels(labels, rotation=0, ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_ylabel("Estimated Rice Yield Loss (%)", fontsize=11, fontweight="bold")
    ax1.set_title("A. Propagated Yield Loss per Season Block (Kharif: ADT 43 vs Rabi: BPT 5204)\n[Note: Season is perfectly confounded with Cultivar]", fontsize=10, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#e67e22", edgecolor="black", alpha=0.6, label="Kharif (ADT 43, susceptible)"),
        Patch(facecolor="#2980b9", edgecolor="black", alpha=0.6, label="Rabi (BPT 5204, susceptible)"),

        plt.Line2D([0], [0], marker="o", color="black", label="Provisional Median & 90% Env", linestyle="None")
    ]
    ax1.legend(handles=legend_elements, loc="upper left", framealpha=0.9, fontsize=8.5)
    
    # Panel B: Variance Decomposition
    x_pos = np.arange(len(blocks))
    pct_s1 = df_sum["pct_var_stage1_disease"].values
    pct_s2 = df_sum["pct_var_stage2_damage_prior"].values
    
    bar_width = 0.65
    ax2.bar(x_pos, pct_s1, width=bar_width, color="#27ae60", label="Stage 1: Disease Forecast Uncertainty", alpha=0.85, edgecolor="black")
    ax2.bar(x_pos, pct_s2, width=bar_width, bottom=pct_s1, color="#8e44ad", label="Stage 2: Damage Prior Uncertainty", alpha=0.85, edgecolor="black")
    
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"B{b}" for b in blocks], fontsize=9, fontweight="bold")
    ax2.set_ylabel("Share of Total Yield Loss Variance (%)", fontsize=11, fontweight="bold")
    ax2.set_title("B. Uncertainty Variance Decomposition\n(Disease Weather vs. Literature Prior)", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 100)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.legend(loc="lower right", framealpha=0.9, fontsize=8.5)
    
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)


def run_phase6_yield_loss(
    meta_table_path: str = "data/raw/literature_damage_meta_table_PLACEHOLDER_UNVERIFIED.csv",
    feature_set: str = "F2",
    y_healthy_t_ha: float = 5.0,
    n_draws: int = 1000,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Execute Phase 6 Stage 2 Pipeline with Scenario Sensitivity Analysis.
    """
    res_dir = Path("results")
    res_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*70)
    print("PHASE 6: PROVISIONAL YIELD LOSS SENSITIVITY ANALYSIS (SLOPE 0.2 - 0.8)")
    print("="*70)
    
    # 1. Load feature dataset and compute Stage 1 honest predictions
    print(f"[1/4] Computing Stage 1 honest season-blocked predictions ({feature_set})...")
    df_feat, feat_cols = load_feature_set(feature_set)
    stage1_res = run_stage1_out_of_block_predictions(
        df_feat, feature_cols=feat_cols, target_col="PDI", random_state=random_state
    )
    
    # 2. Run Headline Sensitivity Scenarios (Slopes 0.2, 0.4, 0.6, 0.8)
    print("[2/4] Running Headline Scenario Sensitivity Analysis across slopes [0.2, 0.4, 0.6, 0.8]...")
    sensitivity_df = run_slope_sensitivity_scenarios(
        df_feat, stage1_res, slopes=[0.2, 0.4, 0.6, 0.8], y_healthy_t_ha=y_healthy_t_ha
    )
    sens_path = res_dir / "yield_loss_sensitivity_scenarios.csv"
    sensitivity_df.to_csv(sens_path, index=False)
    
    # 3. Load placeholder meta-table and fit for provisional uncertainty propagation
    print(f"[3/4] Loading PLACEHOLDER meta-table for provisional variance decomposition...")
    df_meta = load_meta_table(meta_table_path)
    meta_fit = fit_random_effects_meta_regression(df_meta, severity_metric="PDI", fit_intercept=True)
    
    mc_res = run_monte_carlo_yield_loss_propagation(
        df_feat, stage1_res, meta_fit,
        y_healthy_t_ha=y_healthy_t_ha, n_draws=n_draws, random_state=random_state
    )
    df_sum = mc_res["summary_table"]
    table_csv = res_dir / "yield_loss_table.csv"
    df_sum.to_csv(table_csv, index=False)
    
    # 4. Generate Figure 7 and markdown summary
    print("[4/4] Generating Figure 7 and Provisional Markdown Summary...")
    fig_path = plot_figure7_yield_loss_uncertainty(mc_res, sensitivity_df, "results/fig7_yield_loss_uncertainty.png")
    
    summary_md = res_dir / "phase6_yield_loss_summary.md"
    
    # Compute scenario means by season
    sens_kharif = sensitivity_df[sensitivity_df["season"] == "Kharif"]
    sens_rabi = sensitivity_df[sensitivity_df["season"] == "Rabi"]
    
    md_content = f"""# Phase 6 Stage 2 Yield-Loss Modeling (PROVISIONAL SENSITIVITY ANALYSIS — NOT FOR CITATION)

> [!WARNING]
> **PROVISIONAL STATUS & UNVERIFIED META-TABLE:**  
> The base dataset (Selvaraj et al., 2026) has **zero yield data**. The empirical records previously in `literature_damage_meta_table_template.csv` were reconstructed from memory of general literature ranges and were **NOT verified by DOI, page, or table numbers**. They are relabelled as `PLACEHOLDER_UNVERIFIED`. All quantitative outputs in this document are **provisional scenario demonstrations and not for citation**.

---

## 1. Primary Result: Scenario Sensitivity Analysis Across Assumed Damage Slopes (0.2–0.8)

Instead of relying on unverified literature coefficients, we evaluate yield loss across the agronomically plausible literature envelope of damage slopes $\\beta_1 \\in [0.2, 0.4, 0.6, 0.8]$ (where $\\beta_1 = 0.5$ denotes $0.5\\%$ relative yield loss per $1\\%$ terminal PDI), assuming healthy potential yield $Y_{{\\text{{healthy}}}} = {y_healthy_t_ha:.1f}\\text{{ t/ha}}$.

### Season-Blocked Scenario Summary Table:
{sensitivity_df[['block', 'year', 'season', 'cultivar', 'terminal_pdi_obs', 'terminal_pdi_pred_oob', 'loss_pct_slope_0.2', 'loss_pct_slope_0.4', 'loss_pct_slope_0.6', 'loss_pct_slope_0.8']].to_markdown(index=False)}

### Seasonal Scenario Averages:
- **Kharif (Cultivar ADT 43; Mean Terminal PDI: 21.4%):**
  - $\\beta_1 = 0.2$: **{sens_kharif['loss_pct_slope_0.2'].mean():.2f}%** loss ({sens_kharif['loss_tha_slope_0.2'].mean():.2f} t/ha)
  - $\\beta_1 = 0.4$: **{sens_kharif['loss_pct_slope_0.4'].mean():.2f}%** loss ({sens_kharif['loss_tha_slope_0.4'].mean():.2f} t/ha)
  - $\\beta_1 = 0.6$: **{sens_kharif['loss_pct_slope_0.6'].mean():.2f}%** loss ({sens_kharif['loss_tha_slope_0.6'].mean():.2f} t/ha)
  - $\\beta_1 = 0.8$: **{sens_kharif['loss_pct_slope_0.8'].mean():.2f}%** loss ({sens_kharif['loss_tha_slope_0.8'].mean():.2f} t/ha)
- **Rabi (Cultivar BPT 5204; Mean Terminal PDI: 46.4%):**
  - $\\beta_1 = 0.2$: **{sens_rabi['loss_pct_slope_0.2'].mean():.2f}%** loss ({sens_rabi['loss_tha_slope_0.2'].mean():.2f} t/ha)
  - $\\beta_1 = 0.4$: **{sens_rabi['loss_pct_slope_0.4'].mean():.2f}%** loss ({sens_rabi['loss_tha_slope_0.4'].mean():.2f} t/ha)
  - $\\beta_1 = 0.6$: **{sens_rabi['loss_pct_slope_0.6'].mean():.2f}%** loss ({sens_rabi['loss_tha_slope_0.6'].mean():.2f} t/ha)
  - $\\beta_1 = 0.8$: **{sens_rabi['loss_pct_slope_0.8'].mean():.2f}%** loss ({sens_rabi['loss_tha_slope_0.8'].mean():.2f} t/ha)

---

## 2. Essential Agronomic Confounding: Season $\\equiv$ Cultivar Genetics

> [!CAUTION]
> **Season is perfectly confounded with Cultivar:**
> - In Kharif (Kuruvai), the trial grew **ADT 43** (short duration, ~110 days, moderate resistance).
> - In Rabi (Samba/Thaladi), the trial grew **BPT 5204** (medium/long duration, ~140–150 days, highly susceptible check).
> 
> Therefore, **no claim can be made that the Kharif vs. Rabi disease or yield-loss gap is caused by weather or moisture alone.** Cultivar genetics, crop phenology, and northeast monsoon moisture are structurally entangled.

---

## 3. Statistical Diagnosis: MixedLM Slope SE ($0.0155$) with $\\tau^2 = 40.1$

A technical diagnosis was conducted on the earlier mixed linear model output (`MixedLM` on the 12-row placeholder):
1. **Model Specification:** `yield_loss_pct ~ severity_val` with `groups = study_id`.
2. **Structural Restriction:** In statsmodels `MixedLM`, specifying `groups` without `re_formula` fits a **random intercept ONLY**:
   $$YL_{{ij}} = (\\beta_0 + u_i) + \\beta_1 \\cdot PDI_{{ij}} + \\epsilon_{{ij}}, \\quad u_i \\sim \\mathcal{{N}}(0, \\tau^2), \\; \\epsilon_{{ij}} \\sim \\mathcal{{N}}(0, \\sigma^2)$$

   The large between-study variance ($\\tau^2 = 40.108$) was assigned entirely to the intercept.
3. **Slope SE Collapse:** The slope $\\beta_1$ was assumed to be **strictly fixed and identical across all 4 studies**. Because within-study residual variance was tiny ($\\text{{Scale}} = \\sigma^2 = 0.3284$), the standard error of the slope collapsed to:
   $$\\text{{SE}}(\\beta_1) \\approx \\sqrt{{\\frac{{\\sigma^2}}{{\\sum (x - \\bar{{x}})^2}}}} \\approx \\sqrt{{\\frac{{0.3284}}{{1370}}}} \\approx 0.0155$$
4. **Conclusion:** With only 4 studies and $N=12$, fitting a random slope is ill-conditioned, and assuming zero slope heterogeneity across studies severely understates parameter uncertainty.

---

## 4. Provisional Artifacts

- **Scenario Sensitivity Table:** `results/yield_loss_sensitivity_scenarios.csv`
- **Provisional Block Table:** `results/yield_loss_table.csv`
- **Provisional Figure 7:** `results/fig7_yield_loss_uncertainty.png`
"""
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write(md_content)
        
    print(f"\nPhase 6 sensitivity analysis complete:\n- {sens_path}\n- {table_csv}\n- {fig_path}\n- {summary_md}")
    return {
        "sensitivity_df": sensitivity_df,
        "fig_path": str(fig_path),
        "summary_path": str(summary_md)
    }


if __name__ == "__main__":
    run_phase6_yield_loss()
