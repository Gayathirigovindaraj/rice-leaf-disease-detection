# Master Result-File-to-Script Map

This document establishes the exact provenance and reproducibility link between every generated file in `results/` and its upstream generator script in `scripts/` or `src/`.

---

## 1. Complete Pipeline Execution Map

| Generator Script | Primary Output Files in `results/` | Scientific Objective / Scope |
|:---|:---|:---|
| **`scripts/compute_paper_windows_rainfall.py`** | `nasa_power_paper_windows_rainfall_alignment.csv`<br>`nasa_power_17w_rabi_alignment.csv` | Aligns package rainfall totals with NASA POWER daily precipitation over the exact calendar windows (Kharif: Apr–Jul, Rabi: Aug–Dec). |
| **`scripts/verify_rf_tmax.py`** | `seasonal_rf_tmax_verification_table.csv` | Confirms block-level meteorological totals: Kharif Tmax ($35.4–36.5^\circ\text{C}$), Rabi Tmax ($31.6–32.4^\circ\text{C}$), Kharif rain ($90–220\text{ mm}$), Rabi rain ($815–1,952\text{ mm}$). |
| **`scripts/print_block_boundaries.py`** | Console stdout / audit log | Verifies exact temporal boundaries, calendar start/end, and weekly transition counts per block ($N=144$ total rows, $N=136$ delta transitions). |
| **`scripts/run_reproduction_500_seeds.py`** | `reproduction_500_seeds_summary.json`<br>`reproduction_raw_249_500_seeds_r2.csv` | 500-seed Monte Carlo replication of the published random-split benchmark (Selvaraj et al., 2026), proving mean $R^2 \approx 0.69$ for PDI and $0.66$ for Spore $A$. |
| **`scripts/run_webb_wild_cluster_bootstrap.py`** | `webb_wild_cluster_bootstrap_table.csv`<br>`tmax_nested_specs_table.csv` | Canonical Webb 6-point wild cluster bootstrap ($B=9999$) for Specs 1–5 on $t_{max}$, reporting Monte Carlo SEs and labeling Specs 3–5 borderline ($p \approx 0.04–0.06$). |
| **`scripts/diagnose_delta_pdi_clustering.py`** | Console diagnosis / provenance record | Derives residual ICC ($0.075$), cluster scores $S_g$, mathematical cause of omit-Block-1 SE ($0.00043$), and Webb bootstrap p-values ($0.049$). |
| **`scripts/run_delta_pdi_extended_battery.py`** | `delta_pdi_extended_battery_summary.json` | Comprehensive robustness checks on $\Delta PDI \sim RF_{lag1}$: LOBO slopes, outlier trimming ($RF \le 300\text{ mm}$), logarithmic rainfall, and nonlinear stage controls. |
| **`scripts/run_delta_pdi_tests.py`** | `delta_pdi_rf_lag1_statistical_tests.json`<br>`delta_pdi_rf_lag1_statistical_tests.csv` | Within-block permutation test (10,000 reps) and block-bootstrap resampling (2,000 reps) on $\Delta PDI \sim RF_{lag1}$ showing non-causal association. |
| **`scripts/run_delta_pdi_fixed_effects.py`** | `delta_pdi_fixed_effects_summary.json`<br>`delta_pdi_fixed_effects_table.csv` | Four nested within-block fixed-effects models testing whether within-season rainfall shocks drive disease acceleration beyond stage and season. |
| **`scripts/run_rainfall_sensitivity.py`** | `rainfall_sensitivity_summary.json`<br>`rainfall_sensitivity_specs_table.csv` | Tests robustness across 8 rainfall specification variations (cumulative rain, rain-days, threshold indicators, interaction terms). |
| **`scripts/run_compact_f3_benchmark.py`** | `f3_compact_benchmark_table.csv` | Benchmarks Ridge, Random Forest, XGBoost, and Monotone XGBoost on the compact 17-feature set under honest S1 season-blocked CV. |
| **`scripts/run_detrended_and_bootstrap_500.py`** | `detrended_and_bootstrap_500_summary.json` | Calculates within-block detrended predictive skill and runs a 500-iteration block bootstrap on the S0–S1 leakage gap. |
| **`scripts/run_nested_tuning_and_original_stage.py`** | `nested_tuning_m1_m2_m3_table.csv`<br>`nested_tuning_m1_m2_m3_details.json`<br>`m2_vs_m3_paired_block_table.csv`<br>`no_2019_nested_tuning_table.csv`<br>`no_2019_specs_3_to_5_tmax_table.csv` | Evaluates M1 ($0.7035$), M2 ($0.7880$), M3 ($0.6726$) under inner blocked CV, seasonal climatology baseline ($0.7953$), paired M2 vs M3 comparison, and no-2019 subset. |
| **`scripts/independent_check.py`** | `independent_check_summary.csv` | Independent verification of Stage 1 headline numbers: seasonal climatology ($0.7953$), M1 Stage ($0.7035$), M2 Stage + Season ($0.7880$), M3 Stage + Season + Weather ($0.6726$). |
| **`scripts/run_single_learner_variance_decomp.py`** | `nested_variance_decomp_fixed_learner.json`<br>`nested_variance_decomp_PDI_fixed_xgb.csv`<br>`nested_variance_decomp_A_fixed_xgb.csv` | Single-learner nested variance decomposition tracking incremental $R^2$ across nested models: Stage ($70.35\%$), Stage + Season ($78.80\%$), Stage + Season + Weather ($67.26\%$). |
| **`scripts/run_three_tier_leakage.py`** | `three_tier_leakage_table.csv`<br>`three_tier_leakage_with_ci.json`<br>`leakage_gap_table.csv` | Deconstructs compound leakage into: Tier 1 (Raw duplicated), Tier 2 (Clean de-duplicated S0), Tier 3 (Blocked S1 CV), with 1,000-rep bootstrap CIs. |
| **`scripts/run_per_block_and_lobo_sensitivity.py`** | `per_block_s1_skill_table.csv`<br>`leave_one_block_out_sensitivity_table.csv`<br>`sensitivity_no_2019_blocks_table.csv`<br>`per_block_and_lobo_sensitivity_summary.json` | Evaluates per-block out-of-fold skill, LOBO sensitivity across all 8 block omissions, and the 2021–2023 subset ($N=105$, excluding 2019). |
| **`scripts/run_date_alignment_cross_correlation.py`** | `date_alignment_cross_correlation_table.csv`<br>`date_alignment_power_rainfall_regression_table.csv`<br>`date_alignment_and_power_rainfall_summary.json` | Cross-correlates weekly station temperature with NASA POWER daily temperature across week offsets, validates year/season labels, and re-estimates within-block $\Delta PDI$ slope using NASA POWER rainfall. |
| **`src/analysis.py`** | `fig3_ale_tmax_f1_vs_f3.png`<br>`fig4_tmax_nested_coefficients.png`<br>`phase5_sign_test_summary.md` | Generates Accumulated Local Effects (ALE) comparison, nested OLS coefficients forest plot, and detrended partial correlations. |
| **`src/uncertainty.py`** | `uncertainty_metrics_table.csv`<br>`fig5_calibration_coverage.png` | Out-of-block conformal prediction intervals (MAPIE LeaveOneGroupOut), PICP coverage, interval width, and calibration curves. |
| **`scripts/stamp_provenance_and_metadata.py`** | `provenance_and_audit_manifest.json` | Verifies SHA-256 data hashes, logs execution timestamps, and binds results to git commit SHA. |

---

## 2. Provisional Stage 2 Files (Phase 6 — Not for Citation)

| File | Status | Notes |
|:---|:---:|:---|
| `results/phase6_yield_loss_summary.md` | **PROVISIONAL** | Unverified placeholder literature damage meta-table. Scenario sensitivity demonstration only. |
| `results/yield_loss_table.csv` | **PROVISIONAL** | Estimated across assumed damage slopes ($0.2–0.8$). Not empirical. |
| `results/yield_loss_sensitivity_scenarios.csv` | **PROVISIONAL** | Envelope sensitivity analysis across hypothetical damage functions. |
| `results/fig7_yield_loss_uncertainty.png` | **PROVISIONAL** | Monte Carlo propagation of disease uncertainty through assumed damage slope. |
