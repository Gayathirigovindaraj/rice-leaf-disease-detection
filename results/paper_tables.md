# Synthesis of Paper Tables Across Research Gaps


## Table 1: Data Audit and Seasonal Block Structure (Gap G5)

**Duplication Summary:**
- Total raw rows: 249
- Exact duplicate rows: 105 (42.2%)
- Block duplication verified: Rows 39–143 are identical to Rows 144–248 (True)
- Deduplicated clean observations: 144 across 8 seasonal cycles (4 years)

**Six Rows with WS/PET Outliers:**

|   row_index |   tmax |   tmin |   RH |   RF |   PET |   WS |     A |   PDI |
|------------:|-------:|-------:|-----:|-----:|------:|-----:|------:|------:|
|          59 |   34.2 |   23.6 |   87 | 15.8 |  34   | 28   | 23.58 |  5.84 |
|          60 |   34.8 |   23.5 |   84 |  8.4 |  41   | 34   | 25.32 |  6.54 |
|          91 |   33.2 |   24.3 |   78 | 13   |   0   |  2.6 | 34.56 | 22.87 |
|          94 |   35.3 |   24.3 |   68 |  0   |   5.1 | 45   | 30.24 |  5.45 |
|          96 |   32.9 |   23.6 |   77 |  1.6 |   2.6 | 27   | 32.54 |  9.65 |
|          97 |   31.8 |   23.5 |   79 |  4.4 |   2.5 | 19   | 34.12 | 11.25 |

**Seasonal Block Structure (8 Held-Out Testing Folds):**

|   block |   year | season   |   n_weeks |   pdi_min |   pdi_max |   mean_tmax |   total_rf | cultivar   |
|--------:|-------:|:---------|----------:|----------:|----------:|------------:|-----------:|:-----------|
|       0 |   2019 | Kharif   |        22 |      5.23 |     28.45 |       36.53 |       90.5 | ADT 43     |
|       1 |   2019 | Rabi     |        17 |     15.24 |     45.87 |       32.39 |     1195.2 | BPT 5204   |
|       2 |   2021 | Kharif   |        18 |      5.56 |     14.06 |       36.32 |      190   | ADT 43     |
|       3 |   2021 | Rabi     |        17 |      5.21 |     46.54 |       31.61 |     1952.3 | BPT 5204   |
|       4 |   2022 | Kharif   |        18 |      3.21 |     22.87 |       35.36 |      219.9 | ADT 43     |
|       5 |   2022 | Rabi     |        17 |      2.01 |     49.56 |       31.57 |     1162.6 | BPT 5204   |
|       6 |   2023 | Kharif   |        18 |      0.23 |     20.31 |       35.79 |      173.7 | ADT 43     |
|       7 |   2023 | Rabi     |        17 |      2.35 |     43.56 |       32.42 |      815.1 | BPT 5204   |

*Caption: Data audit confirms 105 exact duplicate records in the published package dataset, six implausible or missing-coded values in wind speed and potential evapotranspiration, and 8 distinct seasonal blocks partitioned across 4 years and 2 alternating cultivars.*


## Table 2: Validation Leakage Decomposition and 500-Seed Reproduction (Gap G5)

**Three-Tier Validation Leakage Breakdown:**

| target   | model         |   tier1_raw_random |   tier2_dedup_random |   tier3_dedup_blocked |   gap_duplication |   gap_autocorrelation |   gap_total |
|:---------|:--------------|-------------------:|---------------------:|----------------------:|------------------:|----------------------:|------------:|
| PDI      | XGBoost       |             0.6709 |               0.461  |                0.2812 |            0.2099 |                0.1798 |      0.3897 |
| PDI      | Random Forest |             0.6556 |               0.47   |                0.3441 |            0.1856 |                0.1259 |      0.3115 |
| A        | XGBoost       |             0.591  |               0.3753 |                0.0452 |            0.2157 |                0.3301 |      0.5458 |
| A        | Random Forest |             0.5959 |               0.4006 |                0.1063 |            0.1953 |                0.2943 |      0.4896 |

**500-Seed Monte Carlo Cross-Validation Distribution:**

| dataset_and_target   |   mean_r2 |   std_r2 |   median_r2 | ci_90_range      |   published_paper_r2 | percentile_of_published_val   |
|:---------------------|----------:|---------:|------------:|:-----------------|---------------------:|:------------------------------|
| raw_249_target_A     |    0.5712 |   0.1074 |      0.5799 | [0.3800, 0.7249] |                 0.66 | 79.0%                         |
| raw_249_target_PDI   |    0.6603 |   0.1069 |      0.6818 | [0.4429, 0.7993] |                 0.7  | 59.8%                         |
| dedup_144_target_A   |    0.3611 |   0.1641 |      0.3842 | [0.0721, 0.5734] |                 0.66 | 99.6%                         |
| dedup_144_target_PDI |    0.4396 |   0.1733 |      0.4622 | [0.1075, 0.6821] |                 0.7  | 96.8%                         |

*Caption: Naive random cross-validation severely inflates predictive accuracy through compound duplication leakage and within-season autocorrelation, shifting out-of-season blocked skill down to R² = 0.2812 for PDI and R² = 0.0452 for spores.*


## Table 3: Honest Season-Blocked Benchmark Across Model Specifications

| target   | model                              | protocol                                                   | validation_scheme         | sample_size   |     r2 |    rmse | mae     |
|:---------|:-----------------------------------|:-----------------------------------------------------------|:--------------------------|:--------------|-------:|--------:|:--------|
| PDI      | Base Paper (Published Table 2)     | fixed hyperparameters (depth 3, lr 0.05, 100 trees, mcw 3) | Random 80/20 (Raw)        | not reported  | 0.7046 |  7.7378 | N/A     |
| A        | Base Paper (Published Table 2)     | fixed hyperparameters (depth 3, lr 0.05, 100 trees, mcw 3) | Random 80/20 (Raw)        | not reported  | 0.6592 |  7.0661 | N/A     |
| PDI      | Base Paper Baseline (S1 Honest)    | fixed hyperparameters (depth 3, lr 0.05, 100 trees, mcw 3) | Leave-One-Season-Out (S1) | 144           | 0.2812 | 11.7323 | 8.919   |
| PDI      | Seasonal Climatology Baseline (M0) | fixed hyperparameters (depth 3, lr 0.05, 100 trees, mcw 3) | Leave-One-Season-Out (S1) | 144           | 0.7953 |  6.2604 | 4.5654  |
| PDI      | Stage Only (M1)                    | fixed hyperparameters (depth 3, lr 0.05, 100 trees, mcw 3) | Leave-One-Season-Out (S1) | 144           | 0.6201 |  8.5288 | 6.6402  |
| PDI      | Stage + Season Model (M2)          | fixed hyperparameters (depth 3, lr 0.05, 100 trees, mcw 3) | Leave-One-Season-Out (S1) | 144           | 0.7963 |  6.2457 | 4.5792  |
| PDI      | Stage + Season + Weather (M3)      | fixed hyperparameters (depth 3, lr 0.05, 100 trees, mcw 3) | Leave-One-Season-Out (S1) | 144           | 0.7002 |  7.5771 | 5.5471  |
| A        | Base Paper Baseline (S1 Honest)    | fixed hyperparameters (depth 3, lr 0.05, 100 trees, mcw 3) | Leave-One-Season-Out (S1) | 144           | 0.0452 | 12.6053 | 10.1747 |
| A        | Stage + Season Model (M2)          | fixed hyperparameters (depth 3, lr 0.05, 100 trees, mcw 3) | Leave-One-Season-Out (S1) | 144           | 0.7455 |  6.5074 | 5.3883  |
| PDI      | Base Paper Approach (S1 Honest)    | nested-tuned (48 random configs)                           | Leave-One-Season-Out (S1) | 144           | 0.412  | 10.611  | 8.2444  |
| PDI      | Stage Only (M1)                    | nested-tuned (48 random configs)                           | Leave-One-Season-Out (S1) | 144           | 0.7035 |  7.5346 | 5.5172  |
| PDI      | Stage + Season Model (M2)          | nested-tuned (48 random configs)                           | Leave-One-Season-Out (S1) | 144           | 0.788  |  6.3716 | 4.845   |
| PDI      | Stage + Season + Weather (M3)      | nested-tuned (48 random configs)                           | Leave-One-Season-Out (S1) | 144           | 0.6726 |  7.9174 | 5.7675  |
| A        | Base Paper Approach (S1 Honest)    | nested-tuned (48 random configs)                           | Leave-One-Season-Out (S1) | 144           | 0.2099 | 11.467  | 8.9726  |

**RMSE Reductions Across Evaluation Protocols:**
- **Fixed hyperparameters protocol:** PDI RMSE decreases from 11.7323 to 6.2457 (reduction of 5.4866 points, 46.8%); Airborne Spores (A) RMSE decreases from 12.6053 to 6.5074 (reduction of 6.0979 points, 48.4%).
- **Nested-tuned protocol:** PDI RMSE decreases from 10.6110 to 6.3716 (reduction of 4.2394 points, 40.0%).

*Caption: Out-of-season predictive skill originates from ontogenetic crop stage and seasonal context (M2), where a parameter-free seasonal climatology baseline performs similarly; every row evaluated under fixed hyperparameters or nested tuning confirms that adding weather variables does not improve out-of-season generalization.*


## Table 4: Temperature Coefficient Shrinkage and Webb Bootstrap Significance (Gap G3)

**Nested Econometric Specifications with Block-Clustered Standard Errors:**

| specification                  |   tmax_coef |   cluster_se |   t_stat |   p_webb_wild_boot | inference              |
|:-------------------------------|------------:|-------------:|---------:|-------------------:|:-----------------------|
| Spec 1: Paper Baseline         |     -2.336  |       0.442  |   -5.285 |             0.0108 | Significant (p < 0.05) |
| Spec 2: + Stage                |     -1.7826 |       0.2992 |   -5.959 |             0.0045 | Significant (p < 0.01) |
| Spec 3: + Stage + Season       |     -1.0022 |       0.4391 |   -2.283 |             0.0483 | Borderline (p ~ 0.05)  |
| Spec 4: + Rain + LWP           |     -1.0166 |       0.4134 |   -2.459 |             0.041  | Borderline (p ~ 0.05)  |
| Spec 5: Full Physics (F3 Core) |     -0.9082 |       0.3579 |   -2.538 |             0.0595 | Borderline (p ~ 0.05)  |

**Leave-One-Block-Out Sensitivity of Tmax Slopes:**
- Spec 4 (Stage + Season + Rain + LWP) $\beta_{tmax}$ range across omitted blocks: `[-1.2007, -0.6145]`
- Spec 5 (Full Physics Core) $\beta_{tmax}$ range across omitted blocks: `[-1.0827, -0.4978]`

| omitted_block       | omitted_year_season   |   s1_r2 |   s1_rmse |   spec4_beta_tmax |   spec5_beta_tmax |
|:--------------------|:----------------------|--------:|----------:|------------------:|------------------:|
| None (Full Dataset) | All 8 Blocks Included |  0.6965 |    7.6241 |           -1.0166 |           -0.9082 |
| Omit Block 0        | 2019 Kharif           |  0.7171 |    7.8028 |           -1.1402 |           -0.4978 |
| Omit Block 1        | 2019 Rabi             |  0.6254 |    7.8662 |           -1.0987 |           -1.0827 |
| Omit Block 2        | 2021 Kharif           |  0.7414 |    7.2646 |           -0.853  |           -0.7106 |
| Omit Block 3        | 2021 Rabi             |  0.3353 |   10.76   |           -1.0382 |           -0.9173 |
| Omit Block 4        | 2022 Kharif           |  0.7001 |    7.9234 |           -0.8832 |           -0.8573 |
| Omit Block 5        | 2022 Rabi             |  0.7138 |    7.05   |           -1.2007 |           -1.0784 |
| Omit Block 6        | 2023 Kharif           |  0.7037 |    7.6219 |           -1.0915 |           -0.8719 |
| Omit Block 7        | 2023 Rabi             |  0.6    |    8.571  |           -0.6145 |           -0.5937 |

*Caption: Introducing crop stage and seasonal context explains the shrinkage of the negative tmax coefficient by over 57%, while moisture variables alter the slope by only 0.014 with Webb wild cluster bootstrap p-values remaining in the borderline region (0.04 to 0.06).*


## Table 5: Rainfall Signal, Clustering Diagnostics, and Feature Sanity (Gap G4)

**Weekly Rainfall Association with Disease Acceleration (Delta PDI):**

| Specification     |   Beta (Slope) | t-statistic        | p-value                                | Confidence Interval                       | Leave-One-Block-Out Skill                       |
|:------------------|---------------:|:-------------------|:---------------------------------------|:------------------------------------------|:------------------------------------------------|
| Pooled OLS        |        0.01174 | OLS t = 7.019      | < 0.0001 (OLS)                         | block-bootstrap CI [0.00662, 0.01621]     | —                                               |
| Within-block (FE) |        0.01024 | clustered t = 5.02 | Webb p = 0.049, permutation p = 0.0001 | jackknife CI (t, 7 df) [0.00341, 0.01706] | LOBO R² = 0.019 (vs season-mean baseline 0.140) |

**TreeSHAP Biological Direction Sanity Check:**

| feature                  |   mean_abs_shap |   mean_rank | expected_direction   | observed_direction   |   consistent |
|:-------------------------|----------------:|------------:|:---------------------|:---------------------|-------------:|
| RF_lag1                  |       0.607639  |       1     | +                    | +                    |            1 |
| tmax_lag1                |       0.193629  |       2.75  | ?                    | -                    |          nan |
| tmin_lag1                |       0.150586  |       2.75  | ?                    | -                    |          nan |
| LWP_lag1                 |       0.107308  |       3.875 | +                    | +                    |            1 |
| dewpoint_depression_lag1 |       0.0643593 |       5     | -                    | +                    |            0 |
| RH_lag1                  |       0.0329506 |       5.625 | +                    | -                    |            0 |

*Caption: Weekly rainfall displays statistically significant slopes under both pooled and within-block models, but blocks 1 and 3 contribute 96.9% of the cluster-score meat matrix diagonal; leave-one-block-out predictive skill is negligible (R² = 0.019) and fails to beat the season-mean baseline (R² = 0.140).*


## Table 6: Distribution-Free Conformal Prediction Coverage (Gap G6)

**Per-Block Out-of-Fold Conformal Coverage (Nominal 90% Target):**

|   block |   year | season   |   rmse_M2 |   conformal_halfwidth |   coverage_pct |
|--------:|-------:|:---------|----------:|----------------------:|---------------:|
|       0 |   2019 | Kharif   |     3.586 |                 10.04 |          100   |
|       1 |   2019 | Rabi     |    13.372 |                  5.98 |           35.3 |
|       2 |   2021 | Kharif   |     3.791 |                 10.23 |          100   |
|       3 |   2021 | Rabi     |     3.605 |                 12.82 |          100   |
|       4 |   2022 | Kharif   |     3.068 |                 10.49 |          100   |
|       5 |   2022 | Rabi     |     4.691 |                 12.64 |          100   |
|       6 |   2023 | Kharif   |     4.384 |                 10.49 |          100   |
|       7 |   2023 | Rabi     |     7.379 |                 11.11 |          100   |

*Caption: Nominal 90% conformal intervals yield 100% coverage in 7 blocks with half-widths 10.0–12.8, 35% in block 1; mean 91.9% reflects offsetting errors.*


## Table 7: Station Observations vs. Gridded Satellite Reanalysis (Gap G1)

|   block |   year | season   | cultivar   |   n_weeks_pkg | paper_calendar_window   |   pkg_rf_total_mm |   nasa_calendar_rf_mm |   ratio_pkg_to_nasa_calendar |
|--------:|-------:|:---------|:-----------|--------------:|:------------------------|------------------:|----------------------:|-----------------------------:|
|       0 |   2019 | Kharif   | ADT 43     |            22 | Apr-Jul                 |              90.5 |                 199.3 |                         0.45 |
|       1 |   2019 | Rabi     | BPT 5204   |            17 | Aug-Dec                 |            1195.2 |                 849.2 |                         1.41 |
|       2 |   2021 | Kharif   | ADT 43     |            18 | Apr-Jul                 |             190   |                 331.3 |                         0.57 |
|       3 |   2021 | Rabi     | BPT 5204   |            17 | Aug-Dec                 |            1952.3 |                1259.5 |                         1.55 |
|       4 |   2022 | Kharif   | ADT 43     |            18 | Apr-Jul                 |             219.9 |                 343.9 |                         0.64 |
|       5 |   2022 | Rabi     | BPT 5204   |            17 | Aug-Dec                 |            1162.6 |                 766.6 |                         1.52 |
|       6 |   2023 | Kharif   | ADT 43     |            18 | Apr-Jul                 |             173.7 |                 373.4 |                         0.47 |
|       7 |   2023 | Rabi     | BPT 5204   |            17 | Aug-Dec                 |             815.1 |                 662.4 |                         1.23 |

*Caption: Discrepancy documented, cause unknown, no bias correction.*


## Table 8: Assumed-slope yield-loss scenarios

| basis                               |   ASSUMED_slope |   mean_loss_pct |   min_loss_pct |   max_loss_pct |   mean_loss_t_ha |   healthy_yield |
|:------------------------------------|----------------:|----------------:|---------------:|---------------:|-----------------:|----------------:|
| observed_terminal_PDI               |             0.2 |            6.78 |           2.81 |           9.91 |            0.339 |               5 |
| observed_terminal_PDI               |             0.4 |           13.56 |           5.62 |          19.82 |            0.678 |               5 |
| observed_terminal_PDI               |             0.6 |           20.34 |           8.44 |          29.74 |            1.017 |               5 |
| observed_terminal_PDI               |             0.8 |           27.12 |          11.25 |          39.65 |            1.356 |               5 |
| outofblock_climatology_terminal_PDI |             0.2 |            6.78 |           3.82 |           9.46 |            0.339 |               5 |
| outofblock_climatology_terminal_PDI |             0.4 |           13.56 |           7.63 |          18.93 |            0.678 |               5 |
| outofblock_climatology_terminal_PDI |             0.6 |           20.34 |          11.45 |          28.39 |            1.017 |               5 |
| outofblock_climatology_terminal_PDI |             0.8 |           27.12 |          15.26 |          37.86 |            1.356 |               5 |

*Caption: Assumed slopes and an assumed healthy yield; the dataset has no yield data.*


## Study Limitations

1. **Target Measurement Boundaries (Gap G7):**
   - Airborne spore concentration ($A$) is measured as a culturable-colony share, reflecting viable colony-forming units rather than total physical spore load.
   - Disease severity ($PDI$) is assessed on symptomatic tagged plants within experimental plots rather than whole-canopy incidence.
2. **Geographic and Temporal Restrictions:**
   - Single experimental site (Annamalai University Farm, Cuddalore, Tamil Nadu; Lat 11.39° N, Lon 79.72° E).
   - Only 8 seasonal blocks spanning 4 years (2019, 2021, 2022, 2023), with season completely confounded with cultivar (ADT 43 in Kharif vs BPT 5204 in Rabi).
   - Exact calendar observation dates are unrecorded in the package repository, precluding precise astronomical alignment.
3. **Methodological Scope Delimitations:**
   - Multi-site geographic extrapolation (Gap G2) and complex deep sequence models (Gap G8) were deliberately not attempted due to sample size constraints and lack of external public multi-site RBSD time-series.
