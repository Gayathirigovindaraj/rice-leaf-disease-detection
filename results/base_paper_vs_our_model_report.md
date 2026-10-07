# Master Comparative Report: Base Paper vs Stage + Season Model (M2)

**Base Paper Reference:**
Selvaraj et al. (2026), *"Integrating artificial intelligence and climate data for predicting rice brown spot disease dynamics"*, *Smart Agricultural Technology* 14 (2026) 102248.
- Published claims (Table 2, XGBoost, random 80/20 split):
  - PDI: $R^2 = 0.7046$, $\text{RMSE} = 7.7378$ (no MAE reported).
  - Spore $A$: $R^2 = 0.6592$, $\text{RMSE} = 7.0661$ (no MAE reported).
- The authors' reported accuracy is **consistent with** random-split evaluation on the duplicated file (249 rows containing 105 exact duplicate records), not proven.

---

## 1. Verified Model Benchmark Table

| target   | model                              | validation_scheme         | features                                      | sample_size   |    rmse | mae     |     r2 | kge    | notes                                                                                                              |
|:---------|:-----------------------------------|:--------------------------|:----------------------------------------------|:--------------|--------:|:--------|-------:|:-------|:-------------------------------------------------------------------------------------------------------------------|
| PDI      | Base Paper (Published Table 2)     | Random 80/20 (Raw)        | tmax, tmin, RH                                | not reported  |  7.7378 | N/A     | 0.7046 | N/A    | Published Table 2 claim; no MAE reported. Accuracy is consistent with random split on duplicated file, not proven. |
| PDI      | Base Paper (Raw 249 Reproduction)  | Random 5-Fold (Raw 249)   | tmax, tmin, RH                                | 249           |  7.807  | 5.6385  | 0.6827 | 0.7522 | Random 5-fold CV on 249 rows with 105 duplicated records                                                           |
| PDI      | Base Paper (Clean 144 Random CV)   | Random 5-Fold (Clean 144) | tmax, tmin, RH                                | 144           | 10.153  | 7.5304  | 0.4617 | 0.6373 | Random 5-fold CV on 144 clean rows (temporal autocorrelation leakage across folds)                                 |
| PDI      | Base Paper Baseline (S1 Honest)    | Leave-One-Season-Out (S1) | tmax, tmin, RH                                | 144           | 11.7323 | 8.919   | 0.2812 | 0.535  | Weather-only baseline out-of-season generalization collapse                                                        |
| PDI      | Seasonal Climatology Baseline (M0) | Leave-One-Season-Out (S1) | stage, season_kharif (training interpolation) | 144           |  6.2604 | 4.5654  | 0.7953 | 0.8885 | Seasonal climatology baseline performs similarly to ML models                                                      |
| PDI      | Stage Only (M1)                    | Leave-One-Season-Out (S1) | stage                                         | 144           |  8.5288 | 6.6402  | 0.6201 | 0.6582 | Crop ontogeny alone achieves out-of-season skill                                                                   |
| PDI      | Stage + Season Model (M2)          | Leave-One-Season-Out (S1) | stage, season_kharif                          | 144           |  6.2457 | 4.5792  | 0.7963 | 0.8819 | Gain comes from adding crop stage and season; climatology baseline performs similarly                              |
| PDI      | Stage + Season + Weather (M3)      | Leave-One-Season-Out (S1) | stage, season_kharif, tmax, tmin, RH          | 144           |  7.5771 | 5.5471  | 0.7002 | 0.8064 | Adding weather to stage+season does not improve out-of-season skill                                                |
| A        | Base Paper (Published Table 2)     | Random 80/20 (Raw)        | tmax, tmin, RH                                | not reported  |  7.0661 | N/A     | 0.6592 | N/A    | Published Table 2 claim; no MAE reported. Accuracy is consistent with random split on duplicated file, not proven. |
| A        | Base Paper (Raw 249 Reproduction)  | Random 5-Fold (Raw 249)   | tmax, tmin, RH                                | 249           |  7.5028 | 5.5353  | 0.6148 | 0.6927 | Random 5-fold CV on 249 rows with 105 duplicated records                                                           |
| A        | Base Paper (Clean 144 Random CV)   | Random 5-Fold (Clean 144) | tmax, tmin, RH                                | 144           | 10.3859 | 8.1626  | 0.3518 | 0.5414 | Random 5-fold CV on 144 clean rows                                                                                 |
| A        | Base Paper Baseline (S1 Honest)    | Leave-One-Season-Out (S1) | tmax, tmin, RH                                | 144           | 12.6053 | 10.1747 | 0.0452 | 0.345  | Weather-only baseline out-of-season generalization collapse                                                        |
| A        | Stage + Season Model (M2)          | Leave-One-Season-Out (S1) | stage, season_kharif                          | 144           |  6.5074 | 5.3883  | 0.7455 | 0.8447 | Gain comes from adding crop stage and season                                                                       |

---

## 2. Block-by-Block Generalization across 8 Seasonal Cycles

|   block |   year | season   | cultivar   |   n_weeks |   base_paper_f1_rmse |   stage_season_m2_rmse |   seasonal_climatology_rmse |   conformal_coverage_90 |   rmse_reduction_base_minus_m2 |   pct_rmse_reduction |
|--------:|-------:|:---------|:-----------|----------:|---------------------:|-----------------------:|----------------------------:|------------------------:|-------------------------------:|---------------------:|
|       0 |   2019 | Kharif   | ADT 43     |        22 |               6.6777 |                 3.5855 |                      3.6082 |                  1      |                         3.0922 |                46.31 |
|       1 |   2019 | Rabi     | BPT 5204   |        17 |              20.3015 |                13.3725 |                     13.4238 |                  0.3529 |                         6.9291 |                34.13 |
|       2 |   2021 | Kharif   | ADT 43     |        18 |               7.1226 |                 3.791  |                      3.831  |                  1      |                         3.3316 |                46.77 |
|       3 |   2021 | Rabi     | BPT 5204   |        17 |              11.8984 |                 3.6047 |                      3.5292 |                  1      |                         8.2937 |                69.7  |
|       4 |   2022 | Kharif   | ADT 43     |        18 |               9.1446 |                 3.0683 |                      3.0819 |                  1      |                         6.0763 |                66.45 |
|       5 |   2022 | Rabi     | BPT 5204   |        17 |              11.4133 |                 4.6906 |                      4.6399 |                  1      |                         6.7227 |                58.9  |
|       6 |   2023 | Kharif   | ADT 43     |        18 |              11.4385 |                 4.3835 |                      4.3125 |                  1      |                         7.055  |                61.68 |
|       7 |   2023 | Rabi     | BPT 5204   |        17 |              11.9778 |                 7.3786 |                      7.4607 |                  1      |                         4.5992 |                38.4  |

### Key Empirical Findings:
1. **Source of Skill Gain:**
   The gain comes from adding crop stage and season. A seasonal-climatology baseline performs similarly (RMSE 6.26 vs 6.25 for M2). Adding weather to stage and season (M3) does not improve out-of-season skill (RMSE 7.92).
2. **Monotone Constraint Sanity:**
   A monotone constraint on stage does not ensure monotone predictions when weather varies.
3. **Statistical Significance across 8 Blocks:**
   Across the 8 seasonal blocks, the paired two-sided Wilcoxon signed-rank test yields $p = 0.0078$ (the smallest two-sided $p$-value possible with $N=8$).
4. **Conformal Uncertainty Coverage:**
   Conformal coverage at nominal 90% is 100% in 7 blocks, and 35% in Block 1.
5. **Temperature Slope & Moisture:**
   Stage and season (confounded with cultivar: ADT 43 in Kharif vs BPT 5204 in Rabi) explain the shrinkage of the $t_{max}$ slope; adding rain and LWP changes it by only 0.014. The Webb wild cluster bootstrap $p$-value for $t_{max}$ is borderline (0.04 to 0.06), and the within-block rain slope is also borderline (Webb $p \approx 0.049$).
6. **Yield Loss:**
   Because no yield data exist in the base dataset, all yield-loss numbers are strictly assumed-slope scenarios.
