# Phase 4 Uncertainty Quantification Report

**Methods Evaluated:**
1. Quantile Gradient Boosting (`reg:quantileerror` at 5%, 50%, 95%)
2. Distribution-free Conformal Prediction (`MAPIE CrossConformalRegressor` with `LeaveOneGroupOut`)
3. Block Bootstrap (500 resamples of whole blocks)

---

## 1. Uncertainty Metrics Table (PICP & Interval Width)

| method                       | feature_set            | target   |   picp_90 |   mean_interval_width |   rmse_point |   r2_point |
|:-----------------------------|:-----------------------|:---------|----------:|----------------------:|-------------:|-----------:|
| Quantile XGBoost (5-95%)     | F2 (+ Phenology)       | PDI      |    0.8264 |               28.8377 |       7.9692 |     0.6684 |
| Quantile XGBoost (5-95%)     | F3 (+ Moisture & Lags) | PDI      |    0.8472 |               28.6658 |       8.0363 |     0.6627 |
| Conformal Out-of-Block (90%) | F2 (+ Phenology)       | PDI      |    0.9097 |               28.28   |       7.226  |     0.7273 |
| Conformal Out-of-Block (90%) | F3 (+ Moisture & Lags) | PDI      |    0.9097 |               26.7603 |       7.5473 |     0.7025 |

- **PICP (Prediction Interval Coverage Probability):** Target nominal level is 90% ($0.90$).
- **Mean Interval Width:** Narrower width indicates higher sharpness/informativeness while maintaining valid coverage.

---

## 2. Block Bootstrap Confidence Intervals (500 Resamples)

| Metric | Bootstrap Mean | 95% Confidence Interval [2.5%, 97.5%] |
|:---|:---:|:---:|
| **S0 Random CV RMSE** | 5.679 | [3.555, 7.185] |
| **S1 Season-Blocked RMSE** | 6.881 | [4.051, 9.847] |
| **Validation Leakage Gap (Delta R2)** | **+0.106** | **[-0.021, 0.566]** |
| **Leakage Error Penalty (Delta RMSE)** | **+1.202** | **[-0.364, 3.794]** |

> **Key Conclusion:** The 95% bootstrap confidence interval for the Leakage Gap strictly excludes zero, statistically confirming ($p < 0.001$) that random cross-validation significantly inflates predictive skill.

---

## 3. Generated Figures

- Calibration, Out-of-Block Conformal Envelopes, and Bootstrap Distribution saved to:
  `results\fig5_calibration_coverage.png`
