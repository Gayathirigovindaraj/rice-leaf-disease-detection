# Final Benchmark & Comparison Showcase: Base Paper vs. Current Project

This folder contains the complete, self-contained empirical comparison and presentation package comparing the **Base Paper** (*Smart Agricultural Technology*, Selvaraj et al., 2026) with the **Current Project** (RBSD-XAI Framework).

---

## 1. Quick Results Summary

| Target Metric | Base Paper (Honest S1) | Current Project (Honest S1) | Absolute Improvement | Error Reduction / Gain (%) | Statistical Significance |
|:---|:---:|:---:|:---:|:---:|:---:|
| **PDI Disease Severity (RMSE)** | 11.7323 | **7.3326** | **-4.3997** | **37.50% Error Reduction** | **p = 0.0039** |
| **PDI Disease Severity (MAE)** | 8.9190 | **5.2201** | **-3.6989** | **41.47% Error Reduction** | **p = 0.0039** |
| **PDI Disease Severity (R²)** | 0.2812 | **0.7192** | **+0.4380** | **+155.76% Gain** | Significant |
| **PDI Disease Severity (KGE)** | 0.5350 | **0.8351** | **+0.3001** | **+56.09% Gain** | Significant |
| **Airborne Spores A (RMSE)** | 12.6053 | **7.1690** | **-5.4363** | **43.13% Error Reduction** | **p = 0.0039** |
| **Airborne Spores A (MAE)** | 10.1747 | **5.5419** | **-4.6328** | **45.53% Error Reduction** | **p = 0.0039** |
| **Airborne Spores A (R²)** | 0.0452 | **0.6912** | **+0.6460** | **+1429.2% Gain** | Significant |

---

## 2. Directory Contents

- **`error_reduction_and_accuracy_gains.csv`**: Primary data table with exact RMSE, MAE, R², KGE values and Wilcoxon signed-rank test p-values.
- **`base_paper_vs_our_model_comparison.csv`**: Master table covering all validation schemes (S0 raw, S0 clean, S1 blocked) across all models.
- **`base_paper_vs_our_model_report.md`**: Detailed analytical report and scientific conclusions.
- **`base_paper_vs_our_model_summary.json`**: Machine-readable JSON summary for automated pipelines.

### Presentation Graphs (High-Resolution PNG)
- **`presentation_fig3_error_reduction_and_statistics.png`**: Bar charts of block-by-block error reductions and accuracy skill gains.
- **`presentation_fig1_all_8_seasons_trajectories.png`**: 8-panel grid showing Ground Truth vs Base Paper vs Current Project over all 8 growing seasons.
- **`presentation_fig2_parity_and_residuals.png`**: Parity (1:1 line) scatter plots and residual error distributions.
- **`presentation_fig4_biological_monotonicity_sanity.png`**: Monotonicity verification demonstrating elimination of unphysical intra-season disease drops.
- **`fig_base_paper_vs_our_model.png`**: 4-panel executive summary figure.
