# Phase 6 Stage 2 Yield-Loss Modeling (PROVISIONAL SENSITIVITY ANALYSIS — NOT FOR CITATION)

> [!WARNING]
> **PROVISIONAL STATUS & UNVERIFIED META-TABLE:**  
> The base dataset (Selvaraj et al., 2026) has **zero yield data**. The empirical records previously in `literature_damage_meta_table_template.csv` were reconstructed from memory of general literature ranges and were **NOT verified by DOI, page, or table numbers**. They are relabelled as `PLACEHOLDER_UNVERIFIED`. All quantitative outputs in this document are **provisional scenario demonstrations and not for citation**.

---

## 1. Primary Result: Scenario Sensitivity Analysis Across Assumed Damage Slopes (0.2–0.8)

Instead of relying on unverified literature coefficients, we evaluate yield loss across the agronomically plausible literature envelope of damage slopes $\beta_1 \in [0.2, 0.4, 0.6, 0.8]$ (where $\beta_1 = 0.5$ denotes $0.5\%$ relative yield loss per $1\%$ terminal PDI), assuming healthy potential yield $Y_{\text{healthy}} = 5.0\text{ t/ha}$.

### Season-Blocked Scenario Summary Table:
|   block |   year | season   | cultivar   |   terminal_pdi_obs |   terminal_pdi_pred_oob |   loss_pct_slope_0.2 |   loss_pct_slope_0.4 |   loss_pct_slope_0.6 |   loss_pct_slope_0.8 |
|--------:|-------:|:---------|:-----------|-------------------:|------------------------:|---------------------:|---------------------:|---------------------:|---------------------:|
|       0 |   2019 | Kharif   | ADT 43     |              28.45 |                 14.8622 |                 2.97 |                 5.94 |                 8.92 |                11.89 |
|       1 |   2019 | Rabi     | BPT 5204   |              45.87 |                 46.2544 |                 9.25 |                18.5  |                27.75 |                37    |
|       2 |   2021 | Kharif   | ADT 43     |              14.06 |                 22.5348 |                 4.51 |                 9.01 |                13.52 |                18.03 |
|       3 |   2021 | Rabi     | BPT 5204   |              46.54 |                 45.2098 |                 9.04 |                18.08 |                27.13 |                36.17 |
|       4 |   2022 | Kharif   | ADT 43     |              22.87 |                 19.4009 |                 3.88 |                 7.76 |                11.64 |                15.52 |
|       5 |   2022 | Rabi     | BPT 5204   |              49.56 |                 39.3561 |                 7.87 |                15.74 |                23.61 |                31.48 |
|       6 |   2023 | Kharif   | ADT 43     |              20.31 |                 19.1129 |                 3.82 |                 7.65 |                11.47 |                15.29 |
|       7 |   2023 | Rabi     | BPT 5204   |              43.56 |                 45.7859 |                 9.16 |                18.31 |                27.47 |                36.63 |

### Seasonal Scenario Averages:
- **Kharif (Cultivar ADT 43; Mean Terminal PDI: 21.4%):**
  - $\beta_1 = 0.2$: **3.79%** loss (0.19 t/ha)
  - $\beta_1 = 0.4$: **7.59%** loss (0.38 t/ha)
  - $\beta_1 = 0.6$: **11.39%** loss (0.57 t/ha)
  - $\beta_1 = 0.8$: **15.18%** loss (0.76 t/ha)
- **Rabi (Cultivar BPT 5204; Mean Terminal PDI: 46.4%):**
  - $\beta_1 = 0.2$: **8.83%** loss (0.44 t/ha)
  - $\beta_1 = 0.4$: **17.66%** loss (0.88 t/ha)
  - $\beta_1 = 0.6$: **26.49%** loss (1.32 t/ha)
  - $\beta_1 = 0.8$: **35.32%** loss (1.77 t/ha)

---

## 2. Essential Agronomic Confounding: Season $\equiv$ Cultivar Genetics

> [!CAUTION]
> **Season is perfectly confounded with Cultivar:**
> - In Kharif (Kuruvai), the trial grew cultivar **ADT 43** (susceptible).
> - In Rabi (Samba/Thaladi), the trial grew cultivar **BPT 5204** (susceptible).
> 
> As stated in Selvaraj et al. (2026), both cultivars are susceptible to brown spot. Because cultivar choice switches completely between seasons, **no claim can be made that the Kharif vs. Rabi disease or yield-loss gap is caused by weather or moisture alone.** Cultivar genetics and seasonal weather are structurally entangled.


---

## 3. Statistical Diagnosis: MixedLM Slope SE ($0.0155$) with $\tau^2 = 40.1$

A technical diagnosis was conducted on the earlier mixed linear model output (`MixedLM` on the 12-row placeholder):
1. **Model Specification:** `yield_loss_pct ~ severity_val` with `groups = study_id`.
2. **Structural Restriction:** In statsmodels `MixedLM`, specifying `groups` without `re_formula` fits a **random intercept ONLY**:
   $$YL_{ij} = (\beta_0 + u_i) + \beta_1 \cdot PDI_{ij} + \epsilon_{ij}, \quad u_i \sim \mathcal{N}(0, \tau^2), \; \epsilon_{ij} \sim \mathcal{N}(0, \sigma^2)$$

   The large between-study variance ($\tau^2 = 40.108$) was assigned entirely to the intercept.
3. **Slope SE Collapse:** The slope $\beta_1$ was assumed to be **strictly fixed and identical across all 4 studies**. Because within-study residual variance was tiny ($\text{Scale} = \sigma^2 = 0.3284$), the standard error of the slope collapsed to:
   $$\text{SE}(\beta_1) \approx \sqrt{\frac{\sigma^2}{\sum (x - \bar{x})^2}} \approx \sqrt{\frac{0.3284}{1370}} \approx 0.0155$$
4. **Conclusion:** With only 4 studies and $N=12$, fitting a random slope is ill-conditioned, and assuming zero slope heterogeneity across studies severely understates parameter uncertainty.

---

## 4. Provisional Artifacts

- **Scenario Sensitivity Table:** `results/yield_loss_sensitivity_scenarios.csv`
- **Provisional Block Table:** `results/yield_loss_table.csv`
- **Provisional Figure 7:** `results/fig7_yield_loss_uncertainty.png`
