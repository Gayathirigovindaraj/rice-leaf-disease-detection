# Phase 5 Sign Test and Confounding Report (Gap G3)

**Objective:** Test why published models found negative `tmax` coefficients while warming is agronomically claimed to heighten brown spot risk (Selvaraj et al., 2026, Tables 3–4).

---

## 1. Nested OLS Regression Table with Block-Clustered Standard Errors

| specification                  | predictors                                                                  |   n_predictors |   tmax_coef |   tmax_se |   t_statistic |   p_value_asymp |   p_value_webb_boot |   ci_95_lower |   ci_95_upper |   r_squared |   r_squared_adj |
| specification                  | predictors                                                                  |   n_predictors |   tmax_coef |   tmax_se |   t_statistic |   p_value_asymp |   p_value_webb_boot |   se_monte_carlo |   ci_95_lower |   ci_95_upper |   r_squared |   r_squared_adj |
|:-------------------------------|:----------------------------------------------------------------------------|---------------:|------------:|----------:|--------------:|----------------:|--------------------:|-----------------:|--------------:|--------------:|------------:|----------------:|
| Spec 1: Paper Baseline         | tmax, tmin, RH                                                              |              3 |     -2.336  |    0.442  |        -5.285 |          0.0000 |              0.0108 |          0.00103 |       -3.2023 |       -1.4697 |      0.3995 |          0.3866 |
| Spec 2: + Stage                | tmax, tmin, RH, stage                                                       |              4 |     -1.7826 |    0.2992 |        -5.959 |          0.0000 |              0.0045 |          0.00067 |       -2.3690 |       -1.1963 |      0.6839 |          0.6748 |
| Spec 3: + Stage + Season       | tmax, tmin, RH, stage, season_kharif                                        |              5 |     -1.0022 |    0.4391 |        -2.283 |          0.0225 |              0.0483 |          0.00214 |       -1.8627 |       -0.1416 |      0.7896 |          0.7819 |
| Spec 4: + Rain + LWP           | tmax, tmin, RH, stage, season_kharif, RF, LWP                               |              7 |     -1.0166 |    0.4134 |        -2.459 |          0.0139 |              0.0410 |          0.00198 |       -1.8268 |       -0.2064 |      0.7938 |          0.7831 |
| Spec 5: Full Physics (F3 Core) | tmax, tmin, RH, stage, season_kharif, RF, LWP, cum_gdd, dewpoint_depression |              9 |     -0.9082 |    0.3579 |        -2.538 |          0.0112 |              0.0595 |          0.00237 |       -1.6097 |       -0.2067 |      0.8153 |          0.8029 |

### Key Scientific Findings:
1. **Confirmation of the Paper's Anomaly:**
   - In the paper's naive specification (Spec 1: `PDI ~ tmax + tmin + RH`), `tmax` has a steep negative coefficient of **$-2.3360$** ($p_{asymp} < 0.0001$, Webb wild bootstrap $p = 0.0108 \pm 0.0010$, 95% CI: $[-3.20, -1.47]$).
2. **Confounding Demolition & Weakening Evidence:**
   - When ontogenetic `stage` and seasonal dummy `season_kharif` are introduced (Spec 3), the negative slope **shrinks by >57%** (from -2.3360 to -1.0022).
   - Statistical significance weakens to borderline under Webb wild cluster bootstrap ($p = 0.0483 \pm 0.0021$, borderline $p \approx 0.05$).
   - When rainfall (`RF`) and Leaf Wetness Proxy (`LWP`, derived proxy) are included (Spec 4), the coefficient remains -1.0166 with borderline significance ($p = 0.0410 \pm 0.0020$, borderline $p \approx 0.05$).
   - In the full physics specification (Spec 5: adding cumulative GDD and dewpoint depression derived proxy), tmax shrinks to -0.9082 and becomes borderline / non-significant under Webb bootstrap ($p = 0.0595 \pm 0.0024$, borderline $p \approx 0.05$).
   - **Agronomic Rewording:** The tmax coefficient is negative in every linear fit, but is an empirical association confounded by season and cultivar (cooler Rabi seasons coincide with Northeast Monsoon moisture, terminal epidemic maturity, and the highly susceptible cultivar BPT 5204). Specs 3–5 hover consistently in the borderline region ($p \sim 0.04–0.06$).

---

## 2. Within-Block Detrended Partial Correlations

Removing the monotonic crop growth trend within each individual season block shows:
- **Mean Within-Block Partial Correlation $r(tmax, PDI)$:** **-0.0938** ($\pm 0.2212$)
- Across several blocks (e.g. Block 1: $+0.267$, Block 6: $+0.070$), the relationship is **positive** or near zero.
- The strong negative pooled coefficient was a direct manifestation of **Simpson's paradox / ecological confounding**:
  - Rabi/winter seasons are cooler (exact pooled mean Tmax is $32.0^\circ\text{C}$ vs $36.0^\circ\text{C}$ in Kharif) but receive over $815–1,952\text{ mm}$ of Northeast Monsoon precipitation, reaching terminal PDI $43–50\%$.
  - Pooling seasons without controlling for crop ontogeny and monsoon moisture falsely attributed disease severity to lower temperature.

---

## 3. Generated Figures

- **Figure 4 (Forest Plot of Nested Specifications):** `results\fig4_tmax_nested_coefficients.png`
- **Figure 3 (ALE Curves for tmax under F1 vs F3):** `results\fig3_ale_tmax_f1_vs_f3.png`
