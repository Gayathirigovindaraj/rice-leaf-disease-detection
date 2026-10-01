# RBSD Explainable Forecasting and Yield-Loss Pipeline: Execution Plan

> **How to use this file:** Paste it into your chatbot, then say: *"Follow this plan. Start at Phase 0 and do one phase at a time. After each phase, show me the code, the outputs, and any assumption you made, then wait for my confirmation."*

---

## 0. Role and rules for the assistant

You are helping me build a research pipeline for a Q1-journal paper on **rice brown spot disease (RBSD, *Bipolaris oryzae*) forecasting with explainable AI and yield-loss estimation for India**.

Rules:
1. Work phase by phase. Do not skip ahead.
2. Write runnable Python 3.10+ code, modular, config-driven, with fixed random seeds.
3. **Never invent data, column names, or literature coefficients.** If something is unknown, inspect the data or ask me. Yield-loss coefficients must come from a literature table that I supply and verify.
4. **Never use random K-fold on the weekly time series for the main results.** Use season-blocked validation.
5. Fit scalers and imputers only inside the CV pipeline. Build lag features within each season block only.
6. Report negative or weak results honestly. Do not tune until a result looks good.
7. Save every table and figure to `results/` automatically.

---

## 1. Research problem and claim

**Base study:** Selvaraj et al. (2026), *Smart Agricultural Technology* 14, 102248. It trains models on a single site (Annamalai University, Cuddalore, Tamil Nadu; lat 11.39, lon 79.72) over about 4 years, with roughly 100 weekly observations. Inputs are tmax, tmin and RH. Targets are the aerospora share of *B. oryzae* (A) and the Percent Disease Index (PDI). It uses a random 80/20 split and 5-fold CV, then extrapolates to India under CMIP6.

**Research gaps to address (in priority order):**

| ID | Gap | Evidence in the paper |
|---|---|---|
| G5 | Validation leakage: random splits on autocorrelated, cumulative weekly series | PDI rises monotonically within each season (Fig. 7) |
| G3 | Possible seasonal confounding: negative tmax coefficients (Tables 3-4), yet warming is said to raise risk | Kharif and Rabi seasons differ in both temperature and crop stage |
| G4 | Missing key drivers: rainfall, leaf wetness, wind, phenology | The authors admit this in the limitations |
| G6 | No uncertainty quantification | Single point estimates |
| G1 | Station-to-grid mismatch (station RH about 80-90% vs ERA5-Land about 50-80%) | Fig. 6 |
| Yield | No yield-loss link and no explanations beyond one SHAP plot | Not in the paper |

**Target claim:**
> An explainable, uncertainty-propagating pipeline that links weather to RBSD severity and to yield loss, validated with season-blocked tests, with stability-checked and physically-sanity-checked explanations and actionable counterfactual advisories.

Multi-site transfer across India is **out of scope** for now, because no public multi-site RBSD series exists. Treat it as future work or as clearly labelled hypotheses.

---

## 2. Architecture

```
Weather + phenology ──► Stage 1: Disease model ──► PDI / AUDPC (with intervals)
                                                        │
Damage function (literature) ───────────────────────────▼
                                          Stage 2: Yield-loss model
                                                        │
                                                        ▼
        XAI layer: global, local, stability, counterfactual, farmer-level rules
```

---

## 3. Project structure

```
rbsd-xai/
├── data/raw/            # rbsdPredict export, ERA5-Land / NASA POWER downloads
├── data/processed/
├── src/
│   ├── data_io.py       # load, merge, QC
│   ├── features.py      # lags, phenology, leaf-wetness proxy
│   ├── cv.py            # blocked splitters
│   ├── models.py        # OLS/ridge, RF, XGB, XGB-monotone, logistic ODE
│   ├── uncertainty.py   # quantile + conformal + block bootstrap
│   ├── metrics.py       # RMSE, MAE, R2, NSE, KGE, PICP, width
│   ├── analysis.py      # leakage gap, sign test, stats tests
│   ├── yield_loss.py    # AUDPC, damage function, Monte Carlo propagation
│   ├── meta_table.py    # literature meta-table loader, random-effects fit
│   ├── xai.py           # SHAP, ALE, counterfactuals, surrogate tree, stability
│   └── advisory.py      # threshold rules to farmer-readable cards
├── configs/config.yaml
├── results/
└── run_all.py
```

---

## 4. Phases

### Phase 0: Data acquisition and audit

**Tasks**
1. Export the dataset from R:
   ```r
   devtools::install_github("AlsammanAlsamman/rbsdPredict")
   library(rbsdPredict)
   data(list = data(package="rbsdPredict")$results[,"Item"])
   write.csv(<dataset>, "data/raw/rbsd.csv", row.names = FALSE)
   ```
2. Audit: column names, date or week index, season labels (Kharif or Rabi), cultivar, and whether rain, rainy days, wind and evaporation exist. Check missing values and duplicates.
3. Define the CV group: `block = year + season`. Expect up to 8 blocks (2019, 2021, 2022, 2023 × 2 seasons).
4. Download site climate: ERA5-Land hourly (`2m_temperature`, `2m_dewpoint_temperature`, `total_precipitation`, wind) via the CDS API. Use NASA POWER daily as a login-free fallback.

**Deliverable:** an audit report (a table of columns, types, missingness, and block counts) plus `data/raw/`.
**Do not proceed** until I confirm the columns. I have not verified that rain and wind columns exist in the package data.

---

### Phase 1: Feature engineering (`features.py`)

| Set | Contents |
|---|---|
| **F1 (paper baseline)** | `tmax, tmin, RH` |
| **F2 (+ phenology)** | `week_after_transplant`, `stage = week/season_length`, `season` (binary), cumulative GDD |
| **F3 (+ moisture and lags)** | `rain`, `rainy_days`, `wind`, leaf-wetness proxy `LWP` (hours with RH > 90% per week), dew-point depression, 1-3 week rolling means and lags |

Leakage rules:
- Lags are computed within each block only.
- Do **not** use the previous PDI as a predictor in the main analysis. If wanted, report it separately as a "nowcast with observed history".

**Deliverable:** `data/processed/features_{F1,F2,F3}.csv` and a feature dictionary.

---

### Phase 2: Validation schemes (`cv.py`)

- **S0:** random 80/20 split and `KFold(5, shuffle=True, random_state=42)`, to reproduce the paper (target: XGBoost R² ≈ 0.66 for A and ≈ 0.70 for PDI).
- **S1:** `LeaveOneGroupOut` with groups = block. This is the main honest estimate.
- **S2:** forward chaining (train on earlier blocks, test on the next). This is a supporting check.
- **Leakage gap** = metric(S0) − metric(S1), per model and per target. **This is the central result.**
- Tuning is **nested**. The inner loop is a group k-fold on training blocks only, with a small grid: `max_depth ∈ {2,3,4}`, `n_estimators`, `learning_rate`, `min_child_weight`. Keep models shallow and regularised.

**Deliverable:** a reproduction table (paper vs yours) and the leakage-gap table. If S0 does not match the paper, report the discrepancy and investigate the split seed and preprocessing.

---

### Phase 3: Models (`models.py`)

1. OLS or ridge
2. Random Forest (`min_samples_leaf ≥ 3`)
3. XGBoost (unconstrained)
4. XGBoost with monotone constraint (+1 on `stage`)
5. Logistic-growth ODE (mechanistic-lite):
   $$\frac{dD}{dt}=r_0\,f_T(T_t)\,\sigma(a_1RH_t+a_2P_t)\,D\,(1-D/K)$$
   Fit with `scipy.integrate.solve_ivp` inside `scipy.optimize.least_squares`. Bounds: `r0 > 0`, `0.3 < K < 1`, cardinal temperatures within literature ranges. Use multiple random restarts. Parameters are shared across blocks and fitted on training blocks only. Initialise $D_0$ from the first PDI of each block.

Grid: 5 models × 3 feature sets × 2 targets (A, PDI), evaluated under S0 and S1.

**Deliverable:** a results table (model × feature set × scheme) with RMSE, MAE, R², NSE and KGE. Note that R² can be negative under blocked CV. That is informative and not an error.

---

### Phase 4: Uncertainty (`uncertainty.py`)

- Quantile models: XGBoost `reg:quantileerror` or LightGBM `objective="quantile"` at 5%, 50% and 95%.
- Conformal intervals using out-of-block residuals. MAPIE example: `MapieRegressor(model, method="plus", cv=LeaveOneGroupOut())`, passing `groups`. **Check the installed MAPIE version, since the API changed across releases.**
- Block bootstrap (about 500 resamples of whole blocks) for confidence intervals on RMSE and on the leakage gap.
- Report PICP (target 0.90), mean interval width, and a calibration plot.

---

### Phase 5: Sign test for G3 (`analysis.py`)

1. Fit `PDI ~ tmax + tmin + RH` (paper specification). Record the `tmax` coefficient and CI.
2. Add `stage + season`, then add rain and LWP. Track the `tmax` coefficient.
3. Use block-clustered standard errors (`statsmodels`, `cov_type="cluster"`).
4. Draw ALE or PDP curves for `tmax` under F1 and F3 for the ML models.
5. Compute the within-block detrended partial correlation of `tmax` with PDI.

**Interpretation rule:** if the negative slope weakens or flips once stage and season are included, that supports seasonal confounding. State the result either way.

---

### Phase 6: Stage 2, yield loss (`yield_loss.py`, `meta_table.py`)

**Constraint:** the base dataset has **no yield data**, so yield loss cannot be learned from it.

| Route | Data | Claim allowed |
|---|---|---|
| **A. Damage function (start here)** | A literature meta-table of brown spot severity vs yield loss, which I will supply and verify | Scenario-based loss with propagated uncertainty |
| **B. District panel (optional)** | ICRISAT District Level Database + IMD/ERA5 + the Stage-1 risk index | Association only, **not causal** |
| **C. New trials** | Protected vs unprotected plots | Not available now |

**Model**

AUDPC per season:
$$AUDPC=\sum_{i=1}^{n-1}\frac{D_i+D_{i+1}}{2}(t_{i+1}-t_i)$$

Damage function, with $YL = 1 - Y/Y_{healthy}$:
$$YL=\beta_0+\beta_1\,PDI_s\quad\text{or}\quad YL=\gamma\,\frac{AUDPC}{AUDPC_{max}}$$

The priors on $\beta$ or $\gamma$ come from a random-effects meta-regression on the meta-table.

Monte Carlo propagation ($K$ = 1000 draws):
$$YL^{(k)}=h\big(g^{(k)}(x),\,\beta^{(k)}\big)$$
where $g^{(k)}$ is a bootstrap or ensemble member of the disease model. Report the median and 5-95% interval of YL in percent, and in t/ha when multiplied by a yield value I provide.

Route B (only if I provide district data):
$$Y_{d,y}=\alpha_d+\lambda_y+f_1(R_{d,y})+f_2(\text{rain}_{d,y})+f_3(T_{d,y})+\theta R_{d,y}+\varepsilon$$
Fit an EBM or GAM with district and year effects. The attributable loss is the counterfactual difference against a low-risk baseline quantile. **Caveat to state in the paper:** blast, sheath blight and bacterial blight also cause losses, so a single-disease model will overstate the attributable loss.

**Ask me for:** the meta-table (severity, yield loss, variety, location, source) before running this phase. **Do not fabricate coefficients.**

---

### Phase 7: Explainable AI layer (`xai.py`, `advisory.py`)

| Level | Method | Caution |
|---|---|---|
| Global | SHAP summary, grouped SHAP, ALE and PDP | SHAP is correlational. Correlated features (tmax/tmin, stage/season) split credit. |
| Local | SHAP waterfall per held-out season | Explains the model, not the biology |
| Intrinsic | EBM or GAM shape functions, monotone-constrained XGBoost | Slightly lower accuracy is acceptable |
| Counterfactual | DiCE or a perturbation grid ("if leaf-wetness hours fall by X, PDI falls to Y") | Perturb only physically changeable features, and stay within the training range |
| Rules | Depth-≤3 surrogate decision tree with **fidelity R² reported** | Do not overstate the rules |
| **Stability** | Recompute SHAP per held-out block, compare rankings (Kendall τ) | This is the differentiator from typical "XGBoost + SHAP" papers |
| **Physical sanity** | Table of expected vs observed response direction (humidity and leaf wetness raise risk, temperature has an optimum, PDI is non-decreasing in stage) | Flags issues like the paper's negative tmax |

`advisory.py` converts the surrogate-tree thresholds and counterfactuals into short farmer-readable cards (risk level, main driver, suggested action window). The intra-diurnal finding in the paper (peak spore fall about 10:00-12:00) can be cited to time protectant sprays.

---

### Phase 8 (optional): Site-level projection

- Download NEX-GDDP-CMIP6 for the single grid cell (SSP2-4.5 and SSP5-8.5, several GCMs).
- Bias-adjust to the station with quantile-delta mapping (preserves the climate-change signal).
- Run the best honest model across GCMs. Report the median and 5-95% envelope for PDI and YL. Flag any year whose inputs fall outside the training range of tmax, tmin and RH.
- Do not extend to other regions without an Area-of-Applicability mask (Meyer and Pebesma, 2021). Label any such maps as hypotheses.

---

## 5. Master algorithm

```
1.  Load rbsdPredict data; merge rain, wind; add ERA5/POWER LWP proxy
2.  Build features F1, F2, F3 (lags within block; stage; season; LWP)
3.  S0: random split + 5-fold, reproduce the paper's R2 and RMSE
4.  S1: leave-one-block-out with the same models, then compute the leakage gap
5.  For each feature set and model: nested blocked tuning, S1 evaluation
6.  Uncertainty: quantile + conformal + block bootstrap, then PICP and width
7.  Sign test: tmax coefficient across nested specifications, block-clustered SEs, ALE
8.  Pick best honest model g*; store out-of-block predictions
9.  AUDPC per season; damage-function posterior; Monte Carlo YL (median, 5-95%)
10. XAI: SHAP + grouped SHAP + ALE, local explanations, surrogate tree + fidelity,
    SHAP rank stability across blocks, physical-sanity table, counterfactuals
11. Variance decomposition of YL: weather-model vs damage-function uncertainty
12. Advisory cards; (optional) site-level SSP projections with intervals
13. Export all tables and figures to results/
```

---

## 6. Evaluation and statistics

- **Metrics:** RMSE, MAE, R², NSE, KGE, PICP, interval width.
- **Tests:** Wilcoxon signed-rank on fold-wise errors, with effect sizes. With about 8 folds the power is low, so say so.
- **Required tables:** paper vs reproduction; model × feature set × scheme; leakage gap with bootstrap CIs; `tmax` coefficient across specifications; SHAP rank stability; physical-sanity table.
- **Required figures:**
  1. Leakage-gap bars (S0 vs S1)
  2. Predicted vs observed PDI per held-out block, with intervals
  3. ALE curves for `tmax` under F1 vs F3
  4. `tmax` coefficient across nested specifications
  5. Calibration and coverage plot
  6. SHAP stability heatmap across blocks
  7. YL distribution with uncertainty decomposition

---

## 7. Datasets (verify links and licences before use)

| Purpose | Source |
|---|---|
| Field data (base) | `rbsdPredict` package data, GitHub: `AlsammanAlsamman/rbsdPredict` |
| Climate projections | NASA NEX-GDDP-CMIP6 (0.25°, daily, includes `tasmax`, `tasmin`, `pr`, `hurs`, `sfcWind`) |
| Site climate, leaf-wetness proxy | ERA5-Land hourly (Copernicus CDS), NASA POWER |
| India gridded climate | IMD gridded data (via `imdlib`), CHIRPS, TerraClimate |
| Rice calendar and crop context | RiceAtlas (IRRI), MODIS EVI/NDVI, SoilGrids |
| District yields (Route B) | ICRISAT District Level Database |
| Yield-loss priors (Route A) | **User-supplied literature meta-table** |
| Multi-site pathology (future) | AICRIP annual reports (need digitising), NCIPM e-pest records |

Public multi-site brown spot time series are scarce. Do not claim India-wide validation without new data or collaboration (ICAR/IIRR/TNAU).

---

## 8. Environment

```
python>=3.10
pandas numpy scipy scikit-learn statsmodels
xgboost lightgbm mapie shap interpret pygam PyALE dice-ml
xarray netcdf4 cdsapi requests
matplotlib seaborn geopandas
pyyaml optuna
```

Log package versions, fix seeds, and make `run_all.py` regenerate every table and figure from `configs/config.yaml`.

---

## 9. Known risks (state these in the paper)

- **About 8 blocks only:** CV variance is high. Report CIs and avoid strong claims.
- **Blocked R² may fall sharply** versus the paper. Frame the work as a rigorous reassessment plus a better-calibrated, physically consistent model, not as "higher accuracy".
- **Yield loss is only as credible as the damage function.** Document every source in the meta-table.
- **Single disease, single site.** Attributable loss is a component of total loss, and transferability is untested.
- **SHAP can mislead** with correlated features and small samples, which is why stability and physical-sanity checks are mandatory.
- **ODE fitting may not converge** on sparse data. Use bounds and multiple restarts.
- **Season, stage and PDI trend are collinear.** Do not interpret feature effects without the block-clustered checks.

---

## 10. Target venues and storyline

**Venues:** *Computers and Electronics in Agriculture*, *Ecological Informatics*, *Agricultural Systems*, *Smart Agricultural Technology*, *Agricultural and Forest Meteorology* (stronger if multi-site data is added).

**Storyline:**
1. Show that the published random-split approach overstates skill (leakage gap).
2. Show that adding phenology and moisture changes both the accuracy and the sign of the temperature effect.
3. Present calibrated intervals and a mechanistic-lite comparison.
4. Link the disease forecast to yield loss with propagated uncertainty.
5. Deliver stability-checked, physically sanity-checked explanations and advisory cards.
6. Release code and processed data.

---

## 11. Start command

Begin with **Phase 0 only**. Give me the R export snippet, a Python audit script for the CSV, and a list of questions about anything ambiguous. Do not start Phase 1 until I confirm the data structure.
