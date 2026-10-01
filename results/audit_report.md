# Phase 0 Data Acquisition & Audit Report

**Dataset Source:** `rbsdPredict` R package (`rbsd_data.rda` / `rbsd.csv`)  
**Site:** Annamalai University Experimental Farm, Cuddalore, Tamil Nadu (Lat 11.39° N, Lon 79.72° E)  
**Total Raw Rows:** 249  
**Total Columns:** 8  
**Exact Duplicates in Package:** 105 rows  
**De-duplicated Unique Rows:** 144 observations across 8 seasonal blocks (4 years)  

---

## 1. Column Inventory & Variable Checks

| Column | Dtype | Missing | Min | Mean | Median | Max |
|---|---|---|---|---|---|---|
| `tmax` | float64 | 0 | 24.9 | 34.031 | 34.6 | 40.1 |
| `tmin` | float64 | 0 | 19.0 | 23.612 | 23.9 | 27.9 |
| `RH` | int64 | 0 | 62.0 | 80.924 | 82.0 | 95.0 |
| `RF` | float64 | 0 | 0.0 | 41.417 | 12.0 | 614.0 |
| `PET` | float64 | 0 | 0.0 | 4.485 | 4.1 | 41.0 |
| `WS` | float64 | 0 | 0.2 | 4.977 | 4.0 | 45.0 |
| `A` | float64 | 0 | 10.23 | 28.896 | 26.11 | 59.05 |
| `PDI` | float64 | 0 | 0.23 | 18.226 | 13.65 | 49.56 |

### Key Discoveries on Variables:
1. **Rainfall (`RF`), Evapotranspiration (`PET`), and Wind Speed (`WS`) ARE present in the package data!**
   - The original paper claimed limited meteorological inputs (`tmax`, `tmin`, `RH`), but `rbsd_data` already contains weekly cumulative rainfall (`RF`), potential evapotranspiration (`PET`), and wind speed (`WS`).
   - Units: `tmax`, `tmin` in °C; `RH` in %; `RF` in mm/week; `PET` in mm/day; `WS` in km/h.
2. **Missing Values:** Zero missing values across all 8 variables.
3. **Data Quality Note on Wind Speed:** A single peak of 45.0 km/h appears in Block 4 (Kharif 2022, row 94), corresponding to summer convective squalls / cyclonic depression.

---

## 2. Critical Structural Anomaly: Duplication Artifact

- **Raw row count:** 249 rows (`s1` through `s249`).
- **Discovery:** Rows 39 through 143 (105 observations representing 2021–2023) are **identically duplicated** at rows 144 through 248.
  - `df.iloc[39:144].values == df.iloc[144:249].values` evaluates to `True` for every cell.
  - This explains why the dataset had 249 rows instead of the expected 144 (39 + 105 + 105 = 249).
- **Impact on Validation:** Random cross-validation (S0) on the raw 249-row dataset suffers severe synthetic leakage, as 105 test instances have exact copies in the training set!

---

## 3. Season-Blocked Structure (8 Blocks across 4 Years)

After deduplication to the 144 unique weekly observations, the dataset partitions into 8 season blocks across 4 years (2019, 2021, 2022, 2023; 2020 omitted due to COVID-19 field disruption):

| Block ID | Year | Season | Weeks | PDI Range (Start - Max) | Spore Share Max (A) | Mean Tmax (°C) | Mean Tmin (°C) | Mean RH (%) | Total Rain (RF) |
|---|---|---|---|---|---|---|---|---|---|
| Block 0 | 2019 | Kharif | 22 | 5.23 - 28.45 | 40.65 | 36.53 | 25.75 | 82.77 | 90.5 mm |
| Block 1 | 2019 | Rabi | 17 | 15.24 - 45.87 | 59.05 | 32.39 | 23.91 | 83.71 | 1195.2 mm |
| Block 2 | 2021 | Kharif | 18 | 5.56 - 14.06 | 25.56 | 36.32 | 25.23 | 81.78 | 190.0 mm |
| Block 3 | 2021 | Rabi | 17 | 5.21 - 46.54 | 47.21 | 31.61 | 22.68 | 88.76 | 1952.3 mm |
| Block 4 | 2022 | Kharif | 18 | 3.21 - 22.87 | 34.56 | 35.36 | 24.75 | 71.83 | 219.9 mm |
| Block 5 | 2022 | Rabi | 17 | 2.01 - 49.56 | 56.78 | 31.57 | 22.33 | 80.76 | 1162.6 mm |
| Block 6 | 2023 | Kharif | 18 | 0.23 - 20.31 | 30.21 | 35.79 | 23.67 | 77.28 | 173.7 mm |
| Block 7 | 2023 | Rabi | 17 | 2.35 - 43.56 | 45.62 | 32.42 | 21.32 | 83.24 | 815.1 mm |

### Biological & Agronomic Confirmation:
- **Kharif (Kuruvai):** ~18 weeks (22 in 2019), high temperatures (mean Tmax 35.36–36.53 °C; pooled mean 36.00 °C), lower rainfall (90.5–219.9 mm total; pooled mean 168.5 mm), lower terminal PDI (14.06–28.45%). Sown with cultivar ADT 43.
- **Rabi (Samba / Thaladi):** ~17 weeks, lower temperatures (mean Tmax 31.57–32.42 °C; pooled mean 32.00 °C), intense North-East monsoon rainfall (815.1–1952.3 mm total; pooled mean 1281.3 mm), severe terminal PDI (43.56–49.56%). Sown with susceptible cultivar BPT 5204.
- This stark contrast demonstrates Simpson's paradox: Rabi has cooler temperatures (~4.0 °C lower) but over 7.6x higher rainfall and much higher disease severity.


---

## 4. NASA POWER Climate Benchmark

- Successfully downloaded 5-year daily climate series (2019-01-01 to 2023-12-31, 1,826 days) for the site (`11.39° N, 79.72° E`):
  - Parameters: `T2M`, `T2MDEW`, `T2M_MAX`, `T2M_MIN`, `RH2M`, `PRECTOTCORR`, `WS2M`.
  - Hourly query capability verified for Leaf Wetness Proxy (`LWP`: hours/week with RH > 90%) and dew-point depression.
