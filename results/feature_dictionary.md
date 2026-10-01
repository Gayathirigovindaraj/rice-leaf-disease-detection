# Feature Engineering Dictionary (Phase 1)

**Source:** Clean de-duplicated RBSD dataset (144 weekly observations across 8 blocks)  
**Strict Anti-Leakage Compliance:** All lags and rolling aggregations computed strictly within block boundaries.

---

## Feature Sets Overview

| Feature Set | Feature Count | Target Variables | Key Components |
|---|---|---|---|
| **F1 (Baseline)** | 3 | `A`, `PDI` | `tmax`, `tmin`, `RH` |
| **F2 (+ Phenology)** | 9 | `A`, `PDI` | `tmax`, `tmin`, `RH`, `week_after_transplant`, `season_length`, `stage`, `season_kharif`, `gdd`, `cum_gdd` |
| **F3 (+ Moisture & Lags)** | 46 | `A`, `PDI` | Extended weather, leaf wetness proxy, within-block 1–3 week lags and rolling averages |

---

## Detailed Variable Specifications

### 1. F1: Base Meteorological Features
- `tmax`: Weekly maximum temperature (deg C)
- `tmin`: Weekly minimum temperature (deg C)
- `RH`: Weekly mean relative humidity (%)

### 2. F2: Crop Phenology & Season Context
- `week_after_transplant`: Sequential week number from transplanting (1 to season length)
- `season_length`: Total duration of the crop season (weeks: 17–22)
- `stage`: Normalized crop ontogeny (week / season_length in (0, 1])
- `season_kharif`: Binary indicator (1 = Kharif/Kuruvai summer-monsoon, 0 = Rabi/Samba winter)
- `gdd`: Weekly Growing Degree Days above base 10 deg C: max(0, T_mean - 10) * 7
- `cum_gdd`: Cumulative GDD within season block (deg C * days)

### 3. F3: Moisture Drivers, Aerodynamics & Block-Isolated Lags
- `RF`: Weekly cumulative rainfall (mm) from package sensor records
- `rainy_days`: **Derived proxy** for rain frequency (count of days with precipitation > 0.1 mm estimated from weekly RF)
- `WS`: Wind speed (km/h) from package sensor records
- `PET`: Potential evapotranspiration (mm/day) from package records
- `dewpoint_temp`: **Derived proxy** for dew point temperature (°C, computed via Magnus-Tetens formula from Tmean and RH)
- `dewpoint_depression`: **Derived proxy** for condensation deficit: T_mean - T_dew (°C; low values indicate near-saturation)
- `LWP`: **Derived Leaf Wetness Proxy** (estimated hours/week with canopy condensation / RH > 90%, derived proxy via Monteith-RH duration model)
- **Within-Block Dynamic Lags:** 1, 2, and 3-week lags and 2- and 3-week rolling means for `tmax`, `tmin`, `RH`, `RF`, `dewpoint_depression` (derived proxy), and `LWP` (derived proxy).
