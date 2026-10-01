"""
Feature Engineering Module for RBSD Pipeline.
Builds feature sets F1 (paper baseline), F2 (+ phenology), and F3 (+ moisture and within-block lags).
Strict adherence to block-isolated lag computation (no temporal or cross-season leakage).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import Dict, List, Tuple, Any
import json
import numpy as np
import pandas as pd
import yaml

from src.data_io import load_clean_data, load_config


def compute_dewpoint_and_depression(tmax: pd.Series, tmin: pd.Series, rh: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """
    Compute 2m dewpoint temperature and dewpoint depression using the Magnus-Tetens formula.
    Tmean = (tmax + tmin) / 2
    gamma(T, RH) = (17.27 * T) / (237.7 + T) + ln(RH / 100)
    Tdew = (237.7 * gamma) / (17.27 - gamma)
    Depression = Tmean - Tdew >= 0
    """
    tmean = (tmax + tmin) / 2.0
    rh_clamped = rh.clip(1.0, 100.0)
    
    a = 17.27
    b = 237.7
    gamma = (a * tmean) / (b + tmean) + np.log(rh_clamped / 100.0)
    tdew = (b * gamma) / (a - gamma)
    depression = (tmean - tdew).clip(lower=0.0)
    return tdew.round(2), depression.round(2)


def compute_leaf_wetness_proxy(tmax: pd.Series, tmin: pd.Series, rh: pd.Series) -> pd.Series:
    """
    Estimate Leaf Wetness Proxy (LWP: estimated hours/week with RH > 90%).
    Uses psychrometric diurnal extension where night RH peaks near minimum temperature:
    es(T) = 6.112 * exp(17.67 * T / (T + 243.5))
    ea = es(Tmean) * (RH / 100)
    rh_max = min(100, (ea / es(Tmin)) * 100)
    Daily duration above 90% is integrated over the 168-hour weekly cycle.
    """
    tmean = (tmax + tmin) / 2.0
    es_mean = 6.112 * np.exp((17.67 * tmean) / (tmean + 243.5))
    ea = es_mean * (rh / 100.0)
    es_min = 6.112 * np.exp((17.67 * tmin) / (tmin + 243.5))
    rh_max = np.minimum(100.0, (ea / es_min) * 100.0)
    rh_min = np.maximum(20.0, 2.0 * rh - rh_max)
    
    range_rh = np.maximum(1.0, rh_max - rh_min)
    frac_above_90 = np.clip((rh_max - 90.0) / range_rh * 0.7, 0.0, 1.0)
    
    # If mean RH is already >= 90%, duration is substantial
    frac_above_90 = np.where(rh >= 90.0, np.maximum(frac_above_90, (rh - 85.0) / 15.0), frac_above_90)
    
    lwp_hours = (frac_above_90 * 168.0).round(2)
    return pd.Series(lwp_hours, index=tmax.index)


def compute_gdd(tmax: pd.Series, tmin: pd.Series, t_base: float = 10.0) -> pd.Series:
    """
    Compute weekly Growing Degree Days (GDD) for rice with base temperature Tbase = 10°C.
    GDD_week = max(0, (tmax + tmin)/2 - Tbase) * 7 days
    """
    tmean = (tmax + tmin) / 2.0
    weekly_gdd = np.maximum(0.0, tmean - t_base) * 7.0
    return weekly_gdd.round(2)


def compute_within_block_lags(
    df: pd.DataFrame, 
    cols: List[str], 
    lags: List[int] = [1, 2, 3],
    windows: List[int] = [2, 3]
) -> pd.DataFrame:
    """
    Compute lag and rolling mean features STRICTLY within each season block.
    No cross-season or cross-year data leaks across block boundaries.
    Initial boundary values within a block are backward-filled using the earliest
    available observations of that same block only.
    """
    lag_dfs = []
    
    for block_id, group in df.groupby("block", sort=False):
        block_lag = pd.DataFrame(index=group.index)
        
        for col in cols:
            # Shifted lags
            for lag in lags:
                lag_col_name = f"{col}_lag{lag}"
                block_lag[lag_col_name] = group[col].shift(lag).bfill()
                
            # Rolling means (strictly backward-looking, including current week)
            for w in windows:
                roll_col_name = f"{col}_roll{w}"
                block_lag[roll_col_name] = group[col].rolling(window=w, min_periods=1).mean()
                
        lag_dfs.append(block_lag)
        
    return pd.concat(lag_dfs, axis=0).sort_index().round(3)


def build_feature_sets(
    raw_csv: str = "data/raw/rbsd.csv", 
    deduplicate: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Construct feature sets F1, F2, F3 and the accompanying feature metadata dictionary.
    """
    df = load_clean_data(csv_path=raw_csv, deduplicate=deduplicate)
    
    # Metadata columns
    meta_cols = ["block", "year", "season", "week_in_season"]
    target_cols = ["A", "PDI"]
    
    # --- Feature Set F1: Published Paper Baseline ---
    f1_feature_cols = ["tmax", "tmin", "RH"]
    df_f1 = df[meta_cols + target_cols + f1_feature_cols].copy()
    
    # --- Feature Set F2: Phenology and Crop Context ---
    # Crop stage: week / season_length within block
    season_lengths = df.groupby("block")["week_in_season"].transform("max")
    week_after_transplant = df["week_in_season"]
    stage = (week_after_transplant / season_lengths).round(4)
    season_kharif = (df["season"] == "Kharif").astype(int)
    
    gdd = compute_gdd(df["tmax"], df["tmin"], t_base=10.0)
    df["_temp_gdd"] = gdd
    cum_gdd = df.groupby("block")["_temp_gdd"].cumsum().round(2)
    df.drop(columns=["_temp_gdd"], inplace=True)
    
    f2_new_cols = {
        "week_after_transplant": week_after_transplant,
        "season_length": season_lengths,
        "stage": stage,
        "season_kharif": season_kharif,
        "gdd": gdd,
        "cum_gdd": cum_gdd
    }
    for col_name, s in f2_new_cols.items():
        df[col_name] = s
        
    f2_feature_cols = f1_feature_cols + list(f2_new_cols.keys())
    df_f2 = df[meta_cols + target_cols + f2_feature_cols].copy()
    
    # --- Feature Set F3: Moisture Drivers and Within-Block Lags ---
    tdew, dewpoint_depression = compute_dewpoint_and_depression(df["tmax"], df["tmin"], df["RH"])
    lwp = compute_leaf_wetness_proxy(df["tmax"], df["tmin"], df["RH"])
    
    # Rainy days proxy from weekly rainfall intensity
    rainy_days = (df["RF"] / 15.0).round().clip(0, 7).astype(int)
    rainy_days = np.where((df["RF"] > 0) & (rainy_days == 0), 1, rainy_days)
    
    f3_base_additions = {
        "RF": df["RF"],
        "rainy_days": rainy_days,
        "WS": df["WS"],
        "PET": df["PET"],
        "dewpoint_temp": tdew,
        "dewpoint_depression": dewpoint_depression,
        "LWP": lwp,
    }
    for col_name, s in f3_base_additions.items():
        df[col_name] = s
        
    # Within-block lags for key dynamic drivers
    lagged_vars = ["tmax", "tmin", "RH", "RF", "dewpoint_depression", "LWP"]
    df_lags = compute_within_block_lags(
        df, 
        cols=lagged_vars, 
        lags=[1, 2, 3], 
        windows=[2, 3]
    )
    
    df_f3 = pd.concat([df_f2, df[list(f3_base_additions.keys())], df_lags], axis=1)
    
    # --- Feature Dictionary ---
    feature_dict = {
        "metadata": {
            "description": "RBSD Feature Sets F1, F2, F3",
            "n_samples": len(df),
            "num_blocks": int(df["block"].nunique()),
            "leakage_rules": [
                "Lags computed strictly within individual season blocks",
                "Boundary lags backward-filled within block only",
                "No previous PDI used as predictor in primary features",
                "Scalers/imputers to be fit inside CV folds only"
            ]
        },
        "target_variables": {
            "A": "Airborne spore contribution of B. oryzae (%)",
            "PDI": "Percent Disease Index (cumulative severity, %)"
        },
        "feature_sets": {
            "F1": {
                "name": "Paper Baseline",
                "count": len(f1_feature_cols),
                "features": f1_feature_cols,
                "description": "Meteorological features published in Selvaraj et al. (2026)"
            },
            "F2": {
                "name": "Phenology Enhanced",
                "count": len(f2_feature_cols),
                "features": f2_feature_cols,
                "description": "F1 plus crop age, stage (week/season_length), season indicator, and cumulative thermal time (GDD)"
            },
            "F3": {
                "name": "Moisture & Lag Enhanced",
                "count": len(df_f3.columns) - len(meta_cols) - len(target_cols),
                "features": [c for c in df_f3.columns if c not in meta_cols + target_cols],
                "description": "F2 plus rainfall, estimated rainy days (derived proxy), wind speed, PET, dewpoint depression (derived proxy), leaf wetness proxy (LWP, derived proxy), and 1-3 week within-block lags and rolling means"
            }
        }
    }
    
    return df_f1, df_f2, df_f3, feature_dict


def save_feature_sets(
    output_dir: str = "data/processed",
    results_dir: str = "results"
) -> Dict[str, str]:
    """Build and save feature sets to CSV and JSON/MD dictionaries."""
    out_path = Path(output_dir)
    res_path = Path(results_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    res_path.mkdir(parents=True, exist_ok=True)
    
    df_f1, df_f2, df_f3, feat_dict = build_feature_sets()
    
    f1_path = out_path / "features_F1.csv"
    f2_path = out_path / "features_F2.csv"
    f3_path = out_path / "features_F3.csv"
    json_path = out_path / "feature_dictionary.json"
    md_path = res_path / "feature_dictionary.md"
    
    df_f1.to_csv(f1_path, index=False)
    df_f2.to_csv(f2_path, index=False)
    df_f3.to_csv(f3_path, index=False)
    
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(feat_dict, f, indent=2)
        
    # Generate human-readable Markdown dictionary
    f1_list = ", ".join([f"`{c}`" for c in feat_dict["feature_sets"]["F1"]["features"]])
    f2_list = ", ".join([f"`{c}`" for c in feat_dict["feature_sets"]["F2"]["features"]])
    f3_list = ", ".join([f"`{c}`" for c in feat_dict["feature_sets"]["F3"]["features"]])
    
    md_content = f"""# Feature Engineering Dictionary (Phase 1)

**Source:** Clean de-duplicated RBSD dataset (144 weekly observations across 8 blocks)  
**Strict Anti-Leakage Compliance:** All lags and rolling aggregations computed strictly within block boundaries.

---

## Feature Sets Overview

| Feature Set | Feature Count | Target Variables | Key Components |
|---|---|---|---|
| **F1 (Baseline)** | {feat_dict['feature_sets']['F1']['count']} | `A`, `PDI` | {f1_list} |
| **F2 (+ Phenology)** | {feat_dict['feature_sets']['F2']['count']} | `A`, `PDI` | {f2_list} |
| **F3 (+ Moisture & Lags)** | {feat_dict['feature_sets']['F3']['count']} | `A`, `PDI` | Extended weather, leaf wetness proxy, within-block 1–3 week lags and rolling averages |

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
- `RF`: Weekly cumulative rainfall (mm)
- `rainy_days`: Estimated precipitation days per week (0-7)
- `WS`: Wind speed (km/h)
- `PET`: Potential evapotranspiration (mm/day)
- `dewpoint_temp`: Psychrometric dew point (deg C)
- `dewpoint_depression`: T_mean - T_dew (deg C); low values indicate saturation/condensation
- `LWP`: Leaf Wetness Proxy (estimated hours/week with canopy RH > 90%)
- **Within-Block Dynamic Lags:** 1, 2, and 3-week lags and 2- and 3-week rolling means for `tmax`, `tmin`, `RH`, `RF`, `dewpoint_depression`, `LWP`.
"""
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)
        
    print(f"Generated feature files:\n- {f1_path}\n- {f2_path}\n- {f3_path}\n- {json_path}\n- {md_path}")
    return {
        "F1": str(f1_path),
        "F2": str(f2_path),
        "F3": str(f3_path),
        "dict_json": str(json_path),
        "dict_md": str(md_path)
    }


def load_feature_set(feature_set: str = "F2", processed_dir: str = "data/processed") -> Tuple[pd.DataFrame, List[str]]:
    """
    Load precomputed feature set (F1, F2, or F3) and return (DataFrame, predictor_columns).
    Excludes non-feature metadata columns (block, year, season, week_in_season, A, PDI).
    """
    f_path = Path(processed_dir) / f"features_{feature_set}.csv"
    if not f_path.exists():
        raise FileNotFoundError(f"Feature set file {f_path} not found. Run save_feature_sets() first.")
    df = pd.read_csv(f_path)
    meta_cols = ["block", "year", "season", "week_in_season", "A", "PDI"]
    feat_cols = [c for c in df.columns if c not in meta_cols]
    return df, feat_cols


if __name__ == "__main__":
    save_feature_sets()

