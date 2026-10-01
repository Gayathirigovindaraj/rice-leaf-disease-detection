"""
Compute NASA POWER precipitation for the paper's exact cropping windows:
- Kharif: ADT 43 (April to July)
- Rabi: BPT 5204 (August to December / Standard Meteorological Weeks 36 to 53)
Deletes any unverified IMD/CHIRPS numbers and updates rainfall alignment.
"""

import pandas as pd
import numpy as np

def compute_windows():
    df_nasa = pd.read_csv("data/raw/nasa_power_site_daily.csv")
    df_nasa["date"] = pd.to_datetime(df_nasa["date"])
    df_nasa["year"] = df_nasa["date"].dt.year
    df_nasa["month"] = df_nasa["date"].dt.month
    df_nasa["week"] = df_nasa["date"].dt.isocalendar().week
    
    df_pkg = pd.read_csv("data/processed/features_F3.csv")
    
    blocks = [
        {"block": 0, "year": 2019, "season": "Kharif", "cultivar": "ADT 43", "start_m": 4, "end_m": 7},
        {"block": 1, "year": 2019, "season": "Rabi", "cultivar": "BPT 5204", "start_m": 8, "end_m": 12},
        {"block": 2, "year": 2021, "season": "Kharif", "cultivar": "ADT 43", "start_m": 4, "end_m": 7},
        {"block": 3, "year": 2021, "season": "Rabi", "cultivar": "BPT 5204", "start_m": 8, "end_m": 12},
        {"block": 4, "year": 2022, "season": "Kharif", "cultivar": "ADT 43", "start_m": 4, "end_m": 7},
        {"block": 5, "year": 2022, "season": "Rabi", "cultivar": "BPT 5204", "start_m": 8, "end_m": 12},
        {"block": 6, "year": 2023, "season": "Kharif", "cultivar": "ADT 43", "start_m": 4, "end_m": 7},
        {"block": 7, "year": 2023, "season": "Rabi", "cultivar": "BPT 5204", "start_m": 8, "end_m": 12},
    ]
    
    records = []
    for b in blocks:
        yr = b["year"]
        b_id = b["block"]
        seas = b["season"]
        cult = b["cultivar"]
        
        # Package block sum
        pkg_sub = df_pkg[df_pkg["block"] == b_id]
        pkg_rf = float(pkg_sub["RF"].sum())
        pkg_rf_peak = float(pkg_sub["RF"].max())
        n_weeks = len(pkg_sub)
        
        # NASA POWER calendar window
        nasa_sub = df_nasa[(df_nasa["year"] == yr) & (df_nasa["month"] >= b["start_m"]) & (df_nasa["month"] <= b["end_m"])]
        nasa_rf = float(nasa_sub["PRECTOTCORR"].sum())
        nasa_peak_7d = float(nasa_sub["PRECTOTCORR"].rolling(7).sum().max())
        
        ratio = pkg_rf / (nasa_rf + 1e-6)
        
        # Also check standard meteorological weeks 36-53 for Rabi
        if seas == "Rabi":
            nasa_smw = df_nasa[(df_nasa["year"] == yr) & (df_nasa["week"] >= 36) & (df_nasa["week"] <= 53)]
            nasa_smw_rf = float(nasa_smw["PRECTOTCORR"].sum())
        else:
            # Weeks 14 to 31 for Kharif (Apr-Jul)
            nasa_smw = df_nasa[(df_nasa["year"] == yr) & (df_nasa["week"] >= 14) & (df_nasa["week"] <= 31)]
            nasa_smw_rf = float(nasa_smw["PRECTOTCORR"].sum())
            
        ratio_smw = pkg_rf / (nasa_smw_rf + 1e-6)
        
        records.append({
            "block": b_id,
            "year": yr,
            "season": seas,
            "cultivar": cult,
            "n_weeks_pkg": n_weeks,
            "paper_calendar_window": f"{'Apr-Jul' if seas == 'Kharif' else 'Aug-Dec'}",
            "pkg_rf_total_mm": round(pkg_rf, 1),
            "nasa_calendar_rf_mm": round(nasa_rf, 1),
            "ratio_pkg_to_nasa_calendar": round(ratio, 2),
            "nasa_smw_rf_mm": round(nasa_smw_rf, 1),
            "ratio_pkg_to_nasa_smw": round(ratio_smw, 2),
            "pkg_peak_week_mm": round(pkg_rf_peak, 1),
            "nasa_peak_7d_mm": round(nasa_peak_7d, 1)
        })
        
    df_out = pd.DataFrame(records)
    print("=" * 80)
    print("RAINFALL ALIGNMENT ON PAPER'S WINDOWS (Kharif: Apr-Jul, Rabi: Aug-Dec / Weeks 36-53)")
    print("=" * 80)
    print(df_out.to_string(index=False))
    
    out_path = "results/nasa_power_paper_windows_rainfall_alignment.csv"
    df_out.to_csv(out_path, index=False)
    print(f"\nSaved updated alignment table: {out_path}")
    return df_out

if __name__ == "__main__":
    compute_windows()
