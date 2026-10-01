"""
500-Seed Reproduction Script for Selvaraj et al. (2026) Baseline
Evaluates XGBoost on F1 (tmax, tmin, RH) across 500 random 80/20 splits
on both the raw 249-row dataset (with 105 duplicates) and the clean 144-row dataset.
"""

import json
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

def run_500_seeds():
    print("=" * 70)
    print("RUNNING 500-SEED REPRODUCTION OF SELVARAJ ET AL. (2026)")
    print("=" * 70)
    
    # Load raw and clean data
    df_raw = pd.read_csv("data/raw/rbsd.csv")
    df_clean = pd.read_csv("data/processed/features_F1.csv")
    
    feature_cols = ["tmax", "tmin", "RH"]
    targets = ["A", "PDI"]
    paper_vals = {"A": 0.66, "PDI": 0.70}
    
    n_seeds = 500
    results_dict = {}
    csv_records = []
    
    datasets = [
        ("raw_249", df_raw),
        ("dedup_144", df_clean)
    ]
    
    for dname, df in datasets:
        X = df[feature_cols].values
        for target in targets:
            y = df[target].values
            r2_scores = np.zeros(n_seeds)
            
            for seed in range(n_seeds):
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X, y, test_size=0.20, random_state=seed
                )
                
                model = xgb.XGBRegressor(
                    max_depth=3,
                    n_estimators=100,
                    learning_rate=0.05,
                    min_child_weight=3,
                    random_state=seed,
                    verbosity=0,
                    n_jobs=1
                )
                model.fit(X_tr, y_tr)
                y_pred = model.predict(X_te)
                r2_scores[seed] = r2_score(y_te, y_pred)
                
                if dname == "raw_249":
                    csv_records.append({
                        "seed": seed,
                        "target": target,
                        "r2": r2_scores[seed]
                    })
            
            paper_val = paper_vals[target]
            pct_rank = float(np.mean(r2_scores <= paper_val) * 100.0)
            
            key = f"{dname}_target_{target}"
            results_dict[key] = {
                "mean": float(np.mean(r2_scores)),
                "std": float(np.std(r2_scores)),
                "median": float(np.median(r2_scores)),
                "p05": float(np.percentile(r2_scores, 5)),
                "p25": float(np.percentile(r2_scores, 25)),
                "p75": float(np.percentile(r2_scores, 75)),
                "p95": float(np.percentile(r2_scores, 95)),
                "paper_val": paper_val,
                "percentile_of_paper": round(pct_rank, 1)
            }
            
            print(f"[{key}] Mean: {results_dict[key]['mean']:.4f}, Median: {results_dict[key]['median']:.4f}, Paper {paper_val} falls at {pct_rank:.1f}th percentile")
            
    # Save JSON summary
    with open("results/reproduction_500_seeds_summary.json", "w", encoding="utf-8") as f:
        json.dump(results_dict, f, indent=2)
        
    # Save CSV of raw 249 seed R2s
    df_csv = pd.DataFrame(csv_records)
    # Pivot so columns are seed, r2_A, r2_PDI
    df_pivot = df_csv.pivot(index="seed", columns="target", values="r2").reset_index()
    df_pivot.columns.name = None
    df_pivot.rename(columns={"A": "r2_target_A", "PDI": "r2_target_PDI"}, inplace=True)
    df_pivot.to_csv("results/reproduction_raw_249_500_seeds_r2.csv", index=False)
    
    print("\nSummary JSON saved to: results/reproduction_500_seeds_summary.json")
    print("CSV saved to: results/reproduction_raw_249_500_seeds_r2.csv")
    return results_dict

if __name__ == "__main__":
    run_500_seeds()
