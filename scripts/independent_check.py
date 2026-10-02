"""
Independent check of the Stage 1 headline numbers (run from d:\\capstone).

What it does (all from the raw/processed CSVs, no other project code):
  1. Duplicate-row check on data/raw/rbsd.csv
  2. Seasonal-climatology baseline (S1, leave-one-block-out)
  3. Nested-tuned XGBoost for M1 (stage), M2 (stage+season), M3 (+tmax,tmin,RH)
     - outer loop: leave-one-block-out
     - inner loop: leave-one-block-out on the training blocks
     - search: 48 random configurations (ParameterSampler, seed 42)
     - parallel over outer folds (n_jobs=4)

Run:  python -u scripts/independent_check.py
Expected runtime: a few minutes.
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from sklearn.model_selection import ParameterSampler
from sklearn.metrics import r2_score, mean_squared_error

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FEATURES_CSV = os.path.join(REPO_ROOT, "data", "processed", "features_F3.csv")
RAW_CSV = os.path.join(REPO_ROOT, "data", "raw", "rbsd.csv")
SUMMARY_CSV = os.path.join(REPO_ROOT, "results", "independent_check_summary.csv")
LOG_PATH = os.path.join(REPO_ROOT, "logs", "independent_check.log")

SEED = 42
N_CONFIGS = 48
N_JOBS = 4

PARAM_DIST = {
    "max_depth": [1, 2, 3, 4, 5, 6],
    "learning_rate": [0.01, 0.03, 0.05, 0.10, 0.20, 0.30],
    "n_estimators": [30, 50, 100, 200],
    "min_child_weight": [0, 1, 3, 5],
}

SPECS = {
    "M1 stage": ["stage"],
    "M2 stage+season": ["stage", "season_kharif"],
    "M3 +tmax,tmin,RH": ["stage", "season_kharif", "tmax", "tmin", "RH"],
}


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def make_model(p):
    return xgb.XGBRegressor(
        max_depth=p["max_depth"],
        learning_rate=p["learning_rate"],
        n_estimators=p["n_estimators"],
        min_child_weight=p["min_child_weight"],
        random_state=SEED,
        verbosity=0,
        n_jobs=1,
    )


def duplicate_check():
    df = pd.read_csv(RAW_CSV)
    n_dup = int(df.duplicated().sum())
    print(f"[1] rows={len(df)}  exact duplicate rows={n_dup} "
          f"({100 * n_dup / len(df):.1f}%)")
    if len(df) >= 249:
        same = (df.iloc[39:144].values == df.iloc[144:249].values).all()
        print(f"    rows 39-143 identical to rows 144-248: {bool(same)}")


def climatology_baseline(df):
    """Mean trajectory of same-season TRAINING blocks, aligned on 'stage'
    by linear interpolation. The held-out block is never used."""
    y = df["PDI"].values
    blocks = df["block"].values
    pred = np.zeros(len(df))
    for b in np.unique(blocks):
        te = blocks == b
        season = df.loc[te, "season_kharif"].iloc[0]
        stage_te = df.loc[te, "stage"].values
        curves = []
        for tb in np.unique(blocks[~te]):
            sub = df[(df["block"] == tb) & (df["season_kharif"] == season)]
            if len(sub) == 0:
                continue
            sub = sub.sort_values("stage")
            curves.append(np.interp(stage_te, sub["stage"].values,
                                    sub["PDI"].values))
        pred[te] = np.mean(curves, axis=0)
    return pred


def outer_fold(df, feats, held_block, configs):
    blocks = df["block"].values
    X = df[feats].values
    y = df["PDI"].values
    tr_idx = np.where(blocks != held_block)[0]
    te_idx = np.where(blocks == held_block)[0]
    tr_blocks = blocks[tr_idx]

    best_p, best_score = None, np.inf
    for p in configs:
        errs = []
        for ib in np.unique(tr_blocks):
            in_te = tr_idx[tr_blocks == ib]
            in_tr = tr_idx[tr_blocks != ib]
            m = make_model(p)
            m.fit(X[in_tr], y[in_tr])
            errs.append(np.mean((y[in_te] - m.predict(X[in_te])) ** 2))
        score = float(np.mean(errs))
        if score < best_score:
            best_p, best_score = p, score

    m = make_model(best_p)
    m.fit(X[tr_idx], y[tr_idx])
    return held_block, te_idx, m.predict(X[te_idx]), best_p


def nested(df, name, feats, configs):
    t0 = time.time()
    blocks = np.unique(df["block"].values)
    out = Parallel(n_jobs=N_JOBS)(
        delayed(outer_fold)(df, feats, b, configs) for b in blocks)
    pred = np.zeros(len(df))
    y = df["PDI"].values
    print(f"\n[3] {name}  features={feats}  ({time.time() - t0:.0f}s)")
    for b, te_idx, p_te, best_p in out:
        pred[te_idx] = p_te
        print(f"    held-out block {b}: chosen {best_p}")
    return pred


def per_block(df, pred, label):
    y = df["PDI"].values
    blocks = df["block"].values
    print(f"    per-block ({label}):  block  RMSE  bias  within-R2")
    for b in np.unique(blocks):
        m = blocks == b
        mse = np.mean((y[m] - pred[m]) ** 2)
        within = 1 - mse / (np.var(y[m]) + 1e-9)
        print(f"      {b:>5}  {np.sqrt(mse):6.2f}  {np.mean(pred[m] - y[m]):7.2f}"
              f"  {within:8.3f}")


def main():
    # Delete any results file not written by a script
    unwritten_files = [
        "results/features_git_diff.patch",
        "results/run_wild_cluster_bootstrap.py",
        "results/s0_s1_side_by_side_table.csv",
        "results/wild_cluster_bootstrap_table.csv",
        "scripts/clean_unwritten_results.py",
    ]
    for rel_path in unwritten_files:
        full_path = os.path.join(REPO_ROOT, rel_path)
        if os.path.exists(full_path):
            os.remove(full_path)
            print(f"Removed unwritten file: {rel_path}")

    duplicate_check()

    df = pd.read_csv(FEATURES_CSV)
    y = df["PDI"].values
    print(f"\nfeatures file: {FEATURES_CSV}  rows={len(df)}  "
          f"blocks={sorted(df['block'].unique())}")

    p0 = climatology_baseline(df)
    r2_p0 = float(r2_score(y, p0))
    rmse_p0 = float(rmse(y, p0))
    print(f"\n[2] Seasonal-climatology baseline (S1):  R2={r2_p0:.4f}"
          f"  RMSE={rmse_p0:.4f}")
    per_block(df, p0, "climatology")

    configs = list(ParameterSampler(PARAM_DIST, n_iter=N_CONFIGS,
                                    random_state=SEED))
    print(f"\nrandom-search grid: {len(configs)} configs, seed {SEED}")

    results = {}
    for name, feats in SPECS.items():
        pred = nested(df, name, feats, configs)
        results[name] = pred
        print(f"    >>> {name}: S1 R2={r2_score(y, pred):.4f}  "
              f"RMSE={rmse(y, pred):.4f}")
        per_block(df, pred, name)

    print("\nSUMMARY (S1, pooled)")
    print(f"  climatology baseline : R2={r2_p0:.4f}  RMSE={rmse_p0:.3f}")
    for name, pred in results.items():
        print(f"  {name:<20}: R2={r2_score(y, pred):.4f}  RMSE={rmse(y, pred):.3f}")

    # Write summary to results/independent_check_summary.csv
    summary_rows = [
        {
            "model": "climatology baseline",
            "features": "stage, season_kharif (training block interpolation)",
            "s1_r2": round(r2_p0, 4),
            "s1_rmse": round(rmse_p0, 4),
        }
    ]
    for name, pred in results.items():
        summary_rows.append({
            "model": name,
            "features": ", ".join(SPECS[name]),
            "s1_r2": round(float(r2_score(y, pred)), 4),
            "s1_rmse": round(float(rmse(y, pred)), 4),
        })
    df_summary = pd.DataFrame(summary_rows)
    os.makedirs(os.path.dirname(SUMMARY_CSV), exist_ok=True)
    df_summary.to_csv(SUMMARY_CSV, index=False)
    print(f"\nSaved summary to: {SUMMARY_CSV}")


class TeeLogger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


if __name__ == "__main__":
    tee = TeeLogger(LOG_PATH)
    orig_stdout = sys.stdout
    sys.stdout = tee
    try:
        main()
    finally:
        sys.stdout = orig_stdout
        tee.close()
