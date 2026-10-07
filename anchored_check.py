"""
Anchored forecasts: can the first scouting observation of a season improve
season-blocked prediction of PDI?   Run from d:\\capstone:  python -u anchored_check.py

PRE-SPECIFIED, SECONDARY analysis.  Report it whatever the result.
Setting: at the start of a season the first PDI reading (pdi0) is known; we
predict PDI for all later weeks of that season.  Evaluation is leave-one-season-
out; the first week of each season is excluded from scoring (it would be trivial).

Models (all use only training seasons for fitting):
  climatology        : mean trajectory of same-season training seasons (no anchor)
  clim_offset        : climatology + (pdi0 - climatology at the first stage)
  xgb_m2             : XGBoost on stage, season_kharif          (no anchor)
  xgb_anchored       : XGBoost on stage, season_kharif, pdi0
  ridge_anchored     : Ridge on stage, season_kharif, pdi0

With 7 training seasons pdi0 takes only 7 distinct values, so tree models can
use it as a season identifier; the leave-one-season-out score is the test.

Writes results/anchored_forecast_check.csv.   UNTESTED on your machine.
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

FEATURES_CSV = "data/processed/features_F3.csv"
PARAMS = dict(max_depth=3, learning_rate=0.05, n_estimators=100,
              min_child_weight=3, random_state=42, verbosity=0, n_jobs=1)


def climatology_curve(df, held, stage_te, season):
    curves = []
    for tb in df["block"].unique():
        if tb == held:
            continue
        sub = df[(df["block"] == tb) &
                 (df["season_kharif"] == season)].sort_values("stage")
        if len(sub):
            curves.append(np.interp(stage_te, sub["stage"].values,
                                    sub["PDI"].values))
    return np.mean(curves, axis=0)


def main():
    df = pd.read_csv(FEATURES_CSV).sort_values(["block", "week_in_season"])
    df = df.reset_index(drop=True)
    first = df.groupby("block").head(1).set_index("block")["PDI"]
    df["pdi0"] = df["block"].map(first)
    is_first = df.groupby("block").cumcount().values == 0

    names = ["climatology", "clim_offset", "xgb_m2", "xgb_anchored",
             "ridge_anchored"]
    pred = {n: np.zeros(len(df)) for n in names}
    for b in sorted(df["block"].unique()):
        te = (df["block"] == b).values
        tr = ~te
        te_df = df[te]
        season = te_df["season_kharif"].iloc[0]
        curve = climatology_curve(df, b, te_df["stage"].values, season)
        pred["climatology"][te] = curve
        pred["clim_offset"][te] = curve + (te_df["pdi0"].iloc[0] - curve[0])
        for name, feats, mk in [
            ("xgb_m2", ["stage", "season_kharif"],
             lambda: xgb.XGBRegressor(**PARAMS)),
            ("xgb_anchored", ["stage", "season_kharif", "pdi0"],
             lambda: xgb.XGBRegressor(**PARAMS)),
            ("ridge_anchored", ["stage", "season_kharif", "pdi0"],
             lambda: Ridge(alpha=1.0)),
        ]:
            m = mk()
            m.fit(df.loc[tr, feats].values, df.loc[tr, "PDI"].values)
            pred[name][te] = m.predict(te_df[feats].values)

    y = df["PDI"].values
    score = ~is_first
    rows = []
    print("Scored rows (first week of each season excluded):", int(score.sum()))
    print(f"{'model':16s} {'RMSE':>7s} {'R2':>7s} | excl. block 1: "
          f"{'RMSE':>7s} {'R2':>7s} | per-season RMSE")
    for n in names:
        m_all = score
        m_no1 = score & (df["block"].values != 1)
        rm = lambda mask: float(np.sqrt(np.mean((y[mask] - pred[n][mask]) ** 2)))
        r2 = lambda mask: float(r2_score(y[mask], pred[n][mask]))
        per = [float(np.sqrt(np.mean(
            (y[score & (df['block'].values == b)] -
             pred[n][score & (df['block'].values == b)]) ** 2)))
            for b in sorted(df["block"].unique())]
        rows.append(dict(model=n, rmse=rm(m_all), r2=r2(m_all),
                         rmse_excl_block1=rm(m_no1), r2_excl_block1=r2(m_no1),
                         **{f"rmse_block{b}": v for b, v in
                            zip(sorted(df['block'].unique()), per)}))
        print(f"{n:16s} {rm(m_all):7.3f} {r2(m_all):7.3f} | "
              f"{'':14s}{rm(m_no1):7.3f} {r2(m_no1):7.3f} | "
              + " ".join(f"{v:5.2f}" for v in per))
    pd.DataFrame(rows).to_csv("results/anchored_forecast_check.csv", index=False)
    print("\nWrote results/anchored_forecast_check.csv")
    print("Report this whatever the result; label it a secondary analysis "
          "(use of the first scouting observation).")


if __name__ == "__main__":
    main()