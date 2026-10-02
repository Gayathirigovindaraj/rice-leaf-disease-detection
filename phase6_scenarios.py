"""
Phase 6 (closed form): ASSUMED-SLOPE yield-loss scenarios.  Run from d:\\capstone:

    python -u phase6_scenarios.py

IMPORTANT - what this is and is not
  * The dataset has NO yield data. The damage slopes below are ASSUMPTIONS
    (scenarios), not estimates, and are not taken from any literature table.
  * Yield loss (%) = slope x terminal PDI (%), capped at 100, no intercept.
  * Healthy yield is an input you must set from a source you can cite.
  * Season is confounded with cultivar (ADT 43 vs BPT 5204) and with weather,
    so differences between Kharif and Rabi must not be attributed to weather.

Outputs (written by this script):
  results/phase6_yield_loss_scenarios.csv
  results/phase6_README.md
"""
import os
import numpy as np
import pandas as pd

FEATURES_CSV = "data/processed/features_F3.csv"
SLOPES = [0.2, 0.4, 0.6, 0.8]      # % yield loss per 1% terminal PDI (ASSUMED)
Y_HEALTHY_T_HA = 5.0               # ASSUMPTION: replace with a cited value
OUT_CSV = "results/phase6_yield_loss_scenarios.csv"
OUT_MD = "results/phase6_README.md"


def trapezoid(y, x):
    y, x = np.asarray(y, float), np.asarray(x, float)
    return float(np.sum((y[:-1] + y[1:]) / 2.0 * np.diff(x)))


def climatology_terminal(df, held_block):
    """Out-of-block prediction of terminal PDI: mean of same-season training
    blocks, aligned on 'stage' by interpolation, evaluated at the held-out
    block's final stage. The held-out block is never used."""
    te = df[df["block"] == held_block].sort_values("week_in_season")
    season = te["season_kharif"].iloc[0]
    stage_end = te["stage"].iloc[-1]
    vals = []
    for b in df["block"].unique():
        if b == held_block:
            continue
        sub = df[(df["block"] == b) & (df["season_kharif"] == season)]
        if len(sub) == 0:
            continue
        sub = sub.sort_values("stage")
        vals.append(np.interp(stage_end, sub["stage"].values, sub["PDI"].values))
    return float(np.mean(vals))


def main():
    df = pd.read_csv(FEATURES_CSV)
    rows = []
    for b in sorted(df["block"].unique()):
        sub = df[df["block"] == b].sort_values("week_in_season")
        obs_term = float(sub["PDI"].iloc[-1])
        pred_term = climatology_terminal(df, b)
        audpc = trapezoid(sub["PDI"].values, sub["week_in_season"].values)
        for basis, pdi in (("observed_terminal_PDI", obs_term),
                           ("outofblock_climatology_terminal_PDI", pred_term)):
            for s in SLOPES:
                yl = min(100.0, s * pdi)
                rows.append({
                    "block": b,
                    "year": sub["year"].iloc[0],
                    "season": sub["season"].iloc[0],
                    "basis": basis,
                    "terminal_PDI_pct": round(pdi, 2),
                    "AUDPC_observed": round(audpc, 1),
                    "ASSUMED_slope": s,
                    "yield_loss_pct": round(yl, 2),
                    "yield_loss_t_ha": round(yl / 100.0 * Y_HEALTHY_T_HA, 3),
                    "ASSUMED_healthy_yield_t_ha": Y_HEALTHY_T_HA,
                })
    out = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    out.to_csv(OUT_CSV, index=False)

    wide = (out[out["basis"] == "observed_terminal_PDI"]
            .pivot_table(index=["block", "year", "season", "terminal_PDI_pct"],
                         columns="ASSUMED_slope", values="yield_loss_pct")
            .reset_index())
    print(wide.to_string(index=False))

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(
            "# Phase 6: yield-loss scenarios (ASSUMED slopes)\n\n"
            "- No yield data exist in the dataset; slopes "
            f"{SLOPES} are assumptions, not estimates.\n"
            "- Yield loss % = slope x terminal PDI %, capped at 100, "
            "no intercept.\n"
            f"- Healthy yield {Y_HEALTHY_T_HA} t/ha is an assumption "
            "to be replaced by a cited value.\n"
            "- Season is confounded with cultivar (ADT 43 vs BPT 5204) and "
            "weather; do not attribute Kharif/Rabi differences to weather.\n"
            "- A literature-based damage function requires a verified "
            "meta-table (DOI per row); none is used here.\n"
            "- Files: results/phase6_yield_loss_scenarios.csv\n")
    print(f"\nWrote {OUT_CSV} and {OUT_MD}")


if __name__ == "__main__":
    main()