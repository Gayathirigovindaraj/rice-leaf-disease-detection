"""
Phase 7 (narrow version).  Run from d:\\capstone:   python -u phase7_figures.py

Produces (all written by this script):
  results/fig1_leakage_gap_bars.png      + fig1_leakage_gap_table.csv
  results/fig2_predicted_vs_observed_blocks.png + fig2_conformal_summary.csv
  results/fig6_shap_stability_heatmap.png + phase7_shap_sanity_table.csv

Scope: Figure 1, Figure 2, SHAP block-stability for the delta-PDI model and a
physical-sanity table.  No extension recommendations, no counterfactuals, no yield loss.

Notes
 * Figure 1 tier 1 uses 5-fold CV on the raw 249 rows (not the paper's 80/20
   split); tier 2 = same on the 144 unique rows; tier 3 = leave-one-block-out.
 * SHAP values come from XGBoost's built-in TreeSHAP (pred_contribs), so the
   'shap' package is not needed.  SHAP is descriptive, not causal.
 * UNTESTED on your machine: if a column name differs the error will say which.
"""
import os
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kendalltau, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RepeatedKFold
from sklearn.metrics import r2_score

FEATURES_CSV = "data/processed/features_F3.csv"
RAW_CSV = "data/raw/rbsd.csv"
OUT = "results"
SEED = 42
XGB_PARAMS = dict(max_depth=3, learning_rate=0.05, n_estimators=100,
                  min_child_weight=3, random_state=SEED, verbosity=0, n_jobs=1)
XGB_SHALLOW = dict(max_depth=2, learning_rate=0.05, n_estimators=100,
                   min_child_weight=3, random_state=SEED, verbosity=0, n_jobs=1)


def make_xgb():
    return xgb.XGBRegressor(**XGB_PARAMS)


def make_rf():
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=3,
                                 random_state=SEED, n_jobs=1)


# ----------------------------------------------------------------- Figure 1
def random_cv_r2(fn, X, y, n_repeats=10):
    rkf = RepeatedKFold(n_splits=5, n_repeats=n_repeats, random_state=SEED)
    preds = np.zeros((n_repeats, len(y)))
    for i, (tr, te) in enumerate(rkf.split(X)):
        m = fn()
        m.fit(X[tr], y[tr])
        preds[i // 5, te] = m.predict(X[te])
    r2s = [r2_score(y, p) for p in preds]
    return float(np.mean(r2s)), float(np.std(r2s))


def blocked_r2(fn, X, y, groups):
    pred = np.zeros(len(y))
    for g in np.unique(groups):
        te = groups == g
        m = fn()
        m.fit(X[~te], y[~te])
        pred[te] = m.predict(X[te])
    return float(r2_score(y, pred))


def figure1():
    raw = pd.read_csv(RAW_CSV)
    df = pd.read_csv(FEATURES_CSV)
    feats = ["tmax", "tmin", "RH"]
    models = {"XGBoost": make_xgb, "Random Forest": make_rf}
    rows = []
    for target in ["PDI", "A"]:
        for name, fn in models.items():
            t1m, t1s = random_cv_r2(fn, raw[feats].values, raw[target].values)
            t2m, t2s = random_cv_r2(fn, df[feats].values, df[target].values)
            t3 = blocked_r2(fn, df[feats].values, df[target].values,
                            df["block"].values)
            rows.append(dict(target=target, model=name,
                             tier1_raw_random=t1m, tier1_sd=t1s,
                             tier2_dedup_random=t2m, tier2_sd=t2s,
                             tier3_dedup_blocked=t3))
            print(f"[fig1] {target:3s} {name:13s} "
                  f"raw-random {t1m:6.3f} | dedup-random {t2m:6.3f} | "
                  f"dedup-blocked {t3:6.3f}")
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{OUT}/fig1_leakage_gap_table.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    labels = ["Raw, random\n(249 rows)", "Deduplicated,\nrandom (144)",
              "Deduplicated,\nblocked (144)"]
    colors = ["#c0392b", "#e67e22", "#2c7fb8"]
    for ax, target in zip(axes, ["PDI", "A"]):
        sub = tab[tab["target"] == target].reset_index(drop=True)
        width = 0.35
        for k, (_, r) in enumerate(sub.iterrows()):
            vals = [r["tier1_raw_random"], r["tier2_dedup_random"],
                    r["tier3_dedup_blocked"]]
            errs = [r["tier1_sd"], r["tier2_sd"], 0.0]
            x = np.arange(3) + (k - 0.5) * width
            ax.bar(x, vals, width, yerr=errs, color=colors, alpha=0.9 - 0.35 * k,
                   edgecolor="black", linewidth=0.6, capsize=2,
                   label=r["model"])
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(labels, fontsize=8)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"Target: {target} (features: tmax, tmin, RH)")
        ax.set_ylabel("R$^2$" if target == "PDI" else "")
    handles = [plt.Rectangle((0, 0), 1, 1, color="grey", alpha=0.9),
               plt.Rectangle((0, 0), 1, 1, color="grey", alpha=0.55)]
    axes[0].legend(handles, ["XGBoost (left bar)", "Random forest (right bar)"],
                   fontsize=8, loc="upper right")
    fig.suptitle("Validation leakage: duplicated rows and within-season "
                 "autocorrelation inflate R$^2$", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_leakage_gap_bars.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------- Figure 2
def climatology_curve(df, held, stage_te, season):
    curves = []
    for b in df["block"].unique():
        if b == held:
            continue
        sub = df[(df["block"] == b) & (df["season_kharif"] == season)]
        if len(sub) == 0:
            continue
        sub = sub.sort_values("stage")
        curves.append(np.interp(stage_te, sub["stage"].values,
                                sub["PDI"].values))
    return np.mean(curves, axis=0)


def conformal_q(df, feats, held, alpha=0.10):
    tr = df[df["block"] != held]
    resid = []
    for b in tr["block"].unique():
        a = tr[tr["block"] != b]
        t = tr[tr["block"] == b]
        m = xgb.XGBRegressor(**XGB_PARAMS)
        m.fit(a[feats].values, a["PDI"].values)
        resid.extend(np.abs(t["PDI"].values - m.predict(t[feats].values)))
    resid = np.sort(np.array(resid))
    k = int(np.ceil((len(resid) + 1) * (1 - alpha)))
    return float(resid[min(k, len(resid)) - 1])


def figure2():
    df = pd.read_csv(FEATURES_CSV).sort_values(["block", "week_in_season"])
    feats = ["stage", "season_kharif"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5), sharey=True)
    rows = []
    for ax, b in zip(axes.ravel(), sorted(df["block"].unique())):
        tr = df[df["block"] != b]
        te = df[df["block"] == b]
        m = xgb.XGBRegressor(**XGB_PARAMS)
        m.fit(tr[feats].values, tr["PDI"].values)
        pred = m.predict(te[feats].values)
        q = conformal_q(df, feats, b)
        lo, hi = np.clip(pred - q, 0, 100), np.clip(pred + q, 0, 100)
        clim = climatology_curve(df, b, te["stage"].values,
                                 te["season_kharif"].iloc[0])
        y = te["PDI"].values
        covered = float(np.mean((y >= lo) & (y <= hi)))
        rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
        rows.append(dict(block=b, year=te["year"].iloc[0],
                         season=te["season"].iloc[0], rmse_M2=rmse,
                         conformal_halfwidth=q, coverage=covered))
        wk = te["week_in_season"].values
        ax.fill_between(wk, lo, hi, color="#9ecae1", alpha=0.5,
                        label="90% conformal band")
        ax.plot(wk, y, "k-o", ms=3, label="observed")
        ax.plot(wk, pred, color="#08519c", label="M2 (stage+season)")
        ax.plot(wk, clim, "--", color="grey", label="seasonal climatology")
        ax.set_title(f"Block {b}: {te['year'].iloc[0]} {te['season'].iloc[0]}"
                     f" (RMSE {rmse:.1f})", fontsize=9)
        ax.set_xlabel("week in season")
    axes[0, 0].set_ylabel("PDI (%)")
    axes[1, 0].set_ylabel("PDI (%)")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Out-of-block predictions with leave-one-block-out conformal "
                 "bands", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_predicted_vs_observed_blocks.png", dpi=200)
    plt.close(fig)
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{OUT}/fig2_conformal_summary.csv", index=False)
    print(f"[fig2] pooled coverage {tab['coverage'].mean():.3f}; "
          f"mean half-width {tab['conformal_halfwidth'].mean():.1f} PDI points")


# --------------------------------------------- SHAP stability, delta-PDI model
EXPECTED = {"RF_lag1": "+", "LWP_lag1": "+", "RH_lag1": "+",
            "dewpoint_depression_lag1": "-"}   # tmax/tmin: no strong prior


def delta_frame(df):
    d = df.sort_values(["block", "week_in_season"]).copy()
    d["dPDI"] = d.groupby("block")["PDI"].diff()
    base = ["RF", "LWP", "tmax", "tmin", "RH", "dewpoint_depression"]
    for c in base:
        d[c + "_lag1"] = d.groupby("block")[c].shift(1)
    feats = [c + "_lag1" for c in base]
    d = d.dropna(subset=["dPDI"] + feats).reset_index(drop=True)
    return d, feats


def figure6():
    d, feats = delta_frame(pd.read_csv(FEATURES_CSV))
    X, y, g = d[feats].values, d["dPDI"].values, d["block"].values
    blocks = sorted(np.unique(g))
    print(f"[shap] delta-PDI transitions: {len(d)} across {len(blocks)} blocks")

    pred = np.zeros(len(y))
    base_pred = np.zeros(len(y))
    imp = np.zeros((len(blocks), len(feats)))
    direc = np.zeros((len(blocks), len(feats)))
    for i, b in enumerate(blocks):
        te = g == b
        m = xgb.XGBRegressor(**XGB_SHALLOW)
        m.fit(X[~te], y[~te])
        pred[te] = m.predict(X[te])
        season = d.loc[te, "season_kharif"].iloc[0]
        same = (~te) & (d["season_kharif"].values == season)
        base_pred[te] = y[same].mean()
        sv = m.get_booster().predict(xgb.DMatrix(X[~te]),
                                     pred_contribs=True)[:, :-1]
        imp[i] = np.abs(sv).mean(axis=0)
        for j in range(len(feats)):
            r = spearmanr(X[~te][:, j], sv[:, j])[0]
            direc[i, j] = 0.0 if np.isnan(r) else r
    lobo_delta_r2 = float(r2_score(y, pred))
    base_delta_r2 = float(r2_score(y, base_pred))
    print(f"[shap] leave-one-block-out R2 of delta-PDI model: "
          f"{lobo_delta_r2:.3f};  season-mean baseline: "
          f"{base_delta_r2:.3f}")
    import json
    with open(f"{OUT}/phase7_delta_pdi_lobo_r2.json", "w", encoding="utf-8") as f:
        json.dump({
            "delta_pdi_lobo_r2": round(lobo_delta_r2, 3),
            "season_mean_baseline_r2": round(base_delta_r2, 3)
        }, f, indent=2)

    tau = np.eye(len(blocks))
    for i in range(len(blocks)):
        for j in range(len(blocks)):
            if i != j:
                tau[i, j] = kendalltau(imp[i], imp[j])[0]
    off = tau[~np.eye(len(blocks), dtype=bool)]
    print(f"[shap] mean pairwise Kendall tau of feature rankings: "
          f"{np.nanmean(off):.3f}")

    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(tau, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(blocks)))
    ax.set_yticks(range(len(blocks)))
    ax.set_xticklabels([f"-B{b}" for b in blocks], fontsize=8)
    ax.set_yticklabels([f"-B{b}" for b in blocks], fontsize=8)
    for i in range(len(blocks)):
        for j in range(len(blocks)):
            ax.text(j, i, f"{tau[i, j]:.1f}", ha="center", va="center",
                    fontsize=7)
    ax.set_title("Kendall tau of SHAP feature rankings\n"
                 "(models trained leaving one block out)", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig6_shap_stability_heatmap.png", dpi=200)
    plt.close(fig)

    ranks = (-imp).argsort(axis=1).argsort(axis=1) + 1
    rows = []
    for j, f in enumerate(feats):
        mean_dir = float(direc[:, j].mean())
        exp = EXPECTED.get(f, "?")
        obs = "+" if mean_dir > 0.1 else "-" if mean_dir < -0.1 else "~0"
        rows.append(dict(feature=f, mean_abs_shap=float(imp[:, j].mean()),
                         sd_across_folds=float(imp[:, j].std()),
                         mean_rank=float(ranks[:, j].mean()),
                         mean_spearman_value_vs_shap=mean_dir,
                         expected_direction=exp, observed_direction=obs,
                         consistent=("n/a" if exp == "?" else str(exp == obs))))
    tab = pd.DataFrame(rows).sort_values("mean_rank")
    tab.to_csv(f"{OUT}/phase7_shap_sanity_table.csv", index=False)
    print(tab.to_string(index=False))


def main():
    os.makedirs(OUT, exist_ok=True)
    figure1()
    figure2()
    figure6()
    print("\nWrote figures and tables to results/")


if __name__ == "__main__":
    main()