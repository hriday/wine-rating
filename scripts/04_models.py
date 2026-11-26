"""
Phase 4: train and test models on past vintages - strictly.

Experiments (each saved to outputs/results/predictions_<name>.csv):
  reg_pooled      regression, all regions together (+ region as one-hot columns)
  reg_region      regression, a separate model per region
  reg_pooled_year like reg_pooled + vintage year as a feature, incl. a "trend only" baseline
                  -> does weather add anything beyond "later years score higher"?
  clf_pooled      classification: great = score >= THRESHOLD
  transfer        leave-one-REGION-out on "unusual for this region" features/targets
                  -> can we predict a region the model has never seen? (the Okanagan case)

Evaluation schemes:
  lovo      leave-one-vintage-out: hold out one year (all regions), train on the rest, repeat.
  temporal  train on vintages <= latest-10, test on the latest 10 (extrapolation into a
            warmer climate - the closest thing to predicting the future).
  loro      leave-one-region-out (transfer experiment only).

Usage (from the project root):
  .venv/bin/python scripts/04_models.py              # runs missing experiments (~1-1.5 h first time with 37 charts)
  .venv/bin/python scripts/04_models.py --force      # rerun everything
  .venv/bin/python scripts/04_models.py --quick      # smoke test: 3 LOVO folds, writes to outputs/results/quick/
Outputs: predictions_*.csv, metrics_regression.csv, metrics_classification.csv,
         metrics_by_region.csv, class_balance.csv, run_info.json
"""

import json
import sys
import time
import warnings
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import wine_models as wm  # noqa: E402

warnings.filterwarnings("ignore")  # TabPFN/TabICL/sklearn are chatty on tiny data

THRESHOLD = 92          # "great vintage" cut-off for classification
FORCE = "--force" in sys.argv
QUICK = "--quick" in sys.argv
OUT = Path("outputs/results") / ("quick" if QUICK else "")
OUT.mkdir(parents=True, exist_ok=True)

# --- Data ----------------------------------------------------------------------
df = pd.read_csv("outputs/results/modelling_table.csv")
df = df[df["in_main_chart"] == 1].reset_index(drop=True)   # Okanagan stays out (see CLAUDE.md)
dummies = pd.get_dummies(df["region"], prefix="region", dtype=float)
DUMMIES = list(dummies.columns)
df = pd.concat([df, dummies], axis=1)
df["great"] = (df["score"] >= THRESHOLD).astype(int)
print(f"{len(df)} rated vintages, {df.region.nunique()} regions, TabPFN weights: {wm.TABPFN_VERSION}")


def columns_for(colset, pooled, with_year):
    cols = {"weather": wm.FEATURES, "linear3": wm.LINEAR3, "none": []}[colset].copy()
    if pooled:
        cols += DUMMIES
    if with_year:
        cols += ["vintage"]
    return cols or DUMMIES[:1]  # Mean/Majority ignore X, but sklearn needs >= 1 column


def drop_constant(Xtr, Xte):
    """Drop columns with one value in the training rows (e.g. frost_days is always 0 in Napa)."""
    keep = [c for c in Xtr.columns if Xtr[c].nunique() > 1] or list(Xtr.columns[:1])
    return Xtr[keep], Xte[keep]


# --- Train/test splits -----------------------------------------------------------
def lovo_splits(d):
    years = sorted(d["vintage"].unique())
    if QUICK:
        years = years[-3:]
    for v in years:
        yield f"lovo:{v}", d.index[d.vintage != v], d.index[d.vintage == v]


def temporal_split(d):
    cutoff = d["vintage"].max() - 9          # test = latest 10 vintages
    yield f"temporal:>={cutoff}", d.index[d.vintage < cutoff], d.index[d.vintage >= cutoff]


def run(d, models, splits, target, pooled, with_year=False, task="regression", note=""):
    """Fit every model on every split; return one row per test prediction."""
    rows = []
    for name, (factory, colset) in models.items():
        cols = columns_for(colset, pooled, with_year)
        t0 = time.time()
        for split_name, tr, te in splits():
            Xtr, Xte = drop_constant(d.loc[tr, cols], d.loc[te, cols])
            ytr = d.loc[tr, target]
            model = factory()
            if isinstance(model, wm.TunedCatBoost):
                model.fit(Xtr, ytr, groups=d.loc[tr, "vintage"])
            else:
                model.fit(Xtr, ytr)
            out = d.loc[te, ["region", "vintage", target]].rename(columns={target: "y"})
            out["model"], out["split"] = name, split_name
            if task == "regression":
                out["pred"] = model.predict(Xte)
                q = wm.predict_quantiles(name, model, Xte)
                if q is not None:
                    out["q10"], out["q50"], out["q90"] = q[:, 0], q[:, 1], q[:, 2]
            else:
                proba = model.predict_proba(Xte)
                out["pred"] = proba[:, 1] if proba.shape[1] == 2 else 0.0  # P(great)
            rows.append(out)
        print(f"    {name:28} {time.time() - t0:6.1f}s {note}")
    return pd.concat(rows, ignore_index=True)


def experiment(name, fn):
    """Run fn() unless its predictions file exists (rerunnable; --force to redo)."""
    path = OUT / f"predictions_{name}.csv"
    if path.exists() and not FORCE:
        print(f"[{name}] using cached {path}")
        return pd.read_csv(path)
    print(f"[{name}]")
    t0 = time.time()
    preds = fn()
    preds.insert(0, "experiment", name)
    preds.to_csv(path, index=False)
    print(f"  done in {(time.time() - t0) / 60:.1f} min -> {path}")
    return preds


# --- Experiments ------------------------------------------------------------------
def reg_pooled():
    m = wm.regressors(pooled=True)
    return pd.concat([run(df, m, lambda: lovo_splits(df), "score", True, note="lovo"),
                      run(df, m, lambda: temporal_split(df), "score", True, note="temporal")])


def reg_region():
    parts = []
    for region, d in df.groupby("region"):
        print(f"  region {region} ({len(d)} vintages)")
        m = wm.regressors(pooled=False)
        # With 37 charts this is ~1,000 refits per model, so keep the fast models only.
        m = {k: m[k] for k in ["Mean", "Linear (3 features)", "Ridge (all features)", "TabPFN"]}
        parts += [run(d, m, lambda: lovo_splits(d), "score", False, note="lovo"),
                  run(d, m, lambda: temporal_split(d), "score", False, note="temporal")]
    return pd.concat(parts)


def reg_pooled_year():
    m = wm.regressors(pooled=True)
    m = {"Trend only (region + year)": (lambda: wm.LinearRegression(), "none"),
         **{k: m[k] for k in ["Ridge (all features)", "CatBoost (tuned)", "TabICL", "TabPFN"]}}
    return pd.concat([run(df, m, lambda: lovo_splits(df), "score", True, with_year=True, note="lovo"),
                      run(df, m, lambda: temporal_split(df), "score", True, with_year=True, note="temporal")])


def clf_pooled():
    m = wm.classifiers()
    return pd.concat([run(df, m, lambda: lovo_splits(df), "great", True, task="clf", note="lovo"),
                      run(df, m, lambda: temporal_split(df), "great", True, task="clf", note="temporal")])


def transfer():
    """Leave-one-region-out. Everything is expressed relative to each region's own normal:
      features: z-score vs that region's 1991-2020 weather (weather only - no scores used)
      target:   z-score of the vintage score within its region
    so a model trained on 5 regions can be applied to a 6th it has never seen."""
    # Every region is measured against the SAME 1991-2020 normal (regions added later only
    # have weather from 1990, so a since-1951 baseline would make them look different).
    d = df.copy()
    allf = pd.read_csv("outputs/results/features_all.csv")
    norm = allf[allf.vintage.between(1991, 2020)].groupby("region")[wm.FEATURES]
    mu = pd.DataFrame(list(allf.region.map(norm.mean().to_dict("index"))), index=allf.index)
    sd = pd.DataFrame(list(allf.region.map(norm.std().to_dict("index"))), index=allf.index)
    allf[wm.FEATURES] = ((allf[wm.FEATURES] - mu[wm.FEATURES]) / sd[wm.FEATURES].replace(0, np.nan)).fillna(0)
    d = d.drop(columns=wm.FEATURES).merge(allf[["region", "vintage"] + wm.FEATURES], on=["region", "vintage"])
    d["score_z"] = d.groupby("region")["score"].transform(lambda s: (s - s.mean()) / s.std())
    m = wm.regressors(pooled=False)
    m = {k: m[k] for k in ["Mean", "Ridge (all features)", "CatBoost (tuned)", "TabICL", "TabPFN"]}
    regions = sorted(d.region.unique())

    def loro():
        for r in regions:
            yield f"loro:{r}", d.index[d.region != r], d.index[d.region == r]
    return run(d, m, loro, "score_z", pooled=False, note="loro")


preds = {
    "reg_pooled": experiment("reg_pooled", reg_pooled),
    "reg_region": experiment("reg_region", reg_region),
    "reg_pooled_year": experiment("reg_pooled_year", reg_pooled_year),
    "clf_pooled": experiment("clf_pooled", clf_pooled),
    "transfer": experiment("transfer", transfer),
}


# --- Metrics ----------------------------------------------------------------------
def reg_metrics(p):
    """MAE/RMSE in score points. R2 = share of variance explained (0 = no better than the
    test-set average, negative = worse). R2_within = share of the variance *within each region*
    explained: pooled data mixes regions with different averages, which flatters plain R2."""
    y, f = p["y"].to_numpy(), p["pred"].to_numpy()
    sse = ((y - f) ** 2).sum()
    within = ((p["y"] - p.groupby("region")["y"].transform("mean")) ** 2).sum()
    res = {"n": len(p), "MAE": mean_absolute_error(y, f), "RMSE": mean_squared_error(y, f) ** 0.5,
           "R2": 1 - sse / ((y - y.mean()) ** 2).sum(), "R2_within": 1 - sse / within}
    if "q10" in p and p["q10"].notna().any():
        res["coverage_10_90"] = ((p.y >= p.q10) & (p.y <= p.q90)).mean()
        res["band_width"] = (p.q90 - p.q10).mean()
    return res


preds_all = pd.concat([preds[k] for k in ["reg_pooled", "reg_region", "reg_pooled_year", "transfer"]])
preds_all["eval"] = preds_all["split"].str.split(":").str[0]
reg_rows, region_rows = [], []
for (exp, ev, model), p in preds_all.groupby(["experiment", "eval", "model"], sort=False):
    reg_rows.append({"experiment": exp, "eval": ev, "model": model, **reg_metrics(p)})
    for region, pr in p.groupby("region"):
        region_rows.append({"experiment": exp, "eval": ev, "model": model, "region": region,
                            **reg_metrics(pr)})
reg_m = pd.DataFrame(reg_rows)
reg_m.to_csv(OUT / "metrics_regression.csv", index=False)
pd.DataFrame(region_rows).to_csv(OUT / "metrics_by_region.csv", index=False)

clf = preds["clf_pooled"].copy()
clf["eval"] = clf["split"].str.split(":").str[0]
clf_rows = []
for (ev, model), p in clf.groupby(["eval", "model"], sort=False):
    base = max(p.y.mean(), 1 - p.y.mean())   # accuracy of always guessing the commoner class
    auc = roc_auc_score(p.y, p.pred) if p.y.nunique() == 2 else np.nan
    clf_rows.append({"eval": ev, "model": model, "n": len(p), "share_great": p.y.mean(),
                     "ROC_AUC": auc, "accuracy": accuracy_score(p.y, p.pred >= 0.5),
                     "base_rate_accuracy": base})
clf_m = pd.DataFrame(clf_rows)
clf_m.to_csv(OUT / "metrics_classification.csv", index=False)

balance = df.groupby("region")["great"].agg(n="size", great="sum")
balance.loc["ALL"] = [len(df), df.great.sum()]
balance["share_great"] = (balance.great / balance.n).round(2)
balance.to_csv(OUT / "class_balance.csv")

json.dump({"date": str(date.today()), "seed": wm.SEED, "threshold": THRESHOLD,
           "tabpfn_weights": wm.TABPFN_VERSION, "quick": QUICK, "rows": len(df),
           "versions": {p: version(p) for p in ["tabpfn", "tabicl", "catboost", "scikit-learn"]}},
          open(OUT / "run_info.json", "w"), indent=2)

# --- Print summary ----------------------------------------------------------------
pd.set_option("display.width", 160)
fmt = {"float_format": "%.2f", "index": False}
for exp in ["reg_pooled", "reg_region", "reg_pooled_year", "transfer"]:
    t = reg_m[reg_m.experiment == exp].drop(columns="experiment")
    print(f"\n=== {exp} ===")
    print(t.to_string(**fmt))
print(f"\n=== clf_pooled (great = score >= {THRESHOLD}) ===")
print(clf_m.to_string(**fmt))
print("\nclass balance:\n" + balance.to_string())
