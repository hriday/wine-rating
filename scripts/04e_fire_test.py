"""
Phase 4e: does adding wildfire (smoke) data improve the predictions?

An A/B test on the same rows. Satellite fire data starts in 2001, so we use every rated
vintage from 2001 on and compare, with the SAME leave-one-vintage-out test:
    A  weather          the usual weather features + region + vintage year
    B  weather + fire   the same, plus fire_frp_100km and fire_days_100km
If fire matters, B should miss by less overall, and especially in known smoke years.

Models: Ridge (linear), CatBoost (trees), TabICL (the site's model).
Run from the project root (~5-15 min):   .venv/bin/python scripts/04e_fire_test.py
Outputs: outputs/results/fire_test_metrics.csv, fire_test_predictions.csv
"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

sys.path.insert(0, str(Path(__file__).parent))
import wine_models as wm  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path("outputs/results")
MODELS = ["Ridge (all features)", "CatBoost (tuned)", "TabICL"]
# Years with documented smoke or fire damage near the region, chosen from news records
# BEFORE looking at results. Used only to report, never to train.
SMOKE_YEARS = {"napa": [2008, 2017, 2020], "ca_chardonnay": [2017, 2020], "ca_merlot": [2017, 2020],
               "ca_pinot": [2017, 2020], "ca_zinfandel": [2017, 2020], "ca_rhone": [2020],
               "oregon": [2020], "washington": [2020], "barossa": [2020], "victoria": [2020],
               "douro": [2017], "chile": [2017]}

df = pd.read_csv(OUT / "modelling_table.csv")
df = df[(df.in_main_chart == 1) & (df.vintage >= 2001) & df[wm.FIRE].notna().all(axis=1)].reset_index(drop=True)
if df.empty:
    sys.exit("No rated vintages with fire data yet. Run 01b_fetch_fires.py, 02_load.py, 03_build_features.py.")
dummies = pd.get_dummies(df["region"], prefix="region", dtype=float)
df = pd.concat([df, dummies], axis=1)
SETS = {"weather": wm.FEATURES + list(dummies.columns) + ["vintage"]}
SETS["weather + fire"] = SETS["weather"] + wm.FIRE
print(f"{len(df)} rated vintages from 2001 on, {df.region.nunique()} charts, {df.vintage.nunique()} vintages")

rows = []
factories = wm.regressors(pooled=True)
for name in MODELS:
    for set_name, cols in SETS.items():
        t0 = time.time()
        pred = np.full(len(df), np.nan)
        for v in sorted(df.vintage.unique()):  # leave one vintage out
            tr, te = df.vintage != v, df.vintage == v
            keep = [c for c in cols if df.loc[tr, c].nunique() > 1]
            model = factories[name][0]()
            if isinstance(model, wm.TunedCatBoost):
                model.fit(df.loc[tr, keep], df.loc[tr, "score"], groups=df.loc[tr, "vintage"])
            else:
                model.fit(df.loc[tr, keep], df.loc[tr, "score"])
            pred[te.values] = model.predict(df.loc[te, keep])
        rows.append(pd.DataFrame({"model": name, "features": set_name, "region": df.region,
                                  "vintage": df.vintage, "score": df.score, "pred": pred}))
        print(f"  {name:22} {set_name:15} MAE {mean_absolute_error(df.score, pred):.2f}  "
              f"R2 {r2_score(df.score, pred):.3f}  ({time.time() - t0:.0f}s)", flush=True)

preds = pd.concat(rows, ignore_index=True)
preds["miss"] = (preds.pred - preds.score).abs()
preds["smoke_year"] = [v in SMOKE_YEARS.get(r, []) for r, v in zip(preds.region, preds.vintage)]
preds.round(2).to_csv(OUT / "fire_test_predictions.csv", index=False)

met = (preds.groupby(["model", "features"])
       .apply(lambda g: pd.Series({"MAE": mean_absolute_error(g.score, g.pred), "R2": r2_score(g.score, g.pred),
                                   "MAE_smoke_years": g[g.smoke_year].miss.mean(),
                                   "MAE_other_years": g[~g.smoke_year].miss.mean(),
                                   "n_smoke": int(g.smoke_year.sum())}))
       .reset_index())
met.round(3).to_csv(OUT / "fire_test_metrics.csv", index=False)
print("\nOverall (all 2001+ vintages) and in documented smoke years:")
print(met.round(2).to_string(index=False))

print("\nDocumented smoke years, TabICL: critics vs prediction without / with fire")
t = preds[(preds.model == "TabICL") & preds.smoke_year].pivot_table(index=["region", "vintage", "score"],
                                                                     columns="features", values="pred")
print(t.round(1).to_string())

# --- Test 2: hold out one smoke-year row at a time -------------------------------------
# Leave-one-vintage-out is too strict for smoke: nearly all smoke damage in the scores is
# from ONE year (2020), so when 2020 is held out the model has never seen smoke hurt a score.
# Here we hold out just one region's smoke year (e.g. Oregon 2020) and keep the other
# regions' smoke years in training: "having seen smoke hurt Napa and California in 2020,
# does fire predict Oregon's dip?" Same rows for A and B, so the comparison stays fair.
print("\nTest 2: each documented smoke year held out on its own (other regions' smoke years kept)")
smoke_idx = [i for i, (r, v) in enumerate(zip(df.region, df.vintage)) if v in SMOKE_YEARS.get(r, [])]
rows2 = []
for name in MODELS:
    for set_name, cols in SETS.items():
        for i in smoke_idx:
            tr = df.index != i
            keep = [c for c in cols if df.loc[tr, c].nunique() > 1]
            model = factories[name][0]()
            if isinstance(model, wm.TunedCatBoost):
                model.fit(df.loc[tr, keep], df.loc[tr, "score"], groups=df.loc[tr, "vintage"])
            else:
                model.fit(df.loc[tr, keep], df.loc[tr, "score"])
            rows2.append({"model": name, "features": set_name, "region": df.region[i], "vintage": df.vintage[i],
                          "score": df.score[i], "pred": float(model.predict(df.loc[[i], keep])[0])})
p2 = pd.DataFrame(rows2)
p2["miss"] = (p2.pred - p2.score).abs()
p2.round(2).to_csv(OUT / "fire_test_smoke_holdout.csv", index=False)
print(p2.groupby(["model", "features"]).miss.mean().round(2).unstack().to_string())
print(p2[p2.model == "TabICL"].pivot_table(index=["region", "vintage", "score"], columns="features",
                                           values="pred").round(1).to_string())
