"""
Phase 4c: predict vintages that have no (final) score yet - a preview of what the
website would show.

1. Main-chart regions: TabICL, pooled, weather + region + vintage year (the best model in
   both the leave-one-vintage-out and temporal tests), trained on ALL rated vintages,
   predicts every unrated vintage with a complete season (up to 2025), with a 10-90% band.
2. Unscored regions (Okanagan etc.): no ratings, so we use the leave-one-region-out "transfer" recipe: TabICL
   trained on all scored regions, expressed relative to each region's own normal.
   Output is in standard deviations: +1 = about one "typical swing" better than an
   average year in that region, according to the patterns learned elsewhere.

Run from the project root:   .venv/bin/python scripts/04c_predict_recent.py
Output: outputs/results/forecast_recent.csv, forecast_unrated.csv (+ forecast_okanagan.csv)
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from tabicl import TabICLRegressor

sys.path.insert(0, str(Path(__file__).parent))
import wine_models as wm  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path("outputs/results")

feats = pd.read_csv(OUT / "features_all.csv")
rated = pd.read_csv(OUT / "modelling_table.csv")
rated = rated[rated.in_main_chart == 1]

# Preliminary (barrel-sample) critic ranges we deliberately kept out of training.
_pre = pd.read_csv("data/ratings_prelim.csv")
PRELIM = {(r, v): (lo, hi) for r, v, lo, hi in zip(_pre.region, _pre.vintage, _pre.low, _pre.high)}

# --- 1. Main regions, in score points -----------------------------------------
main = feats[feats.in_main_chart == 1].copy()
dummies = pd.get_dummies(main["region"], prefix="region", dtype=float)
main = pd.concat([main, dummies], axis=1)
cols = wm.FEATURES + list(dummies.columns) + ["vintage"]

main = main.merge(rated[["region", "vintage", "score"]], on=["region", "vintage"], how="left")
train = main[main.score.notna()]
last_rated = train.groupby("region").vintage.max()
todo = main[main.score.isna() & (main.vintage > main.region.map(last_rated))]

model = TabICLRegressor(random_state=wm.SEED).fit(train[cols], train["score"])
q = model.predict(todo[cols], output_type="quantiles", alphas=[0.1, 0.5, 0.9])
fc = todo[["region", "vintage"]].copy()
fc["q10"], fc["q50"], fc["q90"] = q[:, 0], q[:, 1], q[:, 2]
fc["prelim_low"] = [PRELIM.get((r, v), (np.nan, np.nan))[0] for r, v in zip(fc.region, fc.vintage)]
fc["prelim_high"] = [PRELIM.get((r, v), (np.nan, np.nan))[1] for r, v in zip(fc.region, fc.vintage)]
fc.round(1).to_csv(OUT / "forecast_recent.csv", index=False)
print("Unrated vintages, TabICL forecast (score points):")
print(fc.round(1).to_string(index=False))

# --- 2. Unscored regions (Okanagan and the other weather-only regions) -------
# Everything relative to each region's own normal, so patterns learned in the scored
# regions can be applied to a region with no scores at all.
# Every region is measured against the SAME 1991-2020 normal (regions added later only
# have weather from 1990, so a since-1951 baseline would make them look different).
z = feats.copy()
norm = z[z.vintage.between(1991, 2020)].groupby("region")[wm.FEATURES]
mu, sd = z.region.map(norm.mean().to_dict("index")), z.region.map(norm.std().to_dict("index"))
mu, sd = pd.DataFrame(list(mu), index=z.index), pd.DataFrame(list(sd), index=z.index)
z[wm.FEATURES] = ((z[wm.FEATURES] - mu[wm.FEATURES]) / sd[wm.FEATURES].replace(0, np.nan)).fillna(0)
z = z.merge(rated[["region", "vintage", "score"]], on=["region", "vintage"], how="left")
tr = z[z.score.notna()].copy()
tr["score_z"] = tr.groupby("region")["score"].transform(lambda s: (s - s.mean()) / s.std())
un = z[z.in_main_chart == 0].copy()

model = TabICLRegressor(random_state=wm.SEED).fit(tr[wm.FEATURES], tr["score_z"])
q = model.predict(un[wm.FEATURES], output_type="quantiles", alphas=[0.1, 0.5, 0.9])
# Report the RAW weather (°C, mm) next to the prediction, not the z-scores the model used.
raw = feats.set_index(["region", "vintage"])
un_fc = un[["region", "vintage"]].copy()
for c in ["winter_min_tmin", "harvest_rain", "gdd"]:
    un_fc[c] = [raw.at[(r, v), c] for r, v in zip(un_fc.region, un_fc.vintage)]
un_fc["z_q10"], un_fc["z_q50"], un_fc["z_q90"] = q[:, 0], q[:, 1], q[:, 2]
un_fc.round(2).to_csv(OUT / "forecast_unrated.csv", index=False)
un_fc[un_fc.region == "okanagan"].drop(columns="region").round(2).to_csv(OUT / "forecast_okanagan.csv", index=False)
latest = un_fc.loc[un_fc.groupby("region").vintage.idxmax()]
print(f"\nUnscored regions, latest vintage vs. their own normal (std devs), trained on {len(tr)} rated vintages:")
print(latest.round(2).to_string(index=False))

# --- 3. Weather-only SCORES for regions with no critic chart ----------------------
# The outlook above is in "typical swings" from the region's own average:
#   outlook = (score - region's average) / region's spread
# so to turn it into points we undo that, borrowing the two numbers from the scored charts:
#   level    a typical chart's average score (median across charts of each chart's mean)
#   swing    a typical chart's spread (median across charts of each chart's std dev)
# Estimated score = level + outlook * swing.
# No separate "critics score higher every year" trend is added: the outlook already carries
# it, because the model learned from scored charts that warmer recent seasons scored higher.
# (A first version added a trend line too and double-counted it: 2025 estimates came out
# ~4 points too high on hidden charts.)
# It assumes the region sits at a typical chart's level, which nobody has checked: it's a
# weather-based estimate, not a critics' score. 04f_weather_only_test.py measures how far off
# this recipe is on charts it never saw.
def score_scale(scored):
    """(level, swing) from a set of rated rows."""
    by = scored.groupby("region").score
    return float(by.mean().median()), float(by.std().median())


level, swing = score_scale(rated)
for q_ in ["10", "50", "90"]:
    un_fc[f"est_q{q_}"] = (level + un_fc[f"z_q{q_}"] * swing).round(1)
un_fc.round(2).to_csv(OUT / "forecast_unrated.csv", index=False)
un_fc[un_fc.region == "okanagan"].drop(columns="region").round(2).to_csv(OUT / "forecast_okanagan.csv", index=False)
print(f"\nWeather-only scores: typical chart averages {level:.1f}; one swing = {swing:.1f} points")
print(un_fc.loc[un_fc.groupby("region").vintage.idxmax(), ["region", "vintage", "est_q10", "est_q50", "est_q90"]].to_string(index=False))
