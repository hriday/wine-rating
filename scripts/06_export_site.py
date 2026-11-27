"""
Phase 6 (website): export everything the site needs into ONE small file, site/data.json.

The site is static (site/index.html + site/data.json): no database or server needed to
host it. ClickHouse stays the analysis engine on this machine; re-run the pipeline, then
this script, and upload the two files.

Contents of data.json:
  regions      name, colour, location, how many rated vintages, and how well weather has
               predicted scores there in the backtest (R² per region, leave-one-vintage-out)
  history      per region & vintage: actual score + the backtest prediction (10/50/90%)
  forecasts    unscored vintages (TabICL + year trend), with critics' early ranges if any
  unrated      weather-only outlook for regions without a chart (std devs vs own normal) + coldest night
  weather      per region & vintage: key features + the 1991-2020 normal range (10th-90th pct)

Run from the project root:   .venv/bin/python scripts/06_export_site.py
Preview locally:             cd site && python3 -m http.server 8000   (then open localhost:8000)
"""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("outputs/results")
SITE = Path("site")
SITE.mkdir(exist_ok=True)

HARVEST = {"N": "September–October", "S": "February–April"}
KEY_FEATURES = ["harvest_rain", "gdd", "season_tavg", "winter_min_tmin", "heat_days"]


def clean(x):
    """JSON-safe: NaN -> None, numpy numbers -> Python numbers, rounded."""
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else round(float(x), 2)
    if isinstance(x, np.integer):
        return int(x)
    return x


def records(df):
    return [{k: clean(v) for k, v in row.items()} for row in df.to_dict("records")]


regions_cfg = pd.read_csv("config/regions.csv")
feats = pd.read_csv(R / "features_all.csv")
rated = pd.read_csv(R / "modelling_table.csv")
by_region = pd.read_csv(R / "metrics_by_region.csv")

# Backtest skill per region for the model the site uses (TabICL, weather + region + year).
skill = by_region[(by_region.experiment == "reg_pooled_year") & (by_region["eval"] == "lovo")
                  & (by_region.model == "TabICL")].set_index("region")

hist = pd.read_csv(R / "predictions_reg_pooled_year.csv")
hist = hist[(hist.model == "TabICL") & hist.split.str.startswith("lovo")]
hist = hist[["region", "vintage", "y", "q10", "q50", "q90"]].rename(columns={"y": "score"})

# Only publish regions the pipeline has finished: weather downloaded and, for charted
# regions, backtested. Keeps the site consistent while new regions are still being added.
regions, skipped = [], []
for r in regions_cfg.itertuples():
    if r.region not in set(feats.region) or (r.in_main_chart and r.region not in set(hist.region)):
        skipped.append(r.region)
        continue
    d = rated[rated.region == r.region]
    regions.append({
        "id": r.region, "label": r.label, "country": r.country, "style": r.style,
        "lat": r.lat, "lon": r.lon, "hemisphere": r.hemisphere,
        "rated": bool(r.in_main_chart), "n_rated": len(d),
        "first_rated": clean(d.vintage.min()) if len(d) else None,
        "last_rated": clean(d.vintage.max()) if len(d) else None,
        "harvest": HARVEST[r.hemisphere],
        "skill_r2": clean(skill.R2.get(r.region, np.nan)),
        "skill_mae": clean(skill.MAE.get(r.region, np.nan)),
        "coverage": clean(skill.coverage_10_90.get(r.region, np.nan)),
    })

fc = pd.read_csv(R / "forecast_recent.csv")
# Weather-only outlook for unscored regions (Okanagan and the others), from 04c.
un = pd.read_csv(R / "forecast_unrated.csv")[["region", "vintage", "z_q10", "z_q50", "z_q90", "est_q10", "est_q50", "est_q90", "winter_min_tmin"]]

# Weather per vintage + the "normal" range (1991-2020, 10th-90th percentile) per region.
normal = feats[feats.vintage.between(1991, 2020)].groupby("region")[KEY_FEATURES]
norms = {}
for region, g in normal:
    norms[region] = {f: {"p10": clean(g[f].quantile(0.1)), "median": clean(g[f].median()),
                         "p90": clean(g[f].quantile(0.9))} for f in KEY_FEATURES}
weather = feats[feats.vintage >= 1980][["region", "vintage"] + KEY_FEATURES]

# Smoke warning: seasons with heavy wildfire activity within 100 km during ripening and
# harvest (fire_frp_100km >= 5.3, i.e. at least ~200,000 MW of summed fire intensity: roughly
# 20x a quiet season, the top ~4% of region-seasons since 2001). Set from fire records alone.
# The fire A/B test (04e) found fire data doesn't improve the predictions, so this is shown
# as a caution label, never fed into a forecast.
SMOKE_FRP = 5.3
smoke = feats[feats.fire_frp_100km >= SMOKE_FRP].groupby("region").vintage.apply(lambda v: sorted(int(x) for x in v))

data = {
    "generated": str(date.today()),
    "model": "TabICL foundation model, trained on weather + region + year trend",
    "sources": {"weather": "Open-Meteo historical weather (reanalysis, ~10-25 km grid)",
                "scores": "Wine Spectator vintage charts (100-point scale)"},
    "regions": regions,
    "history": {r: records(g.drop(columns="region").sort_values("vintage")) for r, g in hist.groupby("region")},
    "forecasts": {r: records(g.drop(columns="region").sort_values("vintage")) for r, g in fc.groupby("region")},
    "unrated": {r: records(g[g.vintage >= 1980].drop(columns="region").sort_values("vintage")) for r, g in un.groupby("region")},
    "weather": {r: records(g.drop(columns="region")) for r, g in weather.groupby("region")},
    "normals": norms,
    # For the label scanner: every region it can recognise, and every critics' score, even for
    # regions whose weather/backtest isn't finished (those get scores only, no forecast).
    "catalog": [{"id": r.region, "label": r.label, "country": r.country, "style": r.style,
                 "rated": bool(r.in_main_chart)} for r in regions_cfg.itertuples()],
    "scores": {r: g.sort_values("vintage")[["vintage", "score"]].astype(int).values.tolist()
               for r, g in pd.read_csv("data/ratings.csv").groupby("region")},
    # Dress rehearsal: trained on vintages up to 2014, predicting 2015-2024 (04d_backtest_scorecard.py).
    "rehearsal": records(pd.read_csv(R / "backtest_vintages.csv").query("test == '2015-2024'")
                         [["region", "vintage", "critics", "predicted", "q10", "q90"]]),
    # How weather-only score estimates did on scored charts they never saw (04f).
    "weather_only_test": json.loads((R / "weather_only_summary.json").read_text()) if (R / "weather_only_summary.json").exists() else None,
    "smoke": smoke.to_dict(),
    # Vintage envelope (05b_envelope.py): where years tend to go wrong, plus grape ripening bands.
    "envelope": json.loads((R / "envelope_site.json").read_text()) if (R / "envelope_site.json").exists() else None,
    "fire_from": 2001,
    # How fresh the weather is (last day downloaded), shown on the site.
    "weather_through": pd.read_csv("data/raw/weather_bordeaux.csv").date.max(),
}
out = SITE / "data.json"
out.write_text(json.dumps(data, separators=(",", ":")))
print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB), {len(regions)} regions")
if skipped:
    print(f"not published yet (no weather or no backtest): {', '.join(skipped)}")

# --- Owner-only: the training table (weather features + critics' scores per region-vintage) ---
# Written to private/ (gitignored) and uploaded by deploy_site.sh to the server OUTSIDE the public
# web folder; the backend serves it only to the signed-in owner (/api/training).
PRIVATE = Path("private")
PRIVATE.mkdir(exist_ok=True)
mt = pd.read_csv(R / "modelling_table.csv")
(PRIVATE / "training.json").write_text(json.dumps({
    "generated": str(date.today()),
    "about": "One row per region and vintage: the growing-season weather features the models learn from, and the critics' score they learn to predict.",
    "columns": list(mt.columns),
    "rows": [[clean(v) for v in row] for row in mt.itertuples(index=False)],
}, separators=(",", ":")))
print(f"wrote private/training.json ({len(mt)} rows, owner only)")
