"""
Phase 4f: how good are weather-only SCORES for regions with no critic chart?

Regions like Marlborough or the Okanagan have no critics' scores, so the site estimates one
from the weather (04c, part 3):  score = typical average + outlook * swing.
We can't check that on those regions, but we can on the 37 scored charts: 04_models.py's
"transfer" experiment already hides one chart at a time and predicts its outlook from
weather alone. Here we turn those hidden-chart outlooks into scores with the SAME recipe,
fitted without the hidden chart, and compare with what the critics actually gave.

Guesses, all made without ever seeing the hidden chart's scores:
  no weather        a typical chart's average score
  no weather, trend the same plus the drift in critics' scores over the years
  weather           typical average + outlook * typical swing   (what the site shows)
Weather has to beat "no weather" to be worth showing.

Run from the project root (after 04_models.py):  .venv/bin/python scripts/04f_weather_only_test.py
Outputs: outputs/results/weather_only_test.csv (per chart), weather_only_summary.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/results")


def score_scale(scored):
    """Same as 04c: (typical chart average, typical chart spread)."""
    by = scored.groupby("region").score
    return float(by.mean().median()), float(by.std().median())


def drift_line(scored):
    """A tougher no-weather guess: a typical chart's level PLUS the drift in critics' scores
    over time (one line fitted across charts, each chart keeping its own level)."""
    regs = sorted(scored.region.unique())
    X = np.column_stack([(scored.region == r).astype(float) for r in regs] + [scored.vintage - 2000])
    coef = np.linalg.lstsq(X, scored.score.to_numpy(float), rcond=None)[0]
    return float(np.median(coef[:-1])), float(coef[-1])


rated = pd.read_csv(OUT / "modelling_table.csv")
rated = rated[(rated.in_main_chart == 1) & rated.score.notna()][["region", "vintage", "score"]]
tr = pd.read_csv(OUT / "predictions_transfer.csv")
tr = tr[tr.model == "TabICL"][["region", "vintage", "pred"]]
if tr.empty:
    sys.exit("No TabICL transfer predictions yet: run 04_models.py first.")
df = tr.merge(rated, on=["region", "vintage"])

rows = []
for r, g in df.groupby("region"):
    others = rated[rated.region != r]                 # never sees chart r
    level, swing = score_scale(others)
    lvl0, slope = drift_line(others)
    rows.append(pd.DataFrame({"region": r, "vintage": g.vintage, "score": g.score,
                              "no_weather": round(level, 1),
                              "no_weather_trend": (lvl0 + slope * (g.vintage - 2000)).round(1),
                              "weather": (level + g.pred * swing).round(1)}))
p = pd.concat(rows, ignore_index=True)
p.to_csv(OUT / "weather_only_predictions.csv", index=False)

mae = lambda a, b: float(np.mean(np.abs(a - b)))
per = (p.groupby("region")
       .apply(lambda g: pd.Series({"n": len(g), "critics_avg": g.score.mean(),
                                   "MAE_no_weather": mae(g.score, g.no_weather),
                                   "MAE_weather": mae(g.score, g.weather),
                                   # does it rank this chart's years in the right order?
                                   "corr_within_chart": g.score.corr(g.weather)}))
       .reset_index())
per.round(2).to_csv(OUT / "weather_only_test.csv", index=False)

summary = {"charts": int(per.shape[0]), "vintages": int(len(p)),
           "mae_weather": round(mae(p.score, p.weather), 2), "mae_no_weather": round(mae(p.score, p.no_weather), 2),
           "mae_no_weather_trend": round(mae(p.score, p.no_weather_trend), 2),
           "bias_since_2015": round(float((p.weather - p.score)[p.vintage >= 2015].mean()), 2),
           "median_corr_within_chart": round(float(per.corr_within_chart.median()), 2),
           "charts_where_weather_helps": int((per.MAE_weather < per.MAE_no_weather).sum())}
(OUT / "weather_only_summary.json").write_text(json.dumps(summary, indent=1))
print(per.round(2).sort_values("MAE_weather").to_string(index=False))
print(f"\nAll {summary['charts']} charts ({summary['vintages']} vintages), predicted without ever seeing that chart's scores:")
print(f"  typical miss, weather estimate: {summary['mae_weather']} points")
print(f"  typical miss, no-weather guess: {summary['mae_no_weather']} points "
      f"({summary['mae_no_weather_trend']} with a score-drift trend line)")
print(f"  average error since 2015: {summary['bias_since_2015']:+} points")
print(f"  weather helps on {summary['charts_where_weather_helps']} of {summary['charts']} charts; "
      f"median within-chart correlation {summary['median_corr_within_chart']}")
