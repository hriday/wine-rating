"""
Phase 4d: "Would it have called the vintages that are already out?" - a plain-language scorecard.

Uses the predictions already saved by 04_models.py for the model the website uses
(TabICL, weather + region + year trend). Two tests:
  every-year   each scored vintage hidden in turn, predicted from all the others
  2015-2024    trained ONLY on vintages up to 2014, then asked to predict 2015-2024,
               as if it were 2015 - the strictest "wines already out" test

Buyer-friendly measures, per region:
  within 3 pts   share of vintages where the prediction landed within 3 points of the critics
  in range       share where the critics' score fell inside the predicted 80% range
  above/below    did it call whether the year beat the region's own average? (coin flip = 50%)

Run from the project root:   .venv/bin/python scripts/04d_backtest_scorecard.py
Output: outputs/results/backtest_scorecard.csv, backtest_vintages.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

R = Path("outputs/results")
p = pd.read_csv(R / "predictions_reg_pooled_year.csv")
p = p[p.model == "TabICL"].copy()
p["test"] = np.where(p.split.str.startswith("temporal"), "2015-2024", "every-year")

# "Above or below average" is judged against each region's average score over ALL its
# scored years. That average uses the answers, so it's only a yardstick for grading,
# never an input to the model.
region_avg = p[p.test == "every-year"].groupby("region").y.mean()
p["avg"] = p.region.map(region_avg)
p["miss"] = p.pred - p.y
p["within3"] = p.miss.abs() <= 3
p["in_range"] = (p.y >= p.q10) & (p.y <= p.q90)
p["side_ok"] = (p.y >= p.avg) == (p.pred >= p.avg)
p[["test", "region", "vintage", "y", "pred", "q10", "q90", "miss", "in_range", "side_ok"]].round(1) \
    .rename(columns={"y": "critics", "pred": "predicted"}).to_csv(R / "backtest_vintages.csv", index=False)


def summary(g):
    return pd.Series({"vintages": len(g), "typical_miss": g.miss.abs().mean(),
                      "within_3_pts": g.within3.mean(), "in_80pct_range": g.in_range.mean(),
                      "called_above_below_avg": g.side_ok.mean(), "bias": g.miss.mean()})


rows = []
for test, g in p.groupby("test"):
    rows.append(summary(g).rename(("ALL", test)))
    for region, gr in g.groupby("region"):
        rows.append(summary(gr).rename((region, test)))
card = pd.DataFrame(rows)
card.index = pd.MultiIndex.from_tuples(card.index, names=["region", "test"])
card.round(2).to_csv(R / "backtest_scorecard.csv")

pd.set_option("display.width", 160)
print("Scorecard (TabICL, weather + region + year trend). bias > 0 = predicted too high.\n")
print(card.round(2).to_string())

# Famous and infamous vintages: the ones a wine buyer would actually remember.
print("\nThe biggest years, best and worst per region (every-year test):")
ev = p[p.test == "every-year"]
picks = pd.concat([ev.loc[ev.groupby("region").y.idxmax()], ev.loc[ev.groupby("region").y.idxmin()]])
print(picks.sort_values(["region", "y"])[["region", "vintage", "y", "pred", "q10", "q90", "side_ok"]]
      .rename(columns={"y": "critics", "pred": "predicted", "side_ok": "right_side"}).round(1).to_string(index=False))

print("\n2015-2024, trained only on vintages up to 2014:")
tt = p[p.test == "2015-2024"].sort_values(["region", "vintage"])
for region, g in tt.groupby("region"):
    line = "  ".join(f"{v % 100:02d}:{a:.0f}/{b:.0f}" for v, a, b in zip(g.vintage, g.y, g.pred))
    print(f"  {region:9} (critics/predicted)  {line}")
