"""
Phase 4g: check the Okanagan weather-only estimates against the few published scores we have.

The Okanagan has no Wine Spectator chart, so the site estimates its scores from weather (04c,
part 3). data/ratings_okanagan.csv holds the scores found so far, kept SEPARATE from
data/ratings.csv so they never enter model training: this is a test, not training data.
  scale 100   Wine-Searcher's averaged critic scores (Okanagan Valley row)
  scale 7     IWFS vintage card, all of British Columbia (coarse: every year is 6 or 7)

Questions:
  level    are the estimates about the right height? (bias, share inside the 80% range)
  ranking  do better-scored years get higher estimates? (correlation; 7/7 vs 6/7 years)
With 7-8 vintages per source, treat this as a sanity check, not a verdict.

Run from the project root (after 04c):  .venv/bin/python scripts/04g_okanagan_check.py
Output: outputs/results/okanagan_check.csv
"""

from pathlib import Path

import pandas as pd

OUT = Path("outputs/results")
est = pd.read_csv(OUT / "forecast_okanagan.csv")[["vintage", "est_q10", "est_q50", "est_q90"]]
pub = pd.read_csv("data/ratings_okanagan.csv")
d = pub.merge(est, on="vintage", how="left")
d.to_csv(OUT / "okanagan_check.csv", index=False)

pts = d[d.scale == 100].copy()
pts["miss"] = pts.est_q50 - pts.score
inside = ((pts.score >= pts.est_q10) & (pts.score <= pts.est_q90)).sum()
flat = pts.est_q50.mean()  # same number every year: what you'd get with no year-to-year signal
print(pts[["vintage", "score", "est_q10", "est_q50", "est_q90"]].to_string(index=False))
print(f"\n100-point scores ({len(pts)} vintages, {pts.source.iloc[0].split(' (')[0]}):")
print(f"  typical miss {pts.miss.abs().mean():.1f} points, average {pts.miss.mean():+.1f} "
      f"(+ = estimate too high); {inside} of {len(pts)} inside the 80% range")
print(f"  same-number-every-year guess ({flat:.1f}) misses by {(flat - pts.score).abs().mean():.1f}")
print(f"  correlation between estimate and score: {pts.score.corr(pts.est_q50):+.2f} "
      "(0 = no ranking skill)")

card = d[d.scale == 7]
print(f"\nIWFS card ({len(card)} vintages): average estimate in its 7/7 years "
      f"{card[card.score == 7].est_q50.mean():.1f}, in its 6/7 years {card[card.score == 6].est_q50.mean():.1f}")
