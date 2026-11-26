"""
Check data/ratings.csv (entered by hand) before loading it.

Checks:
  * required columns present, no blank cells
  * regions match config/regions.csv
  * vintage years are sensible integers
  * no duplicate (region, vintage) rows
  * scores within range (default 50-100; most charts use a 100-point scale)
  * missing years inside each region's range (gaps)
  * one source across the main-chart regions; other regions (Okanagan) one source each

Placeholder rows whose source starts with "EXAMPLE" are reported and ignored.
Exit code 0 = OK (warnings allowed), 1 = errors found.

Run:   .venv/bin/python scripts/validate_ratings.py
"""

import sys
from datetime import date

import pandas as pd

MIN_SCORE, MAX_SCORE = 50, 100
PATH = "data/ratings.csv"

errors, warnings = [], []
df = pd.read_csv(PATH, dtype=str).apply(lambda c: c.str.strip())

need = ["region", "vintage", "score", "source"]
missing_cols = [c for c in need if c not in df.columns]
if missing_cols:
    sys.exit(f"ERROR: missing columns {missing_cols}; expected {need}")

example = df["source"].fillna("").str.upper().str.startswith("EXAMPLE")
if example.any():
    warnings.append(f"{example.sum()} EXAMPLE placeholder row(s) ignored - delete when you add real data")
df = df[~example]

if df.empty:
    print("No real ratings yet - only the example row. Add rows like:")
    print("  bordeaux,2005,98,<chart name>")
    for w in warnings:
        print("WARN:", w)
    sys.exit(0)

blank = df[need].isna().any(axis=1)
for i in df.index[blank]:
    errors.append(f"line {i + 2}: blank cell(s)")
df = df[~blank]

known = set(pd.read_csv("config/regions.csv")["region"])
for i, r in df[~df["region"].isin(known)].iterrows():
    errors.append(f"line {i + 2}: unknown region '{r.region}' (known: {sorted(known)})")

vint = pd.to_numeric(df["vintage"], errors="coerce")
score = pd.to_numeric(df["score"], errors="coerce")
for i in df.index[vint.isna() | (vint % 1 != 0)]:
    errors.append(f"line {i + 2}: vintage '{df.at[i, 'vintage']}' is not a whole year")
for i in df.index[(vint < 1950) | (vint > date.today().year)]:
    errors.append(f"line {i + 2}: vintage {df.at[i, 'vintage']} outside 1950-{date.today().year}")
for i in df.index[score.isna()]:
    errors.append(f"line {i + 2}: score '{df.at[i, 'score']}' is not a number")
for i in df.index[(score < MIN_SCORE) | (score > MAX_SCORE)]:
    errors.append(f"line {i + 2}: score {df.at[i, 'score']} outside {MIN_SCORE}-{MAX_SCORE}")

df = df.assign(vintage=vint, score=score).dropna(subset=["vintage", "score"])
dups = df[df.duplicated(["region", "vintage"], keep=False)]
for (reg, v), _ in dups.groupby(["region", "vintage"]):
    errors.append(f"duplicate: {reg} {int(v)} appears more than once")

# Main-chart regions must share ONE source (comparable scale). Regions flagged
# in_main_chart=0 (Okanagan) may use their own source, but one per region.
main = set(pd.read_csv("config/regions.csv").query("in_main_chart == 1")["region"])
main_sources = df[df["region"].isin(main)]["source"].unique()
if len(main_sources) > 1:
    errors.append(f"main-chart regions use {len(main_sources)} sources {list(main_sources)} - must be one chart")
for reg, g in df[~df["region"].isin(main)].groupby("region"):
    if g["source"].nunique() > 1:
        errors.append(f"{reg}: mixes sources {list(g['source'].unique())} - use one")

print(f"{'region':10} {'n':>3}  {'years':11}  {'score min/mean/max':20}  gaps")
for reg, g in df.groupby("region"):
    years = set(g["vintage"].astype(int))
    gaps = sorted(set(range(min(years), max(years) + 1)) - years)
    print(f"{reg:10} {len(g):>3}  {min(years)}-{max(years)}  "
          f"{g.score.min():5.1f} / {g.score.mean():5.1f} / {g.score.max():5.1f}   "
          f"{gaps if gaps else '-'}")
    if gaps:
        warnings.append(f"{reg}: missing years {gaps}")
for reg in sorted(known - set(df["region"])):
    warnings.append(f"{reg}: no ratings yet")

print(f"\n{len(df)} rating rows checked.")
for w in warnings:
    print("WARN: ", w)
for e in errors:
    print("ERROR:", e)
sys.exit(1 if errors else 0)
