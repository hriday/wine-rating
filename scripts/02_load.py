"""
Phase 2b: load weather CSVs and ratings into ClickHouse.

Idempotent: DROPs and recreates the tables from sql/01_schema.sql, then reloads them,
so running it twice gives the same result (no duplicate rows), and schema edits apply.

Needs the ClickHouse server running (see README.md).
Run from the project root:   .venv/bin/python scripts/02_load.py
"""

from pathlib import Path

import clickhouse_connect
import pandas as pd

client = clickhouse_connect.get_client(host="localhost", port=8123)

# --- 1. Drop and recreate tables ---------------------------------------------
for t in ("weather_daily", "vintage_ratings", "regions", "fire_detections", "fire_seasons"):
    client.command(f"DROP TABLE IF EXISTS {t}")
# clickhouse-connect runs one statement per call, so split the file on ';'.
# Strip "-- comments" FIRST: a comment may itself contain a ';'.
schema = Path("sql/01_schema.sql").read_text()
schema = "\n".join(line.split("--")[0] for line in schema.splitlines())
for stmt in schema.split(";"):
    if stmt.strip():
        client.command(stmt)

# --- 2. Regions (lookup table: hemisphere, main-chart flag) -----------------
REGION_COLS = ["region", "lat", "lon", "hemisphere", "in_main_chart"]  # labels etc. stay in the CSV
client.insert_df("regions", pd.read_csv("config/regions.csv")[REGION_COLS].astype({"in_main_chart": "uint8"}))

# --- 3. Weather --------------------------------------------------------------
files = sorted(Path("data/raw").glob("weather_*.csv"))
for f in files:
    df = pd.read_csv(f, parse_dates=["date"])
    df["date"] = df["date"].dt.date
    client.insert_df("weather_daily", df)  # bulk insert a pandas DataFrame
    print(f"loaded {len(df):>6,} rows from {f}")

# --- 4. Ratings (skip EXAMPLE placeholder rows) ------------------------------
r = pd.read_csv("data/ratings.csv")
r = r[~r["source"].astype(str).str.upper().str.startswith("EXAMPLE")]
if len(r):
    r = r.astype({"vintage": "uint16", "score": "float32"})
    client.insert_df("vintage_ratings", r[["region", "vintage", "score", "source"]])
print(f"loaded {len(r)} rating rows (run scripts/validate_ratings.py first)")

# --- 4b. Fire detections (optional; from scripts/01b_fetch_fires.py) ---------
# Every finished season file counts as "checked", even if it has no rows (no fires).
# Seasons still under way (*_partial.csv) are skipped.
seasons, n_fire = [], 0
for f in sorted(Path("data/raw/fires").glob("fires_*.csv")):
    if f.stem.endswith("_partial"):
        continue
    region, vintage = f.stem[len("fires_"):].rsplit("_", 1)
    seasons.append((region, int(vintage)))
    df = pd.read_csv(f)
    if len(df):
        df["date"] = pd.to_datetime(df["date"]).dt.date
        client.insert_df("fire_detections", df[["region", "date", "dist_km", "frp"]].astype({"dist_km": "float32", "frp": "float32"}))
        n_fire += len(df)
if seasons:
    client.insert_df("fire_seasons", pd.DataFrame(seasons, columns=["region", "vintage"]).astype({"vintage": "uint16"}))
print(f"loaded {n_fire:,} fire detections over {len(seasons)} region-seasons"
      + ("" if seasons else " (none yet: run scripts/01b_fetch_fires.py)"))

# --- 5. Sanity check, computed by ClickHouse ---------------------------------
# GROUP BY region collapses ~27k rows per region into one summary row.
print("\nSanity check (from ClickHouse):")
res = client.query_df("""
    SELECT region,
           min(date)                AS first_day,
           max(date)                AS last_day,
           count()                  AS days,
           round(avg((tmax + tmin) / 2), 1) AS mean_tavg_c,
           round(sum(rain) / (count() / 365.25)) AS rain_mm_per_year
    FROM weather_daily
    GROUP BY region
    ORDER BY region
""")
print(res.to_string(index=False))
print("\nratings per region:")
counts = client.query_df(
    "SELECT region, count() AS n, min(vintage) AS first, max(vintage) AS last "
    "FROM vintage_ratings GROUP BY region ORDER BY region")
print(counts.to_string(index=False) if len(counts) else "  (none yet - fill in data/ratings.csv)")
