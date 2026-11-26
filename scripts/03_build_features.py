"""
Phase 3: build the vintage_features table in ClickHouse and export modelling data.

Steps:
  1. Run sql/02_features.sql -> table vintage_features (one row per region x vintage).
  2. Export ALL feature rows to outputs/results/features_all.csv
     (includes unrated vintages and Okanagan - needed later to predict new seasons).
  3. Join to vintage_ratings and export outputs/results/modelling_table.csv
     (only rows that have a score - what the models train/test on).
  4. corr(score, feature) per region, computed in ClickHouse -> feature_correlations.csv

Needs the ClickHouse server running and scripts/02_load.py already run.
Run from the project root:   .venv/bin/python scripts/03_build_features.py
"""

from pathlib import Path

import clickhouse_connect
import pandas as pd

OUT = Path("outputs/results")
OUT.mkdir(parents=True, exist_ok=True)
FEATURES = ["gdd", "season_tavg", "harvest_rain", "winter_rain", "flowering_rain",
            "heat_days", "frost_days", "diurnal_range", "winter_min_tmin"]

client = clickhouse_connect.get_client(host="localhost", port=8123)

# --- 1. Build the table -------------------------------------------------------
sql = Path("sql/02_features.sql").read_text()
sql = "\n".join(line.split("--")[0] for line in sql.splitlines())  # strip comments
for stmt in sql.split(";"):
    if stmt.strip():
        client.command(stmt)

# --- 2. All features ----------------------------------------------------------
feats = client.query_df("SELECT * FROM vintage_features ORDER BY region, vintage")
feats.to_csv(OUT / "features_all.csv", index=False)
print(f"vintage_features: {len(feats)} rows -> {OUT / 'features_all.csv'}")
summary = feats.groupby("region").agg(first=("vintage", "min"), last=("vintage", "max"),
                                      n=("vintage", "size"),
                                      gdd=("gdd", "mean"), harvest_rain=("harvest_rain", "mean"),
                                      heat_days=("heat_days", "mean"),
                                      winter_min_tmin=("winter_min_tmin", "mean"))
print(summary.round(1).to_string(), "\n")

# --- 3. Modelling table: features + score (INNER JOIN = only rated vintages) ---
model = client.query_df("""
    SELECT f.*, r.score, r.source
    FROM vintage_features AS f
    INNER JOIN vintage_ratings AS r ON f.region = r.region AND f.vintage = r.vintage
    ORDER BY region, vintage
""")
model.to_csv(OUT / "modelling_table.csv", index=False)
print(f"modelling_table: {len(model)} rated rows -> {OUT / 'modelling_table.csv'}")

# --- 4. Correlations per region, computed by ClickHouse -----------------------
# corr(x, y) = Pearson correlation, -1..+1. Positive = higher feature, higher score.
# With ~45 vintages, |r| below ~0.3 is easily noise.
if len(model):
    corr_cols = ",\n       ".join(f"round(corr(r.score, f.{c}), 2) AS {c}" for c in FEATURES)
    corr = client.query_df(f"""
        SELECT f.region AS region, count() AS n,
               {corr_cols}
        FROM vintage_features AS f
        INNER JOIN vintage_ratings AS r ON f.region = r.region AND f.vintage = r.vintage
        GROUP BY f.region
        ORDER BY f.region
    """)
    # Long format (region, feature, corr) is easier to chart later.
    corr_long = corr.melt(id_vars=["region", "n"], var_name="feature", value_name="corr")
    corr_long.to_csv(OUT / "feature_correlations.csv", index=False)
    print("\ncorr(score, feature) per region:")
    print(corr.to_string(index=False))
else:
    print("No ratings loaded yet - skipping correlations. Fill in data/ratings.csv, then run\n"
          "  scripts/validate_ratings.py, scripts/02_load.py, scripts/03_build_features.py")
