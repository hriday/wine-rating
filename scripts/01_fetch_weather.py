"""
Phase 2a: download daily historical weather for each wine region.

Source: Open-Meteo Historical Weather API (free, no key, non-commercial use).
This is reanalysis data (a weather model fitted to past observations) on a
~10-25 km grid - good for regional seasons, not vineyard microclimates.

For each region in config/regions.csv we make ONE request covering
1950-01-01 to about a week ago (so the latest finished season is included),
and save data/raw/weather_<region>.csv with columns: region,date,tmax,tmin,rain

Re-runnable and resumable: existing files are skipped unless you pass --force.
--update (used by the weekly refresh, scripts/refresh.sh): for regions that already have a
file, fetch only the last ~5 weeks up to about a week ago and merge them in, replacing the
overlap (the reanalysis revises its most recent days). That's ~1 API call per region.
Respects Open-Meteo's free-tier limits (waits when one is hit), so a big batch
of new regions can take a day or two to finish unattended.

Run from the project root:   .venv/bin/python scripts/01_fetch_weather.py [--force | --update]
"""

import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

API = "https://archive-api.open-meteo.com/v1/archive"
START = "1950-01-01"
# Up to about a week ago (the archive lags real time by a few days). Seasons that aren't
# finished yet are dropped later by the feature SQL, so partial data here is safe.
END = str(date.today() - timedelta(days=7))
RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)
FORCE = "--force" in sys.argv
UPDATE = "--update" in sys.argv
OVERLAP_DAYS = 35


def fetch(lat, lon, start, retries=8):
    """GET with backoff. Open-Meteo's free tier has per-minute, hourly and daily limits;
    a long request counts as many "calls". On a limit we wait it out instead of failing."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": END,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "timezone": "auto",  # days are local-time days for that region
    }
    for attempt in range(retries):
        try:
            r = requests.get(API, params=params, timeout=180)
            if r.status_code == 200:
                return r.json()
            msg = r.text[:200]
            print(f"    HTTP {r.status_code}: {msg}")
            if "Daily" in msg:
                wait = 3600       # daily allowance used up: check again every hour
            elif "Hourly" in msg:
                wait = 600
            else:
                wait = 60 * (attempt + 1)
        except requests.RequestException as e:
            print(f"    request failed: {e}")
            wait = 30 * (attempt + 1)
        print(f"    waiting {wait}s...", flush=True)
        time.sleep(wait)
    raise RuntimeError("giving up after repeated failures - just re-run later, it resumes")


def to_frame(region, js):
    d = js["daily"]
    return pd.DataFrame({"region": region, "date": d["time"], "tmax": d["temperature_2m_max"],
                         "tmin": d["temperature_2m_min"], "rain": d["precipitation_sum"]})


regions = pd.read_csv("config/regions.csv")
if UPDATE:
    have = [r for r in regions.itertuples() if (RAW / f"weather_{r.region}.csv").exists()]
    print(f"updating {len(have)} regions up to {END}", flush=True)
    for row in have:
        out = RAW / f"weather_{row.region}.csv"
        old = pd.read_csv(out)
        start = str(pd.to_datetime(old.date.max()).date() - timedelta(days=OVERLAP_DAYS))
        new = to_frame(row.region, fetch(row.lat, row.lon, start))
        new = new.dropna(subset=["tmax", "tmin", "rain"])  # days not in the archive yet
        merged = pd.concat([old[old.date < start], new]).drop_duplicates("date", keep="last")
        merged.sort_values("date").to_csv(out, index=False)
        print(f"  {row.region}: {old.date.max()} -> {merged.date.max()}", flush=True)
        time.sleep(2)  # polite spacing; each of these requests is ~1 "call"
    print("update done")
    sys.exit(0)
todo = [r for r in regions.itertuples() if FORCE or not (RAW / f"weather_{r.region}.csv").exists()]
# Optional:  --first marlborough,okanagan   fetch these regions before the rest (e.g. one a
# user is waiting on), useful when the daily API limit means only a few get through per day.
first = next((a.split("=", 1)[1] if "=" in a else sys.argv[sys.argv.index(a) + 1]
              for a in sys.argv if a.startswith("--first")), "").split(",")
todo.sort(key=lambda r: r.region not in first)  # stable sort: named regions move to the front
print(f"{len(regions)} regions, {len(todo)} to fetch", flush=True)
for i, row in enumerate(todo):
    out = RAW / f"weather_{row.region}.csv"
    # Original study regions go back to 1950; regions added later start in late 1989,
    # enough for every rated vintage and the 1991-2020 "normal" (and half the API cost).
    start = getattr(row, "weather_start", START) or START
    print(f"[{i + 1}/{len(todo)}] {row.region}: fetching {start} .. {END} at ({row.lat}, {row.lon})", flush=True)
    js = fetch(row.lat, row.lon, start)
    df = to_frame(row.region, js)
    n_missing = int(df[["tmax", "tmin", "rain"]].isna().any(axis=1).sum())
    df.to_csv(out, index=False)
    print(f"    saved {len(df):,} days -> {out}  (grid cell elev {js.get('elevation')} m, "
          f"{n_missing} days with missing values)", flush=True)
    # A ~37-year request costs roughly 300 "calls"; the hourly allowance is ~5,000,
    # so space requests ~4 minutes apart to stay under it.
    if i < len(todo) - 1:
        time.sleep(220)
print("all regions fetched")
