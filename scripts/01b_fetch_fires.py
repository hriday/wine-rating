"""
Phase 2b: satellite fire detections near each wine region (for smoke).

Why: smoke from nearby wildfires can ruin a vintage even when the weather was ideal
(Napa 2020, Okanagan 2021 and 2023). Temperature and rain can't show that, so we add an
objective record of fires: NASA FIRMS active-fire detections from the MODIS satellites.

What it does
  - Groups nearby regions into a few boxes (each region's box reaches ~400 km out).
  - For every fire season since MODIS began (Nov 2000), asks FIRMS for detections in each
    box, 5 days per request (the API maximum):
        Northern Hemisphere vintage Y: 1 Jul - 31 Oct of Y   (ripening and harvest)
        Southern Hemisphere vintage Y: 1 Dec (Y-1) - 30 Apr Y
  - Keeps detections within 300 km of a region and saves one file per region and season,
    data/raw/fires/fires_<region>_<vintage>.csv with columns region,date,dist_km,frp,confidence
    (frp = fire radiative power in megawatts: how intense the fire was). A file with only
    a header means "checked, no fires"; a missing file means "not checked" (e.g. before 2001).
    Seasons still under way are saved as ..._partial.csv and replaced when complete.
  The feature SQL turns these into smoke features per region and vintage.

Uses MODIS "standard processing" (MODIS_SP, the checked archive) where it exists, and the
near-real-time feed (MODIS_NRT) for the most recent months.

Needs a free FIRMS MAP_KEY (https://firms.modaps.eosdis.nasa.gov/api/map_key/).
Put it in .env (gitignored) as:   FIRMS_MAP_KEY=your_key
Re-runnable and resumable: finished season files are skipped unless --force.
Limits: 5,000 requests per 10 minutes; the script slows down and waits if it gets close.

Run from the project root:   .venv/bin/python scripts/01b_fetch_fires.py [--force]
"""

import io
import math
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

API = "https://firms.modaps.eosdis.nasa.gov/api"
OUT = Path("data/raw/fires")
OUT.mkdir(parents=True, exist_ok=True)
FORCE = "--force" in sys.argv
KEEP_KM = 300          # keep detections within this distance of a region
BOX_DEG = 4.0          # half-size of each region's search box, in degrees latitude (~440 km)
FIRST_SEASON = 2001    # MODIS started Nov 2000, so 2001 is the first full season


def map_key():
    key = os.environ.get("FIRMS_MAP_KEY")
    env = Path(".env")
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith("FIRMS_MAP_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        sys.exit("No FIRMS_MAP_KEY. Get a free key at https://firms.modaps.eosdis.nasa.gov/api/map_key/ "
                 "and add a line FIRMS_MAP_KEY=... to .env in the project folder.")
    return key


def boxes(regions):
    """One box per region, then merge boxes that overlap, so neighbours (e.g. the six
    California charts) share requests. Returns [(name, [west,south,east,north], hemisphere, ids)]."""
    items = []
    for r in regions.itertuples():
        dlon = BOX_DEG / max(math.cos(math.radians(r.lat)), 0.2)
        items.append({"ids": [r.region], "hem": r.hemisphere,
                      "b": [r.lon - dlon, r.lat - BOX_DEG, r.lon + dlon, r.lat + BOX_DEG]})
    merged = True
    while merged:
        merged = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                if a["hem"] == b["hem"] and a["b"][0] <= b["b"][2] and b["b"][0] <= a["b"][2] \
                        and a["b"][1] <= b["b"][3] and b["b"][1] <= a["b"][3]:
                    a["b"] = [min(a["b"][0], b["b"][0]), min(a["b"][1], b["b"][1]),
                              max(a["b"][2], b["b"][2]), max(a["b"][3], b["b"][3])]
                    a["ids"] += b["ids"]
                    items.pop(j)
                    merged = True
                    break
            if merged:
                break
    out = []
    for it in items:
        w, s, e, n = it["b"]
        bb = [round(max(w, -180), 2), round(max(s, -90), 2), round(min(e, 180), 2), round(min(n, 90), 2)]
        out.append((f"{it['ids'][0]}+{len(it['ids']) - 1}", bb, it["hem"], it["ids"]))
    return out


def season_dates(hem, year):
    if hem == "N":
        return date(year, 7, 1), date(year, 10, 31)
    return date(year - 1, 12, 1), date(year, 4, 30)


class Limit(Exception):
    pass


def get(url, retries=6):
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=120)
            txt = r.text
            if r.status_code == 429 or "Exceeding allowed transaction limit" in txt:
                raise Limit()
            if r.status_code != 200 or txt.lstrip().startswith(("Invalid", "Error")):
                raise RuntimeError(f"HTTP {r.status_code}: {txt[:200]}")
            return txt
        except Limit:
            print("    transaction limit reached, waiting 10 minutes...", flush=True)
            time.sleep(600)
        except (requests.RequestException, RuntimeError) as e:
            wait = 15 * (attempt + 1)
            print(f"    {e}; retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise SystemExit(f"Giving up on {url.split('/api/')[1][:80]}")


def availability(key, source):
    """First and last date the FIRMS archive holds for a source."""
    df = pd.read_csv(io.StringIO(get(f"{API}/data_availability/csv/{key}/{source}")))
    row = df.iloc[0]
    return date.fromisoformat(str(row["min_date"])), date.fromisoformat(str(row["max_date"]))


def haversine_km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


def main():
    key = map_key()
    regions = pd.read_csv("config/regions.csv")
    sp_first, sp_last = availability(key, "MODIS_SP")
    nrt_first, nrt_last = availability(key, "MODIS_NRT")
    print(f"MODIS_SP {sp_first}..{sp_last}, MODIS_NRT {nrt_first}..{nrt_last}")
    last_day = max(sp_last, nrt_last)
    bx = boxes(regions)
    print(f"{len(regions)} regions grouped into {len(bx)} boxes")
    pos = regions.set_index("region")[["lat", "lon"]]
    calls, t0 = 0, time.time()
    for name, bb, hem, ids in bx:
        for year in range(FIRST_SEASON, last_day.year + 2):
            start, end = season_dates(hem, year)
            if start > last_day:
                continue
            complete = end <= last_day
            suffix = "" if complete else "_partial"
            paths = {rid: OUT / f"fires_{rid}_{year}{suffix}.csv" for rid in ids}
            if not FORCE and all(p.exists() for p in paths.values()):
                continue
            found = {rid: [] for rid in ids}
            d = start
            while d <= min(end, last_day):
                source = "MODIS_SP" if d <= sp_last else "MODIS_NRT"
                txt = get(f"{API}/area/csv/{key}/{source}/{','.join(map(str, bb))}/5/{d}")
                calls += 1
                if calls % 4000 == 0 and time.time() - t0 < 600:   # stay under 5,000 / 10 min
                    time.sleep(600 - (time.time() - t0))
                    calls, t0 = 0, time.time()
                df = pd.read_csv(io.StringIO(txt)) if txt.strip() else pd.DataFrame()
                if len(df):
                    day = pd.to_datetime(df.acq_date).dt.date
                    df = df[(day >= start) & (day <= end)]
                    for rid in ids:
                        dist = haversine_km(df.latitude.values, df.longitude.values, pos.at[rid, "lat"], pos.at[rid, "lon"])
                        keep = dist <= KEEP_KM
                        if keep.any():
                            near = df[keep]
                            found[rid].append(pd.DataFrame({"region": rid, "date": near.acq_date.values,
                                                            "dist_km": dist[keep].round(1), "frp": near.frp.values,
                                                            "confidence": near.confidence.astype(str).values}))
                d += timedelta(days=5)
            total = 0
            for rid, path in paths.items():
                out = pd.concat(found[rid]) if found[rid] else pd.DataFrame(columns=["region", "date", "dist_km", "frp", "confidence"])
                total += len(out)
                (OUT / f"fires_{rid}_{year}_partial.csv").unlink(missing_ok=True)  # a finished season replaces its partial file
                out.to_csv(path, index=False)
            print(f"  {name:22} {year}{suffix}: {total:7,} detections within {KEEP_KM} km of its {len(ids)} regions", flush=True)
    print("done")


if __name__ == "__main__":
    main()
