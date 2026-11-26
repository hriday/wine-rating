# Wine Vintage Prediction — Project Brief

Can weather predict a great wine vintage? This project loads historical daily weather for
major wine regions into ClickHouse, turns it into viticulture features per region per year,
and compares a classic linear model (Ashenfelter-style) against tuned gradient boosting and
tabular foundation models (TabICL, TabPFN) at predicting published vintage scores.

The results will feed a presentation deck, alongside Twinmotion renders made separately.

This is a **learning project**: the owner is new to ClickHouse, SQL and ML. Explain what
you're doing as you go, keep code readable, and prefer simple, well-commented scripts over
clever abstractions.

---

## Environment

- **Machine:** MacBook, Apple M1, 32 GB RAM (an M4 Mac is also available, mainly for Twinmotion).
- **Disk:** limited. Keep the project footprint around 5 GB; check free space (`df -h ~`)
  before large installs and say if it's tight.
- **ClickHouse:** single binary, run locally from the project folder (no Homebrew/Docker needed).
- **Python:** 3.10+ is required (TabPFN needs it). The macOS system Python may be older.
  Use `uv` (preferred) or Homebrew Python to create a `.venv` in the project folder.
- **No GPU/CUDA.** Everything runs on CPU or Apple MPS. The datasets are small (a few hundred
  rows for modelling), which is well within CPU limits for TabICL/TabPFN.

### Python packages
`clickhouse-connect pandas numpy scikit-learn catboost tabicl tabpfn ucimlrepo matplotlib requests`

---

## Project layout

```
wine-vintage/
├── CLAUDE.md               # this file
├── bin/clickhouse          # ClickHouse binary (gitignored)
├── db/                     # ClickHouse server working dir + data (gitignored)
├── config/regions.csv      # region name, lat, lon, hemisphere
├── data/
│   ├── raw/                # downloaded weather CSVs, one per region (gitignored)
│   └── ratings.csv         # vintage scores, entered by hand
├── sql/
│   ├── 01_schema.sql
│   └── 02_features.sql
├── scripts/
│   ├── 00_warmup_uci.py
│   ├── 01_fetch_weather.py
│   ├── 02_load.py
│   ├── 03_build_features.py
│   ├── 04_models.py
│   └── 05_charts.py
└── outputs/
    ├── results/            # metrics tables, predictions (CSV)
    ├── charts/             # deck-ready PNGs
    └── findings.md         # plain-language summary of results
```

Set up `git` with a `.gitignore` covering `bin/`, `db/`, `data/raw/`, `.venv/`.

---

## Phase 0 — Setup

1. Create the folder structure, `.gitignore`, and `git init`.
2. Download ClickHouse into `bin/`: `cd bin && curl https://clickhouse.com/ | sh`.
3. Start the server from `db/` (`cd db && ../bin/clickhouse server`) in a separate terminal;
   connect with `bin/clickhouse client`. Write a tiny `README` note on how to start/stop it.
4. Create the Python venv and install the packages above.

**Done when:** `SELECT version()` works from both the ClickHouse client and Python
(`clickhouse-connect`).

## Phase 1 — Warm-up: replicate the book's wine example

Reference: *Tabular Foundation Models* by Christoph Molnar, https://tabularfoundationmodels.com
— Chapter 7 (Regression) and Chapter 8 (Quantile regression).

`scripts/00_warmup_uci.py`:
- Load the UCI Wine Quality dataset (`ucimlrepo`, id 186): 11 lab-chemistry features → `quality`.
- 75/25 train/test split, `random_state=1`.
- Fit `TabICLRegressor` and a CatBoost regressor tuned with `RandomizedSearchCV`
  (~40 iterations; learning_rate, depth, l2_leaf_reg, bagging_temperature).
- Report MAE, RMSE, R² for both. The book reported roughly R² 0.55 (TabICL) vs 0.51 (CatBoost).
- Bonus: TabICL quantile predictions (`output_type="quantiles"`, alphas 0.1/0.5/0.9) and
  10–90% interval coverage (target ≈ 80%).
- Try `n_estimators=1` vs the default to see the speed/accuracy trade-off.

**Purpose:** learn the TabICL/scikit-learn workflow on known data before using our own.
Note: this dataset predicts quality of individual bottles from chemistry — a different
problem from ours, but the same modelling recipe.

## Phase 2 — Data

### Regions (`config/regions.csv`)

**Expanded 2026-11-25 to 56 rows** (owner's request): 37 Wine Spectator chart categories
(one row per chart, e.g. Loire Cabernet Franc / Chenin / Sauvignon are separate rows) plus
19 notable regions with no critic chart (weather-only outlook, untested). The full list with
coordinates, labels, styles and weather start dates is `config/regions.csv`. The original
study regions (Bordeaux, Burgundy, Mosel, Napa, Barossa, Douro, Okanagan) keep weather from
1950; regions added later start in late 1989 to stay within Open-Meteo's free-tier limits.

`in_main_chart`: 1 = scored by a Wine Spectator chart and used in model validation; 0 = no
chart (weather-only outlook via the cross-region model). Okanagan (0) is the region the owner
ultimately cares about; it may later get scores from a separate source.

### Weather (`scripts/01_fetch_weather.py`)
- Source: **Open-Meteo Historical Weather API**, `https://archive-api.open-meteo.com/v1/archive`
  — free, no key, non-commercial use.
- Daily variables: `temperature_2m_max`, `temperature_2m_min`, `precipitation_sum`;
  `timezone=auto`; 1950-01-01 to the end of the last complete year.
- One request per region; save to `data/raw/weather_<region>.csv` with columns
  `region,date,tmax,tmin,rain`. Be polite: sequential requests, retry with backoff.
- Note: this is reanalysis/model data on a ~10–25 km grid, not vineyard weather stations.
  Fine for regional seasons; won't capture vineyard microclimates.

### Vintage ratings (`data/ratings.csv`)
- Columns: `region,vintage,score,source`.
- Main-chart regions: **Wine Spectator's free online vintage charts**, transcribed by
  Claude Code at the owner's request (2026-11-25) by reading the chart pages (no bulk
  scraping scripts), and spot-checked independently. Categories, URLs, exclusions and caveats
  are in `data/ratings_sources.md`. Okanagan: separate source, not yet entered (see there).
  `scripts/validate_ratings.py` checks for missing years, duplicates and out-of-range scores.
- Result: 1,004 rows across 37 charts (first 207 rows = the original six regions).
  Preliminary barrel-sample ranges are kept separately in `data/ratings_prelim.csv`.

### ClickHouse schema (`sql/01_schema.sql`)

```sql
CREATE TABLE weather_daily (
    region LowCardinality(String),
    date   Date32,   -- Date32, not Date: Date can't store pre-1970 days
    tmax   Float32,
    tmin   Float32,
    rain   Float32
) ENGINE = MergeTree ORDER BY (region, date);

CREATE TABLE vintage_ratings (
    region  LowCardinality(String),
    vintage UInt16,
    score   Float32,
    source  String
) ENGINE = MergeTree ORDER BY (region, vintage);
```

`scripts/02_load.py` loads the CSVs (idempotent: truncate and reload) and prints a sanity
check: date range and row count per region (~27,000 days each).

## Phase 3 — Features (`sql/02_features.sql`, `scripts/03_build_features.py`)

Build a `vintage_features` table: one row per region × vintage. **Do the aggregation in
ClickHouse SQL**; this is the part of the project meant to teach ClickHouse.

**Vintage year assignment.** Seasons cross calendar years:
- Northern Hemisphere, vintage Y: growing season Apr–Oct of Y; winter = Oct (Y−1) – Mar (Y).
- Southern Hemisphere, vintage Y (= harvest year): growing season Oct (Y−1) – Apr (Y);
  winter = Apr – Sep (Y−1).

Use daily mean temperature `tavg = (tmax + tmin) / 2`.

| Feature | NH definition | SH definition |
|---|---|---|
| `gdd` | Σ max(tavg − 10, 0), Apr–Oct | same, Oct–Apr |
| `season_tavg` | mean tavg, Apr–Sep | mean tavg, Oct–Mar |
| `harvest_rain` | Σ rain, Aug–Sep | Σ rain, Feb–Mar |
| `winter_rain` | Σ rain, Oct (Y−1) – Mar | Σ rain, Apr – Sep (Y−1) |
| `flowering_rain` | Σ rain, June | Σ rain, Nov–Dec (Y−1) |
| `heat_days` | count tmax > 35 °C, Jun–Aug | count tmax > 35 °C, Dec–Feb |
| `frost_days` | count tmin < 0 °C, Apr–May | count tmin < 0 °C, Sep–Oct (Y−1) |
| `diurnal_range` | mean (tmax − tmin), Jul–Sep | mean (tmax − tmin), Jan–Mar |
| `winter_min_tmin` | min tmin, Dec (Y−1) – Feb (added: winter freeze, key for Okanagan) | min tmin, Jun–Aug (Y−1) |

Exclude incomplete seasons. Join to `vintage_ratings` and export the modelling table to
`outputs/results/modelling_table.csv`. Also run `corr(score, feature)` per region in
ClickHouse and save the results; these become an early "what matters?" chart.

## Phase 4 — Models (`scripts/04_models.py`)

### Task framings
1. **Regression:** predict `score`.
2. **Classification:** predict `great = score >= 92` (make the threshold a parameter; check
   the class balance it produces and report it).

### Models
| Model | Why |
|---|---|
| Mean predictor | Floor: anything must beat this |
| Linear regression, 3 features (`season_tavg`, `harvest_rain`, `winter_rain`) | Ashenfelter-style; explainable |
| Ridge regression, all features | Linear with all features, regularised for small data |
| CatBoost, lightly tuned | Strong traditional ML baseline (as in the book) |
| TabICL | Tabular foundation model (as in the book) |
| TabPFN | Tabular foundation model built for small data |

Fit models both **per region** and **pooled** (all regions, with `region` as a categorical
feature); report both.

### Evaluation — be strict, the data is tiny
- **Leave-one-vintage-out** cross-validation: hold out one year (all regions for that
  year), train on the rest, predict, repeat. Report MAE, RMSE, R².
- **Temporal holdout:** train on vintages up to 10 years before the latest, test on the
  most recent 10. This also tests extrapolation into a warmer climate.
- Hyperparameter tuning (CatBoost) must happen **inside** each training fold (nested), never
  on the test data.
- Classification: ROC AUC and accuracy, compared against the majority-class base rate.
- **Uncertainty:** for TabICL/TabPFN, predict the 10th/50th/90th percentiles and report
  10–90% interval coverage (target ≈ 80%). Quantile bands often undercover — check, don't assume.
- Set and record random seeds. Save all predictions and metrics to `outputs/results/`.

### Expectations
Even the book's lab-chemistry wine model explained only ~55% of variance. Weather alone
can't capture winemaking, vine age or changing critic tastes. **R² around 0.3–0.5 would be a
good result.** Report honestly; a negative or surprising result is still a finding.

### Interpretation
- Linear model coefficients in plain units (e.g. "points per 10 mm of harvest rain").
- Permutation importance for CatBoost/TabPFN/TabICL (scikit-learn `permutation_importance`).
- Note where regions differ (e.g. heat helps cool Mosel, may hurt warm Barossa).

## Phase 5 — Charts and findings (`scripts/05_charts.py`, `outputs/findings.md`)

Deck-ready PNGs, **16:9 at 1920×1080**, large readable labels, consistent colours across
charts, minimal chart junk. Planned charts:
1. Harvest rain vs. score (scatter, per region), the classic Bordeaux story.
2. Growing-season temperature over time per region: the warming trend.
3. Model comparison: MAE per model, leave-one-out vs. temporal holdout.
4. Predicted vs. actual scores with 10–90% bands for the best foundation model.
5. Feature importance per region.
6. Prediction for the most recent vintage(s), with uncertainty range.

`findings.md`: a one-page plain-language summary: what predicts a good vintage, which model
won, how confident we are, and caveats. This becomes the outline for the deck.

## Phase 6 — Deck (owner, outside Claude Code)

Working title: **"Can weather predict a great vintage? Formula vs. foundation model."**
- Visuals: Twinmotion vineyard scene at golden hour, rendered on the M4 (title slide,
  section dividers, an 8-second looping push-in video for the opener), leaving empty space
  for slide text.
- Content slides: the Phase 5 charts.

---

## Caveats to keep in mind

- **Small data:** ~40–50 vintages per region. Keep models simple; watch for overfitting.
- **Licensing:** TabPFN-2.5+ model weights are non-commercial — fine for this learning
  project; check terms before any paid/client use. Open-Meteo is free for non-commercial use.
  Vintage scores belong to their publisher: use them for analysis, cite the source in the deck.
- **Gridded weather** ≠ vineyard microclimate.
- **Climate drift:** recent seasons may fall outside the training range.

## Working conventions for Claude Code

- Work phase by phase; at the end of each phase, summarise what was built and how to
  check it, then stop for the owner to review.
- Scripts are re-runnable end to end (idempotent), with paths relative to the project root.
- Explain new SQL and ML concepts briefly in comments or in chat; the owner is learning.
- Don't install anything large without checking disk space first.
- Commit to git at the end of each phase with a clear message.
