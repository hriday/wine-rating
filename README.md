# wine-rating: can weather predict a great vintage?

A learning project that loads up to 75 years of daily weather for 56 wine regions into ClickHouse,
turns each growing season into viticulture features (heat, harvest rain, winter freeze, frost,
wildfire smoke), and tests how well a classic Ashenfelter-style formula, gradient boosting and
tabular foundation models (TabICL, TabPFN) predict critics' vintage scores.

It powers **[wine.moosha.org](https://wine.moosha.org)**, a vintage chart with weather-based
forecasts for vintages critics haven't scored yet, a "vintage envelope" for every region, and a
label scanner (photo → region and year → how that vintage rated).

**Short answer:** partly. Weather explains about 20–30% of the year-to-year swing in scores
across 37 critic charts, and much more in Bordeaux and Burgundy. Rain at harvest is the most
consistent signal, and the weather is better at flagging poor years than at picking great ones.
The full write-up is in [`outputs/findings.md`](outputs/findings.md).

![The vintage envelope](outputs/charts/08_envelope.png)

## What's in here

| Path | What it is |
|---|---|
| `config/regions.csv` | 56 regions: coordinates, hemisphere, style, whether a critic chart covers them |
| `scripts/01_fetch_weather.py` | Daily weather from the Open-Meteo archive (`--update` for incremental refreshes) |
| `scripts/01b_fetch_fires.py` | NASA FIRMS satellite fire detections near each region (wildfire smoke) |
| `sql/`, `scripts/02_load.py`, `03_build_features.py` | ClickHouse schema and the season features, computed in SQL |
| `scripts/04_models.py` … `04g_*.py` | Model comparison: leave-one-vintage-out, temporal holdout, transfer to unseen regions, uncertainty bands |
| `scripts/05_charts.py`, `05b_envelope.py` | Deck charts (1920×1080) and the vintage envelope |
| `scripts/06_export_site.py`, `site/` | Static website: one HTML page + `data.json` |
| `server/` | Small FastAPI backend that lets Claude read label photos (rate-limited, key stays server-side) |
| `scripts/refresh.sh` | Weekly refresh: new weather → features → forecasts → site |
| `CLAUDE.md` | The original project brief, phase by phase |

## Critic scores are not included

The models learn from published vintage scores, which belong to their publishers (the original
run used Wine Spectator's free online charts). **This repository does not redistribute them.**
[`data/ratings_sources.md`](data/ratings_sources.md) lists exactly which charts and years were
used, with URLs, so you can build your own `data/ratings.csv` from sources you're allowed to use:

```
region,vintage,score,source
bordeaux,2016,97,<where the score came from>
```

`data/ratings_example.csv` shows the format; `scripts/validate_ratings.py` checks your file.
Results tables that contain scores (`modelling_table.csv`, per-vintage predictions) are
regenerated locally and gitignored. The charts and the aggregate metrics are kept.

## Running it

Needs Python 3.10+, ~5 GB of disk, and a CPU is fine (the datasets are small).

```bash
# Python environment
uv venv .venv --python 3.12
uv pip install clickhouse-connect pandas numpy scikit-learn catboost tabicl tabpfn ucimlrepo matplotlib requests

# ClickHouse: a single binary, run from the project folder
mkdir -p bin db && (cd bin && curl https://clickhouse.com/ | sh)
(cd db && ../bin/clickhouse server) &          # stop with: pkill -f "clickhouse server"

# Data and features
.venv/bin/python scripts/01_fetch_weather.py   # first run takes a while (free-tier API limits)
.venv/bin/python scripts/01b_fetch_fires.py    # optional; needs a free FIRMS key in .env as FIRMS_MAP_KEY=...
.venv/bin/python scripts/02_load.py
.venv/bin/python scripts/03_build_features.py  # needs your data/ratings.csv

# Models, charts, site
.venv/bin/python scripts/04_models.py          # ~20 min on an M1; then 04b ... 04g
.venv/bin/python scripts/05_charts.py
.venv/bin/python scripts/05b_envelope.py
.venv/bin/python scripts/06_export_site.py
sh scripts/07_vendor_scanner.sh                # downloads the label scanner's OCR/HEIC libraries
cd site && python3 -m http.server 8000         # open http://localhost:8000
```

Every script is re-runnable and explains itself in its header comment. `scripts/deploy_site.sh`,
`refresh.sh` and `server/` are set up for the author's own server; adjust the host names to
deploy your own copy.

## Data sources and licences

- **Weather:** [Open-Meteo](https://open-meteo.com/) historical weather API (ERA5-based
  reanalysis, ~10–25 km grid), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Gridded weather is not vineyard weather.
- **Fires:** [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) MODIS active-fire data.
- **Grape ripening bands:** after Jones (2006), *Climate and terroir: impacts of climate
  variability and change on wine*.
- **Models:** [TabICL](https://github.com/soda-inria/tabicl) and
  [TabPFN](https://github.com/PriorLabs/TabPFN) (check their weight licences before any
  commercial use), CatBoost, scikit-learn. The modelling recipe follows Christoph Molnar's
  [*Tabular Foundation Models*](https://tabularfoundationmodels.com).
- **Label scanner libraries** (downloaded, not committed): see
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

Code is released under the [MIT License](LICENSE).
