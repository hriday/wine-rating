# Where the vintage scores come from

All main-chart scores in `ratings.csv` are from **Wine Spectator's free online vintage
charts** (100-point scale), read on 2026-11-25. Scores belong to Wine Spectator: use for
analysis only, and cite "Wine Spectator vintage charts" in the deck.

Transcribed from the page text by Claude Code, then independently spot-checked: 13 randomly
chosen values re-read from the live pages by a separate reader, 13/13 matched.

**Expansion (2026-11-25, same day):** 31 more chart categories, read by four parallel readers.
The six charts already entered were re-read by them and matched exactly; a further 18 random
values from the new charts were re-read by a separate reader, 18/18 matched. Total: 1,004 rows,
37 charts.

| region (ours) | Wine Spectator category | years | URL |
|---|---|---|---|
| bordeaux | Bordeaux: Vintage Reds Pre-1995 (all Bordeaux reds) | 1972-1994 | https://www.winespectator.com/vintage-charts/region/bordeaux-vintage-reds-pre-1995 |
| bordeaux | Bordeaux: Left Bank Reds (Médoc, Pessac-Léognan) | 1995-2023 | https://www.winespectator.com/vintage-charts/region/bordeaux-left-bank-reds-medoc-pessac-leognan |
| burgundy | Burgundy: Older Vintage Reds | 1978, 1980-1994 | https://www.winespectator.com/vintage-charts/region/burgundy-older-vintage-reds |
| burgundy | Burgundy: Côtes de Nuits Reds | 1995-2023 | https://www.winespectator.com/vintage-charts/region/burgundy-cotes-de-nuits-reds |
| mosel | Germany: Riesling (no Mosel-only chart) | 1995-2024 | https://www.winespectator.com/vintage-charts/region/germany |
| napa | California: Cabernet Sauvignon/Franc (page titled "Napa Cabernet") | 1991-2023 | https://www.winespectator.com/vintage-charts/region/california-cabernet-napa |
| barossa | Barossa and McLaren Vale: Shiraz | 2001-2024 | https://www.winespectator.com/vintage-charts/region/barossa-and-mclaren-vale |
| douro | Douro Valley: Red Wines | 2000-2022 | https://www.winespectator.com/vintage-charts/region/douro-valley-reds |

## Charts added in the expansion

Base URL `https://www.winespectator.com/vintage-charts/region/` + slug. Years are the
continuous run of final scores used.

| region (ours) | category | slug | years |
|---|---|---|---|
| bordeaux_right | Bordeaux Right Bank Reds | bordeaux-right-bank-reds-pomerol-st-emilion | 1995-2023 |
| sauternes | Bordeaux / Sauternes and Barsac | bordeaux-sauternes | 1995-2023 |
| burgundy_beaune | Burgundy Côtes de Beaune Reds | burgundy-cotes-de-beaune-reds | 1995-2023 |
| burgundy_white | Burgundy Whites | burgundy-white | 1984-2023 |
| champagne | Champagne | champagne | 1995-2000, 2002-2018 |
| loire_cabfranc / _chenin / _sauvignon | Loire Valley (three columns) | loire | 2002-2023 |
| rhone_north | Northern Rhône | rhone-northern | 1995-2023 |
| rhone_south | Southern Rhône | rhone-southern | 1995-2023 |
| alsace | Alsace | alsace | 2000-2023 |
| piedmont | Piedmont | piedmont | 1995-2021 |
| bolgheri | Tuscany / Bolgheri and Maremma | tuscany-bolgheri-maremma | 1996-2023 |
| brunello | Tuscany / Brunello di Montalcino | tuscany-brunello-di-montalcino | 1995-2021 |
| chianti | Tuscany / Chianti and Chianti Classico | tuscany-chianti-and-chianti-classico | 1997-2023 |
| priorat | Priorat | priorat | 2000-2022 |
| ribera | Ribera del Duero | ribera-del-duero | 2000-2022 |
| rioja | Rioja | rioja | 2000-2022 |
| wachau | Austria: White Wines | austria | 2001-2023 |
| ca_chardonnay | California Chardonnay | california-chardonnay | 1996-2023 |
| ca_merlot | California Merlot | california-merlot | 2005-2023 |
| ca_pinot | California Pinot Noir | california-pinot-noir | 1996-2024 |
| ca_zinfandel | California Zinfandel | california-zinfandel | 2004-2024 |
| ca_rhone | California Rhône-Style Reds | california-rhone-style-reds | 2000-2023 (no 2020: "NA") |
| oregon | Oregon: Pinot Noir | oregon | 1998-2023 |
| washington | Washington | washington | 2000-2023 |
| victoria | Victoria: Shiraz | victoria | 2001-2024 |
| nz_pinot | New Zealand: Pinot Noir | new-zealand | 2001-2025 |
| south_africa | South Africa | south-africa | 1999-2024 |
| mendoza | Argentina / Mendoza | argentina | 1997-2023 |
| chile | Chile: Reds | chile | 1997-2022 |

Weather points are one representative location per chart (e.g. Russian River for California
Pinot Noir, Paso Robles for Rhône-style reds, Central Otago for New Zealand Pinot); see
`config/regions.csv`. California Pinot 2020 (87) is Wine Spectator's Northern California
rating, which matches our Russian River point.

## Deliberately left out

- **Vintage Port:** a vintage is only "declared" in good years, so bad years are missing
  by design (selection bias). Douro Valley Reds is used instead.
- **Germany pre-1995** (1976, 1983, 1985, 1988, 1990): scattered famous years only, not a
  continuous series, so the same selection bias applies.
- **Preliminary range scores** (from barrel samples): kept in `data/ratings_prelim.csv` as
  out-of-sample checks (13 ranges, e.g. napa 2024 93-96, barossa 2025 88-91).
- **Sauternes before 1995 and Champagne's scattered older years**: not continuous runs (skipped
  years are usually poor ones), so including them would bias the data upward.
- **Chart years with "NYR" / "NA"** (not yet rated / not available).
- **Burgundy 1979:** not on the chart.

## Caveats

- Older charts use a wider range (Bordeaux 1974 = 58) than modern ones (nothing below 84
  since 1995). This may be critic grade inflation or genuinely more reliable winemaking;
  the models must cope with it either way.
- Categories are proxies: Germany-wide Riesling for Mosel, California Cabernet for Napa,
  Barossa *and McLaren Vale* for Barossa; Bordeaux switches from all-reds to Left Bank in 1995.

## Okanagan: test scores only (`data/ratings_okanagan.csv`)

Kept separate from `ratings.csv` so they never enter model training; used only by
`scripts/04g_okanagan_check.py` to test the weather-only estimates. Read 2026-11-26.

- **Wine-Searcher**, British Columbia chart, *Okanagan Valley* row, "Fine Wine" price level, all
  styles: https://www.wine-searcher.com/vintage-chart/all/fine-wines/467-british-columbia
  Averaged scores from 40+ critics, 100-point scale. Only 7 vintages listed (1997, 2002, 2004,
  2012, 2013, 2019, 2020). Other price levels may list more years, but the site blocks
  automated access (HTTP 403 on the second page view), so those need reading in a browser.
- **IWFS vintage card** (International Wine & Food Society), as quoted by Joseph Temple,
  https://blog.iwfs.org/2023/05/an-update-on-wines-of-british-columbia-vintages-2010-2022/
  All of British Columbia, 7-point scale: 7/7 for 2014, 2016, 2020; 6/7 for 2012, 2013, 2015,
  2017, 2018. Method not described.
- Checked, no scores: The Grape Report's Okanagan page ("No vintage scores recorded"); Wines of
  BC annual vintage reports (descriptive, not scored).
