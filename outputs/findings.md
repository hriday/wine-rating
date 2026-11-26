# Can weather predict a great vintage? Findings

*37 Wine Spectator vintage charts (1,004 rated vintages, 1972–2025) plus 19 regions with no critic
chart, all with daily weather from Open-Meteo (back to 1950 for the original six study regions
and the Okanagan, 1990 for the rest). Every model was tested on years it never saw.
Updated 2026-11-26 after expanding from 6 regions / 207 vintages.*

## 1. Partly, and less than the first six regions suggested
- Predicting each year without seeing it, weather-based models explain about **22%** of score
  variation across all 37 charts (R²; TabICL and TabPFN). A "region average" guess explains 6%.
  Typical miss: **~3.0 points**, against 3.2 for the region average. *(Chart 3)*
- With a **year trend** added (scores have drifted up), TabICL reaches **R² 0.29**, typical miss
  2.8 points. The trend alone gets 0.23, so weather adds a little beyond "later years score higher".
- With only the first six regions this looked stronger (R² 0.38, 0.51 with the trend). Those
  regions, Bordeaux and Burgundy especially, have long histories and wide score ranges. Most of
  the 31 added charts start in the 1990s, when scores were already bunched at 88–97, so there is
  less swing for weather to explain. **Within a typical chart, weather barely beats its average.**

## 2. What predicts a good vintage
- **Rain at harvest is still the one consistent signal.** 8 of 37 charts show a clear penalty
  (the 90% confidence interval excludes zero) and **none show a benefit**: about **0.4–0.8 points
  per 10 mm** in Bordeaux, Burgundy (red and white), the Douro and Barossa, and **1.9** in Napa,
  where harvest rain is rare. *(Chart 1)*
- **Warmth helps, never hurts, in this data:** 13 of 37 charts gain clearly from a warmer growing
  season, typically **+1.5 to +2.6 points per °C** (Burgundy, the Rhône, the Loire's Cabernet
  Franc, the Mosel, Oregon, NZ Pinot Noir, Victoria, Sauternes). None lose clearly. Bordeaux's
  +6 per °C is inflated: warmer seasons and higher scores rose over the same decades.
- The pooled models lean most on **harvest rain and heat accumulation (GDD)**. Winter rain,
  flowering rain, frost days, days over 35 °C and the hottest harvest day add nothing measurable.
  *(Chart 5)*
- **Wildfire smoke** (satellite fire data, 2001 on) was tested and does **not** improve
  predictions: TabICL's typical miss is 2.52 points with or without it, and 2.39 vs 2.37 when
  each documented smoke year is held out. The site shows it as a warning instead.

## 3. Which model won
- **No clear winner.** Holding out one year at a time: TabPFN 2.96, TabICL 3.00, the
  Ashenfelter-style 3-feature formula 3.03, tuned CatBoost 3.03, Ridge 3.05 points.
  The differences are about a tenth of a point. *(Chart 3)*
- Predicting the latest decade (2016–25) from earlier years only: TabPFN 2.58, the formula 2.71,
  CatBoost 2.75. Most models scored that decade too low (by 0.6–2.5 points).
- **"Great vintage" (score ≥ 92, 51% of vintages):** the simple 3-feature logistic formula is best
  (ROC AUC 0.69), ahead of TabPFN (0.65) and TabICL/CatBoost (0.62).
- **Bottom line:** the foundation models are not worse, but the simple formula is just as good.
  On this kind of data, model choice matters much less than the data itself.

## 4. How confident are we?
- **Only Bordeaux and Burgundy are genuinely predictable.** Per-region models explain about half
  of Bordeaux's swings (R² 0.50) and 0.3 of Burgundy's. With the year trend, six charts reach
  R² ≥ 0.3 (also California Zinfandel and Pinot Noir, Côte de Beaune, NZ Pinot Noir). For **19
  of 37 charts** weather predicts nothing useful (R² ≤ 0). Worst: Alsace, Loire Sauvignon
  Blanc, Champagne, Rioja.
- **The uncertainty bands are honest but wide.** TabICL's 10–90% range caught **76%** of real
  scores (target 80%; 80% with the year trend), at about **9 points wide**. A forecast can say
  "likely good" or "likely poor"; it can't say "93, not 95". *(Chart 4)*
- **In buyer terms** (TabICL with trend, every year hidden in turn): within 3 points of the
  critics **63%** of the time, and right about "better or worse than this region's average"
  **62%** of the time (a coin flip is 50%).
- **The latest decade surprised the models.** Trained only on vintages before 2016, TabICL
  called nearly every 2016–25 vintage below average. Critics have scored recent vintages ~2.8
  points higher on average than before 2015 (92.8 vs 90.0).

## 5. Forecasts for unscored vintages *(Chart 6)*
- Most 2024–2026 vintages are forecast at **91–96** (10–90% ranges about 88–98). This is
  close to each region's recent average, as you'd expect from a weak signal.
- **13 checks against critics' early (barrel-sample) ranges:** the forecast median falls
  inside the range for **8**: Napa 2024, Washington 2024, California Chardonnay and Merlot 2024,
  Burgundy white 2024, Barossa 2025, Priorat and Ribera 2023. Of the 5 misses, 4 are too
  optimistic (Rioja 2023, Victoria 2025, Champagne 2019, Oregon 2024) and 1 too pessimistic
  (NZ Pinot Noir 2026). Revisit when final scores are published.

## 6. Regions with no critic chart, including the Okanagan *(Chart 7)*
- A model trained on the other charts can predict a chart it has never seen, **weakly**:
  it explained 21% of year-to-year quality on average when each chart was held out in turn.
  It worked best for the Loire, the Southern Rhône, Burgundy and Bordeaux (R² 0.4–0.55) and
  failed for Champagne, California Chardonnay, Chile, Washington, Oregon and Alsace.
- **Weather-only scores.** For the 19 regions without critics, the site turns that outlook
  into a 100-point estimate: a typical chart's average (91) plus the outlook × a typical
  chart's swing (3.4 points). Tested on all 37 charts with each one hidden: typical miss
  **2.9 points**, against 3.0–3.2 with no weather. Weather helped on 28 of 37 charts. It ranks a
  region's years better than it pins the level: we don't know whether an unscored region
  normally scores like an 89 region or a 93 region.
- **Okanagan:** the growing season is **+2.2 °C** warmer than in 1951–80, among the most of
  any region here; 53 of 56 regions had warmer 2016–25 seasons than their 1991–2020 normal
  *(Chart 2)*. The 2026 vintage is estimated at **about 93 (likely 90–96)**.
- **The model barely knows freezes.** The −24 to −25 °C winters before the 2022–2024 vintages
  are almost outside the training data: only **1 of 1,004** scored vintages had a winter below
  −22 °C (Washington 2004, which scored 91). The site adds a separate freeze warning and a
  wildfire-smoke warning (e.g. Okanagan 2021, 2023).
- **First check against real Okanagan scores** (`04g`, only 7 vintages from Wine-Searcher's
  averaged critic scores): the **level is right** (estimates average 0.4 points high; all 7
  scores fall inside the 80% range), but there is **no ranking skill** (correlation −0.1; a
  flat 91 every year misses by 1.6 points vs 1.9). The IWFS BC card agrees: its 7/7 and 6/7
  years get the same average estimate (92.3). Too few years for a verdict, and none of them is
  a freeze year. **Next step:** more Okanagan scores, especially 2021–2024.

## Caveats
- **Small data:** 19–52 vintages per chart, most starting in the 1990s. Scores come from **one
  critic publication** and reflect its tastes. Some categories are proxies (Germany-wide
  Riesling for the Mosel, California Cabernet for Napa, Barossa + McLaren Vale for Barossa).
- **Gridded weather** (~10–25 km reanalysis) is not vineyard weather. Okanagan rainfall in
  particular looks too high.
- **Scores drift:** older charts use a wider range (Bordeaux 1974 = 58; nothing below 84 since
  1995), and recent vintages score higher across the board.
- Weather-only estimates for unscored regions assume a typical critic-scored level; they are
  not critics' scores.
- TabPFN used the openly licensed **v2** weights. Licences: TabPFN/TabICL weights and Open-Meteo
  are for non-commercial use; vintage scores belong to Wine Spectator. Cite both in the deck.
