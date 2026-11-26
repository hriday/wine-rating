-- Phase 3: one row per region x vintage with viticulture weather features.
-- Run by scripts/03_build_features.py (which splits this file on ';').
--
-- THE TRICK: a "season month" number (sm) relative to each vintage.
--
-- Seasons cross calendar years (NH winter = Oct of the previous year .. Mar), so we
-- can't just GROUP BY toYear(date). Instead, every day is considered for TWO candidate
-- vintages - its own calendar year and the next one - using arrayJoin, which turns
-- one row into one row per array element:
--
--     day 2009-10-15  ->  (vintage 2009, sm = 10)   October of the vintage year
--                         (vintage 2010, sm = -2)   October of the year BEFORE
--
-- sm = (year_of_day - vintage) * 12 + month_of_day, so for vintage Y:
--     Oct(Y-1) = -2, Nov(Y-1) = -1, Dec(Y-1) = 0, Jan = 1, ..., Oct = 10.
--
-- Southern Hemisphere seasons are ~6 months ahead of the calendar (vintage Y =
-- harvest in early Y, growing season Oct(Y-1)..Apr(Y)), so for 'S' regions we add 6.
-- Then the SAME windows work for both hemispheres:
--
--     feature          sm window   NH months            SH months (+6 shift)
--     gdd              4..10       Apr-Oct              Oct(Y-1)-Apr
--     season_tavg      4..9        Apr-Sep              Oct(Y-1)-Mar
--     harvest_rain     8..9        Aug-Sep              Feb-Mar
--     winter_rain      -2..3       Oct(Y-1)-Mar         Apr-Sep(Y-1)
--     heat_days        6..8        Jun-Aug              Dec(Y-1)-Feb
--     diurnal_range    7..9        Jul-Sep              Jan-Mar
--     winter_min_tmin  0..2        Dec(Y-1)-Feb         Jun-Aug(Y-1)   [extra, see below]
--     harvest_tmax_max 8..10       Aug-Oct              Feb-Apr        [extra, see below]
--   Two windows differ between hemispheres in the brief, so they use if():
--     flowering_rain   NH 6..6 (Jun)              SH 5..6 (Nov-Dec Y-1)
--     frost_days       NH 4..5 (Apr-May)          SH 3..4 (Sep-Oct Y-1)
--
-- Extra feature not in the original brief: winter_min_tmin, the coldest night of
-- mid-winter. Severe freezes (below about -20 C) kill buds and vines - a key risk in
-- the Okanagan (e.g. Dec 2022, Jan 2024), barely relevant in Bordeaux.
-- Extra: harvest_tmax_max, the hottest day around harvest. A short heatwave at picking time
-- (Napa, early Sept 2022) can shrivel fruit, but barely moves the season averages.
--
-- Conditional aggregates: sumIf(x, cond) / avgIf / countIf / minIf aggregate only the
-- rows where cond is true. They let us compute every feature in ONE pass over the data.

DROP TABLE IF EXISTS vintage_weather;

CREATE TABLE vintage_weather
ENGINE = MergeTree ORDER BY (region, vintage)
AS
SELECT
    region,
    toUInt16(vintage)                                                  AS vintage,
    hemisphere,
    in_main_chart,

    -- Growing degree days: heat accumulated above 10 C, the vine's growth threshold.
    round(sumIf(greatest(tavg - 10, 0), sm BETWEEN 4 AND 10), 1)       AS gdd,
    round(avgIf(tavg, sm BETWEEN 4 AND 9), 2)                          AS season_tavg,
    round(sumIf(rain, sm BETWEEN 8 AND 9), 1)                          AS harvest_rain,
    round(sumIf(rain, sm BETWEEN -2 AND 3), 1)                         AS winter_rain,
    round(sumIf(rain, if(hemisphere = 'N', sm = 6, sm BETWEEN 5 AND 6)), 1) AS flowering_rain,
    countIf(tmax > 35 AND sm BETWEEN 6 AND 8)                          AS heat_days,
    countIf(tmin < 0 AND if(hemisphere = 'N', sm BETWEEN 4 AND 5, sm BETWEEN 3 AND 4)) AS frost_days,
    round(avgIf(tmax - tmin, sm BETWEEN 7 AND 9), 2)                   AS diurnal_range,
    round(minIf(tmin, sm BETWEEN 0 AND 2), 1)                          AS winter_min_tmin,
    round(maxIf(tmax, sm BETWEEN 8 AND 10), 1)                         AS harvest_tmax_max
FROM
(
    -- One row per (day, candidate vintage), with its season month.
    SELECT
        w.region                                   AS region,
        r.hemisphere                               AS hemisphere,
        r.in_main_chart                            AS in_main_chart,
        w.date                                     AS date,
        w.tmax                                     AS tmax,
        w.tmin                                     AS tmin,
        w.rain                                     AS rain,
        (w.tmax + w.tmin) / 2                      AS tavg,
        toInt32(toYear(w.date))                    AS year,
        arrayJoin([year, year + 1])                AS vintage,
        (year - vintage) * 12 + toMonth(w.date)
            + if(r.hemisphere = 'S', 6, 0)         AS sm
    FROM weather_daily AS w
    INNER JOIN regions AS r ON w.region = r.region
)
WHERE sm BETWEEN -2 AND 10          -- only the 13 months any feature uses
-- hemisphere/in_main_chart are fixed per region, so grouping by them changes nothing,
-- but lets us use them as plain columns. (ClickHouse gotcha: writing
-- any(hemisphere) AS hemisphere would make EVERY later mention of `hemisphere` in this
-- query mean any(...), because ClickHouse aliases apply query-wide.)
GROUP BY region, hemisphere, in_main_chart, vintage
-- Exclude incomplete seasons: the window must start at sm=-2, end at sm=10, and have
-- no missing days in between. (Drops e.g. NH 1950, which would need Oct-Dec 1949.)
HAVING min(sm) = -2
   AND max(sm) = 10
   AND count() = dateDiff('day', min(date), max(date)) + 1;


-- ---------------------------------------------------------------------------------
-- Fire / smoke features, from satellite fire detections (fire_detections), for the
-- ripening and harvest window (NH Jul-Oct, SH Dec(Y-1)-Apr; the fetch script only keeps
-- those days). Defined up front from fire records, not tuned on wine scores:
--   fire_frp_100km   log10(1 + total fire intensity within 100 km, MW): nearby burning
--   fire_days_100km  days with >= 2,000 MW of fire within 100 km: big nearby fire days
--   (First tried >= 1,000 MW within 300 km: in the West even quiet years scored 25-50 days,
--   so it couldn't tell fire years apart. Re-set using fire records only, never scores:
--   quiet years now score 0-5 days, known fire years 8-32.)
-- Built from fire_seasons (the seasons actually checked) LEFT JOIN the daily totals, so a
-- checked season with no fires gets 0, not a missing value.

DROP TABLE IF EXISTS vintage_fire;

CREATE TABLE vintage_fire
ENGINE = MergeTree ORDER BY (region, vintage)
AS
SELECT
    s.region                                         AS region,
    s.vintage                                        AS vintage,
    round(log10(1 + sum(d.frp_100)), 2)              AS fire_frp_100km,
    toUInt16(countIf(d.frp_100 >= 2000))             AS fire_days_100km
FROM fire_seasons AS s
LEFT JOIN
(
    -- One row per region and day: fire totals near the region.
    SELECT
        f.region                                     AS region,
        f.date                                       AS date,
        -- Southern Hemisphere December belongs to the NEXT vintage (harvest year).
        toUInt16(toYear(f.date) + if(r.hemisphere = 'S' AND toMonth(f.date) = 12, 1, 0)) AS vintage,
        sumIf(f.frp, f.dist_km <= 100)               AS frp_100
    FROM fire_detections AS f
    INNER JOIN regions AS r ON f.region = r.region
    GROUP BY f.region, f.date, vintage
) AS d ON s.region = d.region AND s.vintage = d.vintage
GROUP BY s.region, s.vintage;

-- Final table: weather features + fire features. join_use_nulls makes vintages with no
-- fire record (before 2001, or not fetched) NULL instead of a misleading 0.
DROP TABLE IF EXISTS vintage_features;

CREATE TABLE vintage_features
ENGINE = MergeTree ORDER BY (region, vintage)
AS
SELECT w.*, f.fire_frp_100km AS fire_frp_100km, f.fire_days_100km AS fire_days_100km
FROM vintage_weather AS w
LEFT JOIN vintage_fire AS f ON w.region = f.region AND w.vintage = f.vintage
SETTINGS join_use_nulls = 1;
