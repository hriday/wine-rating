-- Phase 2: raw tables. (02_load.py drops and recreates them on every run.)
--
-- ClickHouse concepts used here:
--   * MergeTree: ClickHouse's main table engine. Data is stored on disk sorted by
--     the ORDER BY key, so queries filtering on (region, date) read only what they need.
--     (Unlike Postgres/MySQL, ORDER BY here is the physical sort key, not a query clause.)
--   * LowCardinality(String): stores a column with few distinct values (5 regions) as a
--     small dictionary + integer codes. Smaller and faster than a plain String.
--   * Float32: 4-byte floats, plenty of precision for weather measured to 0.1 °C / 0.1 mm.
--   * Date32, not Date: plain Date is a 2-byte day count from 1970-01-01, so it cannot
--     store our 1950s weather. Date32 covers 1900-2299.

CREATE TABLE weather_daily (
    region LowCardinality(String),
    date   Date32,
    tmax   Float32,   -- daily max temperature, °C
    tmin   Float32,   -- daily min temperature, °C
    rain   Float32    -- daily precipitation, mm
) ENGINE = MergeTree ORDER BY (region, date);

CREATE TABLE vintage_ratings (
    region  LowCardinality(String),
    vintage UInt16,   -- harvest year
    score   Float32,  -- published vintage score
    source  String    -- which vintage chart it came from
) ENGINE = MergeTree ORDER BY (region, vintage);

-- Copy of config/regions.csv, so SQL can look up each region's hemisphere.
CREATE TABLE regions (
    region        LowCardinality(String),
    lat           Float32,
    lon           Float32,
    hemisphere    LowCardinality(String),  -- 'N' or 'S'
    in_main_chart UInt8                    -- 1 = rated on the main vintage chart (used in
                                           --     the main validation); 0 = own source (Okanagan)
) ENGINE = MergeTree ORDER BY region;

-- Satellite fire detections (NASA FIRMS, MODIS) within 300 km of a region, during the
-- ripening/harvest window. One row per detection; frp = fire radiative power (MW).
CREATE TABLE fire_detections (
    region  LowCardinality(String),
    date    Date32,
    dist_km Float32,   -- distance from the region's point
    frp     Float32
) ENGINE = MergeTree ORDER BY (region, date);

-- Which (region, vintage) fire seasons were checked. Needed to tell "no fires" (0) from
-- "no satellite data" (NULL, e.g. before MODIS began in 2001).
CREATE TABLE fire_seasons (
    region  LowCardinality(String),
    vintage UInt16
) ENGINE = MergeTree ORDER BY (region, vintage);
