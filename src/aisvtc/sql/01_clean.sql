-- 01_clean.sql
-- Load one DMA daily CSV and apply the six cleaning rules of the sibling project
-- ais-mobility-warehouse (sql/21..26 there, written for PostgreSQL), re-implemented
-- for DuckDB. Each rule writes one row to cleaning_log.
-- Parameters: ${csv}, ${mmsi_min}, ${mmsi_max}, ${lat_min}, ${lat_max}, ${lon_min},
-- ${lon_max}, ${max_kn}.

-- Great-circle distance in metres (mean Earth radius). NULL if any input is NULL
-- (DuckDB's least() skips NULLs, so the guard is needed).
CREATE OR REPLACE MACRO haversine_m(lat1, lon1, lat2, lon2) AS
    CASE WHEN lat1 IS NULL OR lon1 IS NULL OR lat2 IS NULL OR lon2 IS NULL THEN NULL
    ELSE 2 * 6371008.8 * asin(least(1.0, sqrt(
        pow(sin(radians(lat2 - lat1) / 2), 2)
        + cos(radians(lat1)) * cos(radians(lat2)) * pow(sin(radians(lon2 - lon1) / 2), 2))))
    END;

CREATE OR REPLACE TABLE cleaning_log (step INTEGER, rule VARCHAR, rows_before BIGINT,
                                      rows_removed BIGINT, rows_after BIGINT);

-- Step 0: typed copy. row_hash covers all 26 source columns and is used by rule 1 only.
-- Only movement columns, the transmitter type and the declared ship type are kept.
-- Name, callsign, IMO, dimensions, draught, cargo type and destination never leave this step.
CREATE OR REPLACE TABLE typed AS
SELECT
    md5_number(concat_ws(chr(31),
        coalesce("# Timestamp", ''), coalesce("Type of mobile", ''), coalesce("MMSI", ''),
        coalesce("Latitude", ''), coalesce("Longitude", ''), coalesce("Navigational status", ''),
        coalesce("ROT", ''), coalesce("SOG", ''), coalesce("COG", ''), coalesce("Heading", ''),
        coalesce("IMO", ''), coalesce("Callsign", ''), coalesce("Name", ''),
        coalesce("Ship type", ''), coalesce("Cargo type", ''), coalesce("Width", ''),
        coalesce("Length", ''), coalesce("Type of position fixing device", ''),
        coalesce("Draught", ''), coalesce("Destination", ''), coalesce("ETA", ''),
        coalesce("Data source type", ''), coalesce("A", ''), coalesce("B", ''),
        coalesce("C", ''), coalesce("D", '')))                    AS row_hash,
    strptime("# Timestamp", '%d/%m/%Y %H:%M:%S')                  AS ts,
    "Type of mobile"                                              AS type_of_mobile,
    CAST("MMSI" AS BIGINT)                                        AS mmsi,
    CAST("Latitude" AS DOUBLE)                                    AS lat,
    CAST("Longitude" AS DOUBLE)                                   AS lon,
    CAST("SOG" AS DOUBLE)                                         AS sog,
    CAST("COG" AS DOUBLE)                                         AS cog,
    nullif("Ship type", 'Undefined')                              AS ship_type
FROM read_csv('${csv}', header = true, all_varchar = true, delim = ',', quote = '"');

-- rid is the line order of the file (DuckDB keeps insertion order in rowid).
CREATE OR REPLACE TABLE numbered AS SELECT rowid AS rid, * FROM typed;
DROP TABLE typed;

INSERT INTO cleaning_log SELECT 0, 'typed_copy', count(*), 0, count(*) FROM numbered;

-- Rule 1: exact duplicates (all 26 columns equal); keep the first line.
CREATE OR REPLACE TABLE r1 AS
SELECT * EXCLUDE (row_hash) FROM numbered
QUALIFY row_number() OVER (PARTITION BY row_hash ORDER BY rid) = 1;
INSERT INTO cleaning_log
SELECT 1, 'exact_duplicates', (SELECT count(*) FROM numbered),
       (SELECT count(*) FROM numbered) - count(*), count(*) FROM r1;
DROP TABLE numbered;

-- Rule 2: keep ship transponders only (Class A and Class B).
CREATE OR REPLACE TABLE r2 AS SELECT * FROM r1 WHERE type_of_mobile IN ('Class A', 'Class B');
INSERT INTO cleaning_log
SELECT 2, 'non_vessel_transmitter', (SELECT count(*) FROM r1),
       (SELECT count(*) FROM r1) - count(*), count(*) FROM r2;
DROP TABLE r1;

-- Rule 3: keep MMSIs in the ship range (9 digits, first digit 2-7).
CREATE OR REPLACE TABLE r3 AS SELECT * FROM r2 WHERE mmsi BETWEEN ${mmsi_min} AND ${mmsi_max};
INSERT INTO cleaning_log
SELECT 3, 'invalid_ship_mmsi', (SELECT count(*) FROM r2),
       (SELECT count(*) FROM r2) - count(*), count(*) FROM r3;
DROP TABLE r2;

-- Rule 4: keep positions inside the study area (also removes latitude 91 = not available).
CREATE OR REPLACE TABLE r4 AS
SELECT * FROM r3
WHERE lat BETWEEN ${lat_min} AND ${lat_max} AND lon BETWEEN ${lon_min} AND ${lon_max};
INSERT INTO cleaning_log
SELECT 4, 'outside_study_area', (SELECT count(*) FROM r3),
       (SELECT count(*) FROM r3) - count(*), count(*) FROM r4;
DROP TABLE r3;

-- Rule 5: one report per ship and second; keep the first line.
CREATE OR REPLACE TABLE r5 AS
SELECT * FROM r4
QUALIFY row_number() OVER (PARTITION BY mmsi, ts ORDER BY rid) = 1;
INSERT INTO cleaning_log
SELECT 5, 'same_ship_same_second', (SELECT count(*) FROM r4),
       (SELECT count(*) FROM r4) - count(*), count(*) FROM r5;
DROP TABLE r4;

-- Rule 6: isolated position jumps. A report is removed when the implied speed from the
-- previous report AND to the next report of the same ship are both above ${max_kn} knots.
CREATE OR REPLACE TABLE clean AS
WITH n AS (
    SELECT *,
           lag(lat)  OVER w AS p_lat, lag(lon)  OVER w AS p_lon, lag(ts)  OVER w AS p_ts,
           lead(lat) OVER w AS n_lat, lead(lon) OVER w AS n_lon, lead(ts) OVER w AS n_ts
    FROM r5
    WINDOW w AS (PARTITION BY mmsi ORDER BY ts)
),
s AS (
    SELECT *,
           haversine_m(p_lat, p_lon, lat, lon) / epoch(ts - p_ts) * 1.943844 AS kn_in,
           haversine_m(lat, lon, n_lat, n_lon) / epoch(n_ts - ts) * 1.943844 AS kn_out
    FROM n
)
SELECT rid, ts, type_of_mobile, mmsi, lat, lon, sog, cog, ship_type
FROM s
WHERE NOT (coalesce(kn_in, 0) > ${max_kn} AND coalesce(kn_out, 0) > ${max_kn});
INSERT INTO cleaning_log
SELECT 6, 'position_jumps', (SELECT count(*) FROM r5),
       (SELECT count(*) FROM r5) - count(*), count(*) FROM clean;
DROP TABLE r5;
