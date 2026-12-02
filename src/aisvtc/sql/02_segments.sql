-- 02_segments.sql
-- From cleaned reports to one row per track segment with movement features.
-- Parameters: ${gap_minutes}, ${window_hours}, ${min_points}, ${min_duration_minutes},
-- ${min_moving_points}, ${max_kn}.
--
-- Speed thresholds used below (knots): stopped < 0.5; "under way" for course features >= 1;
-- slow 0.5 to 3; fast >= 15. They are fixed constants, listed in docs/DECISIONS.md.

-- Vessel table: the declared ship type of a vessel on this day is the most frequent
-- non-missing value over its cleaned reports (ties: alphabetical order).
CREATE OR REPLACE TABLE vessels AS
WITH type_counts AS (
    SELECT mmsi, ship_type, count(*) AS n FROM clean WHERE ship_type IS NOT NULL
    GROUP BY mmsi, ship_type
),
top_type AS (
    SELECT mmsi, ship_type, n_types FROM (
        SELECT mmsi, ship_type,
               count(*) OVER (PARTITION BY mmsi) AS n_types,
               row_number() OVER (PARTITION BY mmsi ORDER BY n DESC, ship_type) AS rk
        FROM type_counts) WHERE rk = 1
),
mob AS (
    SELECT mmsi, type_of_mobile FROM (
        SELECT mmsi, type_of_mobile,
               row_number() OVER (PARTITION BY mmsi ORDER BY count(*) DESC, type_of_mobile) AS rk
        FROM clean GROUP BY mmsi, type_of_mobile) WHERE rk = 1
),
base AS (SELECT mmsi, count(*) AS n_reports FROM clean GROUP BY mmsi)
SELECT b.mmsi, b.n_reports, t.ship_type AS ship_type_raw, coalesce(t.n_types, 0) AS n_declared_types,
       m.type_of_mobile AS transponder
FROM base b LEFT JOIN top_type t USING (mmsi) LEFT JOIN mob m USING (mmsi);

-- Downsample to at most one report per vessel and minute (the first one). This removes most
-- of the difference in reporting rate between transponder classes, which is not movement.
CREATE OR REPLACE TABLE pts AS
SELECT mmsi, ts, lat, lon, sog, cog FROM clean
QUALIFY row_number() OVER (PARTITION BY mmsi, date_trunc('minute', ts) ORDER BY ts) = 1;

-- Trips (gap rule) and fixed windows inside a trip. One (mmsi, trip_no, win_no) = one segment.
CREATE OR REPLACE TABLE seg_pts AS
WITH g AS (
    SELECT *, CASE WHEN lag(ts) OVER w IS NULL
                     OR epoch(ts - lag(ts) OVER w) > ${gap_minutes} * 60
                   THEN 1 ELSE 0 END AS starts_trip
    FROM pts WINDOW w AS (PARTITION BY mmsi ORDER BY ts)
),
t AS (
    SELECT *, sum(starts_trip) OVER (PARTITION BY mmsi ORDER BY ts
                                     ROWS UNBOUNDED PRECEDING) AS trip_no
    FROM g
),
s AS (
    SELECT *, CAST(floor(epoch(ts - min(ts) OVER (PARTITION BY mmsi, trip_no))
                         / (${window_hours} * 3600.0)) AS INTEGER) AS win_no
    FROM t
),
d1 AS (
    SELECT mmsi, trip_no, win_no, ts, lat, lon, cog,
           CASE WHEN sog <= ${max_kn} THEN sog END AS sog_c,
           epoch(ts - lag(ts) OVER w) AS dt_s,
           haversine_m(lag(lat) OVER w, lag(lon) OVER w, lat, lon) AS dist_m
    FROM s WINDOW w AS (PARTITION BY mmsi, trip_no, win_no ORDER BY ts)
),
-- v: reported speed over ground; where it is missing, the speed implied by the positions.
d2 AS (
    SELECT *, coalesce(sog_c, CASE WHEN dist_m / dt_s * 1.943844 <= ${max_kn}
                                   THEN dist_m / dt_s * 1.943844 END) AS v
    FROM d1
),
d3 AS (
    SELECT *, lag(v) OVER w AS p_v, lag(cog) OVER w AS p_cog
    FROM d2 WINDOW w AS (PARTITION BY mmsi, trip_no, win_no ORDER BY ts)
)
SELECT mmsi, trip_no, win_no, ts, lat, lon, cog, v, dt_s, dist_m,
       -- absolute speed change in knots per minute (steps of at most 3 minutes)
       CASE WHEN dt_s <= 180 THEN abs(v - p_v) / (dt_s / 60.0) END AS acc,
       -- absolute course change in degrees per minute, both ends under way
       CASE WHEN dt_s <= 180 AND v >= 1 AND p_v >= 1
            THEN (180 - abs(abs(cog - p_cog) % 360 - 180)) / (dt_s / 60.0) END AS turn,
       CASE WHEN v < 0.5 THEN 1 WHEN v >= 0.5 THEN 0 END AS stopped,
       CASE WHEN v < 0.5 AND p_v >= 0.5 THEN 1 ELSE 0 END AS stop_begins
FROM d3;

-- Stop runs: consecutive stopped points inside a segment.
CREATE OR REPLACE TABLE stop_runs AS
WITH r AS (
    SELECT *, sum(CASE WHEN stopped IS DISTINCT FROM p_stopped THEN 1 ELSE 0 END)
                  OVER (PARTITION BY mmsi, trip_no, win_no ORDER BY ts
                        ROWS UNBOUNDED PRECEDING) AS run_id
    FROM (SELECT *, lag(stopped) OVER (PARTITION BY mmsi, trip_no, win_no ORDER BY ts)
                    AS p_stopped FROM seg_pts)
)
SELECT mmsi, trip_no, win_no, run_id, epoch(max(ts) - min(ts)) / 60.0 AS run_min
FROM r WHERE stopped = 1 GROUP BY mmsi, trip_no, win_no, run_id;

CREATE OR REPLACE TABLE segments AS
WITH a AS (
    SELECT
        mmsi, trip_no, win_no,
        count(*)                                         AS n_points,
        count(*) FILTER (WHERE v >= 1)                   AS n_moving_points,
        min(ts)                                          AS t_start,
        max(ts)                                          AS t_end,
        -- kinematic
        avg(v)                                           AS sog_mean,
        median(v)                                        AS sog_median,
        coalesce(stddev_samp(v), 0)                      AS sog_std,
        quantile_cont(v, 0.10)                           AS sog_p10,
        quantile_cont(v, 0.90)                           AS sog_p90,
        max(v)                                           AS sog_max,
        avg(v) FILTER (WHERE v >= 0.5)                   AS moving_sog_mean,
        coalesce(stddev_samp(v) FILTER (WHERE v >= 0.5), 0) AS moving_sog_std,
        avg(CASE WHEN v >= 0.5 AND v < 3 THEN 1.0 WHEN v IS NOT NULL THEN 0.0 END) AS frac_slow,
        avg(CASE WHEN v >= 15 THEN 1.0 WHEN v IS NOT NULL THEN 0.0 END)            AS frac_fast,
        avg(acc)                                         AS acc_abs_mean,
        quantile_cont(acc, 0.90)                         AS acc_abs_p90,
        avg(turn)                                        AS turn_abs_mean,
        quantile_cont(turn, 0.90)                        AS turn_abs_p90,
        avg(CASE WHEN turn > 30 THEN 1.0 WHEN turn IS NOT NULL THEN 0.0 END) AS frac_turn_gt30,
        1 - sqrt(pow(avg(cos(radians(cog))) FILTER (WHERE v >= 1), 2)
               + pow(avg(sin(radians(cog))) FILTER (WHERE v >= 1), 2)) AS cog_circ_var,
        -- shape
        epoch(max(ts) - min(ts)) / 3600.0                AS duration_h,
        coalesce(sum(dist_m), 0) / 1000.0                AS path_km,
        haversine_m(arg_min(lat, ts), arg_min(lon, ts),
                    arg_max(lat, ts), arg_max(lon, ts)) / 1000.0 AS net_km,
        haversine_m(min(lat), min(lon), max(lat), max(lon)) / 1000.0 AS bbox_diag_km,
        sqrt(var_pop(lat) * pow(111.195, 2)
             + var_pop(lon) * pow(111.195 * cos(radians(avg(lat))), 2)) AS gyration_km,
        -- stops
        avg(CAST(stopped AS DOUBLE))                     AS frac_stopped,
        sum(stop_begins)                                 AS n_stops,
        -- spatial
        avg(lat) AS lat_mean, avg(lon) AS lon_mean,
        arg_min(lat, ts) AS lat_start, arg_min(lon, ts) AS lon_start,
        arg_max(lat, ts) AS lat_end,   arg_max(lon, ts) AS lon_end,
        -- temporal (clock time of the file, assumed UTC)
        avg(CASE WHEN hour(ts) >= 16 OR hour(ts) < 6 THEN 1.0 ELSE 0.0 END) AS frac_dark_hours
    FROM seg_pts GROUP BY mmsi, trip_no, win_no
),
ls AS (
    SELECT mmsi, trip_no, win_no, max(run_min) AS longest_stop_min
    FROM stop_runs GROUP BY mmsi, trip_no, win_no
)
SELECT
    a.mmsi AS vessel_key, a.trip_no, a.win_no, a.t_start, a.t_end, a.n_points, a.n_moving_points,
    a.sog_mean, a.sog_median, a.sog_std, a.sog_p10, a.sog_p90, a.sog_max,
    a.moving_sog_mean, a.moving_sog_std, a.frac_slow, a.frac_fast,
    a.acc_abs_mean, a.acc_abs_p90, a.turn_abs_mean, a.turn_abs_p90, a.frac_turn_gt30,
    a.cog_circ_var,
    a.duration_h, a.path_km, a.net_km,
    CASE WHEN a.path_km > 0 THEN least(1.0, a.net_km / a.path_km) ELSE 0 END AS straightness,
    a.bbox_diag_km, a.gyration_km,
    a.frac_stopped, CAST(a.n_stops AS DOUBLE) AS n_stops,
    coalesce(ls.longest_stop_min, 0) AS longest_stop_min,
    a.lat_mean, a.lon_mean, a.lat_start, a.lon_start, a.lat_end, a.lon_end,
    sin(2 * pi() * (hour(a.t_start + (a.t_end - a.t_start) / 2)
                    + minute(a.t_start + (a.t_end - a.t_start) / 2) / 60.0) / 24) AS hour_sin,
    cos(2 * pi() * (hour(a.t_start + (a.t_end - a.t_start) / 2)
                    + minute(a.t_start + (a.t_end - a.t_start) / 2) / 60.0) / 24) AS hour_cos,
    a.frac_dark_hours
FROM a LEFT JOIN ls USING (mmsi, trip_no, win_no);

-- Segment filter. all_segments keeps the counts for the data card.
CREATE OR REPLACE TABLE segment_filter_log AS
SELECT count(*) AS segments_all,
       count(*) FILTER (WHERE n_points >= ${min_points}
                          AND duration_h * 60 >= ${min_duration_minutes}) AS segments_long_enough,
       count(*) FILTER (WHERE n_points >= ${min_points}
                          AND duration_h * 60 >= ${min_duration_minutes}
                          AND n_moving_points >= ${min_moving_points}) AS segments_kept,
       count(DISTINCT vessel_key) AS vessels_all,
       count(DISTINCT vessel_key) FILTER (WHERE n_points >= ${min_points}
                          AND duration_h * 60 >= ${min_duration_minutes}) AS vessels_long_enough,
       count(DISTINCT vessel_key) FILTER (WHERE n_points >= ${min_points}
                          AND duration_h * 60 >= ${min_duration_minutes}
                          AND n_moving_points >= ${min_moving_points}) AS vessels_kept
FROM segments;

DELETE FROM segments
WHERE NOT (n_points >= ${min_points} AND duration_h * 60 >= ${min_duration_minutes}
           AND n_moving_points >= ${min_moving_points});
