"""Data preparation: one DMA daily CSV -> cleaned reports -> segment feature table (Parquet).

All heavy work is DuckDB SQL (``sql/01_clean.sql``, ``sql/02_segments.sql``). The result is
cached as Parquet so that modelling never reads the raw file again.
"""

from __future__ import annotations

import time
from pathlib import Path
from string import Template
from typing import Any

import duckdb
import pandas as pd

from aisvtc.config import SQL_DIR, ClassMap, Paths
from aisvtc.features import FEATURES


def _run_sql_file(con: duckdb.DuckDBPyConnection, name: str, params: dict[str, Any]) -> None:
    sql = Template((SQL_DIR / name).read_text(encoding="utf-8")).substitute(params)
    con.execute(sql)


def connect(db_path: Path | None, threads: int = 2, memory_limit: str = "3GB") -> Any:
    con = duckdb.connect(str(db_path) if db_path else ":memory:")
    con.execute(f"SET threads = {int(threads)}")
    con.execute(f"SET memory_limit = '{memory_limit}'")
    con.execute("SET preserve_insertion_order = true")
    if db_path:
        tmp = db_path.parent / "duckdb_tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory = '{tmp.as_posix()}'")
    return con


def sql_params(csv: Path, params: dict[str, Any]) -> dict[str, Any]:
    c, s = params["cleaning"], params["segments"]
    return {
        "csv": csv.as_posix(),
        "mmsi_min": c["mmsi_min"], "mmsi_max": c["mmsi_max"],
        "lat_min": c["lat_min"], "lat_max": c["lat_max"],
        "lon_min": c["lon_min"], "lon_max": c["lon_max"],
        "max_kn": c["max_jump_kn"],
        "gap_minutes": s["gap_minutes"], "window_hours": s["window_hours"],
        "min_points": s["min_points"], "min_duration_minutes": s["min_duration_minutes"],
        "min_moving_points": s["min_moving_points"],
    }  # fmt: skip


def run_sql_pipeline(con: Any, csv: Path, params: dict[str, Any]) -> None:
    p = sql_params(csv, params)
    _run_sql_file(con, "01_clean.sql", p)
    _run_sql_file(con, "02_segments.sql", p)


def prepare_day(
    day: str, csv: Path, params: dict[str, Any], class_map: ClassMap, paths: Paths
) -> dict[str, Any]:
    """Run the SQL pipeline for one day and write the cached tables. Returns a summary."""
    paths.ensure()
    db_path = paths.interim / f"prep_{day}.duckdb"
    if db_path.exists():
        db_path.unlink()
    t0 = time.time()
    con = connect(db_path, threads=int(params["n_jobs"]))
    try:
        run_sql_pipeline(con, csv, params)
        log = con.execute("SELECT * FROM cleaning_log ORDER BY step").df()
        seg_log = con.execute("SELECT * FROM segment_filter_log").df()
        vessels = con.execute("SELECT * FROM vessels ORDER BY mmsi").df()
        segments = con.execute(
            "SELECT s.*, v.ship_type_raw, v.n_declared_types, v.transponder "
            "FROM segments s JOIN vessels v ON v.mmsi = s.vessel_key "
            "ORDER BY s.vessel_key, s.trip_no, s.win_no"
        ).df()
    finally:
        con.close()
        db_path.unlink(missing_ok=True)

    vessels = vessels.rename(columns={"mmsi": "vessel_key"})
    vessels["label"] = vessels["ship_type_raw"].map(class_map.map)
    vessels.insert(0, "day", day)
    segments["label"] = segments["ship_type_raw"].map(class_map.map)
    segments.insert(0, "day", day)
    missing = [f for f in FEATURES if f not in segments.columns]
    if missing:
        raise RuntimeError(f"SQL did not produce features: {missing}")

    log.insert(0, "day", day)
    seg_log.insert(0, "day", day)
    segments.to_parquet(paths.processed / f"segments_{day}.parquet", index=False)
    vessels.to_parquet(paths.processed / f"vessels_{day}.parquet", index=False)
    log.to_csv(paths.processed / f"cleaning_log_{day}.csv", index=False)
    seg_log.to_csv(paths.processed / f"segment_filter_log_{day}.csv", index=False)
    return {
        "day": day,
        "rows_raw": int(log.loc[log["step"] == 0, "rows_before"].iloc[0]),
        "rows_clean": int(log["rows_after"].iloc[-1]),
        "vessels": int(len(vessels)),
        "segments": int(len(segments)),
        "seconds": round(time.time() - t0, 1),
    }


def load_segments(paths: Paths, day: str) -> pd.DataFrame:
    return pd.read_parquet(paths.processed / f"segments_{day}.parquet")


def load_vessels(paths: Paths, day: str) -> pd.DataFrame:
    return pd.read_parquet(paths.processed / f"vessels_{day}.parquet")
