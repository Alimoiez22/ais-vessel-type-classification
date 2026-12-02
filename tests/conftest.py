"""Shared test helpers: tiny hand-made AIS files with known answers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from aisvtc.config import load_params
from aisvtc.prepare import connect, run_sql_pipeline
from aisvtc.synthetic import format_row, step, write_csv

DAY = datetime(2001, 1, 1)


def track(
    mmsi: int,
    legs: Sequence[tuple[int, float, float]],
    start: datetime = DAY,
    lat: float = 55.0,
    lon: float = 10.0,
    interval_s: int = 60,
    ship_type: str = "Cargo",
    mobile: str = "Class A",
) -> list[list[str]]:
    """Reports of one vessel. ``legs`` are (number of reports, speed kn, course deg).
    The position after each report moves exactly as speed and course say."""
    rows, t = [], start
    for n, sog, cog in legs:
        for _ in range(n):
            rows.append(format_row(t, mmsi, lat, lon, sog, cog, ship_type, mobile))
            lat, lon = step(lat, lon, sog, cog, interval_s)
            t += timedelta(seconds=interval_s)
    return rows


@pytest.fixture
def params() -> dict[str, Any]:
    return load_params()


@pytest.fixture
def run_pipeline(tmp_path: Path, params: dict[str, Any]) -> Callable[..., dict[str, pd.DataFrame]]:
    """Write rows to a CSV, run the real SQL files, return the resulting tables."""

    def _run(rows: list[list[str]], **segment_overrides: Any) -> dict[str, pd.DataFrame]:
        csv = tmp_path / "aisdk-2001-01-01.csv"
        write_csv(csv, rows)
        p = {**params, "segments": {**params["segments"], **segment_overrides}}
        con = connect(None)
        try:
            run_sql_pipeline(con, csv, p)
            return {
                name: con.execute(f"SELECT * FROM {name}").df()
                for name in ("cleaning_log", "clean", "vessels", "pts", "segments",
                             "segment_filter_log")
            }  # fmt: skip
        finally:
            con.close()

    return _run
