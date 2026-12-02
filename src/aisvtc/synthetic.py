"""Synthetic AIS data in the DMA CSV layout, for tests and for ``make demo``.

Nothing here is real. Vessels of each class follow a simple scripted behaviour so that the
whole pipeline can run without the real files. Results on this data say nothing about
real ships.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

HEADER: tuple[str, ...] = (
    "# Timestamp", "Type of mobile", "MMSI", "Latitude", "Longitude", "Navigational status",
    "ROT", "SOG", "COG", "Heading", "IMO", "Callsign", "Name", "Ship type", "Cargo type",
    "Width", "Length", "Type of position fixing device", "Draught", "Destination", "ETA",
    "Data source type", "A", "B", "C", "D",
)  # fmt: skip

# class -> (declared DMA ship type, transponder class)
SYNTH_CLASSES: dict[str, tuple[str, str]] = {
    "cargo": ("Cargo", "Class A"),
    "tanker": ("Tanker", "Class A"),
    "passenger": ("Passenger", "Class A"),
    "fishing": ("Fishing", "Class A"),
    "tug_towing": ("Tug", "Class A"),
    "pleasure_sailing": ("Sailing", "Class B"),
    "service": ("Pilot", "Class A"),
    "unlabelled": ("Undefined", "Class A"),
}

Row = tuple[datetime, int, float, float, float | None, float | None, str, str]


def format_row(
    ts: datetime,
    mmsi: int,
    lat: float,
    lon: float,
    sog: float | None,
    cog: float | None,
    ship_type: str = "Cargo",
    mobile: str = "Class A",
    name: str = "",
) -> list[str]:
    """One CSV line in the DMA layout. Fields not needed by the study get placeholders."""
    return [
        ts.strftime("%d/%m/%Y %H:%M:%S"), mobile, str(mmsi), f"{lat:.6f}", f"{lon:.6f}",
        "Under way using engine", "", "" if sog is None else f"{sog:.1f}",
        "" if cog is None else f"{cog:.1f}", "", "Unknown", "Unknown", name, ship_type, "",
        "", "", "GPS", "", "Unknown", "", "AIS", "", "", "", "",
    ]  # fmt: skip


def write_csv(path: Path, rows: Iterable[Sequence[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)


def step(lat: float, lon: float, sog_kn: float, cog_deg: float, dt_s: float) -> tuple[float, float]:
    """Move a point: one nautical mile is one minute of latitude."""
    d_nm = sog_kn * dt_s / 3600.0
    dlat = d_nm * math.cos(math.radians(cog_deg)) / 60.0
    dlon = d_nm * math.sin(math.radians(cog_deg)) / (60.0 * math.cos(math.radians(lat)))
    return lat + dlat, lon + dlon


def _plan(cls: str, rng: np.random.Generator) -> tuple[float, list[tuple[float, float, float]]]:
    """Start hour and a list of (minutes, speed kn, course deg) legs for one vessel-day."""
    c0 = float(rng.uniform(0, 360))
    legs: list[tuple[float, float, float]] = []
    if cls in ("cargo", "tanker", "unlabelled"):
        v = float(rng.uniform(11, 14.5) if cls != "tanker" else rng.uniform(9, 12))
        return float(rng.uniform(0, 14)), [(360.0, v, c0)]
    if cls == "passenger":
        v = float(rng.uniform(15, 20))
        for k in range(8):
            legs += [(40.0, v, c0 + 180.0 * (k % 2)), (15.0, 0.0, c0)]
        return float(rng.uniform(4, 8)), legs
    if cls == "fishing":
        legs.append((30.0, 8.0, c0))
        legs += [(10.0, float(rng.uniform(2.5, 4)), float(rng.uniform(0, 360))) for _ in range(24)]
        legs.append((30.0, 8.0, c0 + 180.0))
        return float(rng.uniform(2, 10)), legs
    if cls == "tug_towing":
        for _ in range(8):
            legs += [
                (float(rng.uniform(20, 40)), 0.0, c0),
                (float(rng.uniform(10, 20)), float(rng.uniform(4, 7)), float(rng.uniform(0, 360))),
            ]
        return float(rng.uniform(4, 10)), legs
    if cls == "pleasure_sailing":
        v = float(rng.uniform(4, 6.5))
        legs = [(10.0, v, c0 + (45.0 if k % 2 else -45.0)) for k in range(30)]
        return float(rng.uniform(8, 11)), legs
    if cls == "service":
        v = float(rng.uniform(18, 25))
        for _ in range(3):
            legs += [(20.0, v, c0), (5.0, 0.0, c0), (20.0, v, c0 + 180.0), (60.0, 0.0, c0)]
        return float(rng.uniform(1, 12)), legs
    raise ValueError(cls)


def vessel_day_rows(
    cls: str, mmsi: int, day: datetime, seed: int, interval_s: int = 30
) -> list[list[str]]:
    """All reports of one synthetic vessel on one day."""
    ship_type, mobile = SYNTH_CLASSES[cls]
    rng = np.random.default_rng([seed, mmsi, day.toordinal()])
    start_h, legs = _plan(cls, rng)
    lat, lon = float(rng.uniform(54.5, 57.5)), float(rng.uniform(4.0, 15.0))
    t = day + timedelta(hours=start_h)
    end_of_day = day + timedelta(days=1)
    rows: list[list[str]] = []
    for minutes, v, c in legs:
        for _ in range(int(minutes * 60 / interval_s)):
            if t >= end_of_day:
                return rows
            sog = max(0.0, v + float(rng.normal(0, 0.15))) if v > 0 else 0.0
            cog = (c + float(rng.normal(0, 2.0))) % 360.0
            rows.append(format_row(t, mmsi, lat, lon, sog, cog, ship_type, mobile, "SYNTHETIC"))
            lat, lon = step(lat, lon, sog, cog, interval_s)
            lat = min(max(lat, 53.2), 58.8)
            lon = min(max(lon, 2.2), 16.8)
            t += timedelta(seconds=interval_s)
    return rows


def generate_day(
    path: Path, day: str, day_index: int, seed: int, vessels_per_class: int = 16
) -> int:
    """Write one synthetic daily file. Consecutive days share most vessels but not all."""
    d = datetime.strptime(day, "%Y-%m-%d")
    rows: list[list[str]] = []
    for ci, cls in enumerate(SYNTH_CLASSES):
        n = vessels_per_class if cls != "unlabelled" else 4
        for i in range(day_index * 5, day_index * 5 + n):
            rows += vessel_day_rows(cls, 219100000 + ci * 1000 + i, d, seed)
    # Rows that the cleaning rules must remove.
    rng = np.random.default_rng([seed, day_index])
    dup_idx = rng.choice(len(rows), size=len(rows) // 20, replace=False)
    rows += [rows[i] for i in dup_idx]
    for k in range(50):
        ts = d + timedelta(minutes=10 * k)
        rows.append(format_row(ts, 2190001, 55.5, 10.5, None, None, "Undefined", "Base Station"))
        rows.append(format_row(ts, 111111111, 55.0, 10.0, 5.0, 90.0, "Cargo"))
        rows.append(format_row(ts, 219199999, 91.0, 181.0, 5.0, 90.0, "Cargo"))
    write_csv(path, rows)
    return len(rows)
