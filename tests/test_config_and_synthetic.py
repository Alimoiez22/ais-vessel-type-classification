"""Class mapping, synthetic generator and a small end-to-end run of the data stages."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from aisvtc.config import ROOT, Paths, load_class_map, load_params
from aisvtc.prepare import load_segments, load_vessels, prepare_day
from aisvtc.synthetic import HEADER, generate_day

FIXTURE = ROOT / "tests" / "fixtures" / "synthetic_sample.csv"


def test_class_map_is_consistent():
    cm = load_class_map()
    assert len(cm.classes) == 7
    assert cm.map("Cargo") == "cargo"
    assert cm.map("Sailing") == "pleasure_sailing"
    assert cm.map("Other") is None and cm.map("Undefined") is None and cm.map(None) is None
    assert cm.map("A type that does not exist") is None
    assert not set(cm.dropped) & set(cm.raw_to_class)


def test_class_map_rejects_a_type_mapped_twice(tmp_path: Path):
    bad = {"classes": {"a": ["Cargo"], "b": ["Cargo"]}, "dropped": []}
    f = tmp_path / "classes.yaml"
    f.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        load_class_map(f)


def test_demo_and_real_params_have_the_same_keys():
    real, demo = load_params(), load_params(ROOT / "config" / "demo_params.yaml")
    assert set(real) == set(demo)
    assert real["cleaning"] == demo["cleaning"] and real["segments"] == demo["segments"]
    assert abs(sum(real["split"].values()) - 1) < 1e-9


def test_committed_fixture_has_the_dma_layout():
    df = pd.read_csv(FIXTURE, dtype=str)
    assert tuple(df.columns) == HEADER
    assert len(HEADER) == 26
    assert (df["Name"].dropna() == "SYNTHETIC").all()  # nothing real in the repository


def test_generator_is_deterministic(tmp_path: Path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    generate_day(a, "2001-01-01", 0, seed=1, vessels_per_class=2)
    generate_day(b, "2001-01-01", 0, seed=1, vessels_per_class=2)
    assert a.read_bytes() == b.read_bytes()


def test_prepare_day_on_synthetic_data(tmp_path: Path):
    raw = tmp_path / "raw"
    csv = raw / "aisdk-2001-01-01.csv"
    n_rows = generate_day(csv, "2001-01-01", 0, seed=1, vessels_per_class=3)
    paths = Paths(raw, tmp_path / "interim", tmp_path / "processed", tmp_path / "results",
                  tmp_path / "figures")  # fmt: skip
    summary = prepare_day("2001-01-01", csv, load_params(), load_class_map(), paths)
    assert summary["rows_raw"] == n_rows
    ves, seg = load_vessels(paths, "2001-01-01"), load_segments(paths, "2001-01-01")
    # 7 classes x 3 vessels + 4 unlabelled; base station, bad MMSI and bad positions are gone
    assert len(ves) == 25
    assert ves["label"].notna().sum() == 21
    assert set(seg["label"].dropna()) == set(load_class_map().classes)
    assert seg["vessel_key"].isin(ves["vessel_key"]).all()
    log = pd.read_csv(paths.processed / "cleaning_log_2001-01-01.csv").set_index("rule")
    assert log.loc["non_vessel_transmitter", "rows_removed"] == 50
    assert log.loc["invalid_ship_mmsi", "rows_removed"] == 50
    assert log.loc["outside_study_area", "rows_removed"] == 50
    assert log.loc["exact_duplicates", "rows_removed"] > 0
