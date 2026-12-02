"""Each cleaning rule removes exactly the rows it should, on a file with known answers."""

from __future__ import annotations

from datetime import timedelta

import pandas as pd
from conftest import DAY, track

from aisvtc.synthetic import format_row


def _removed(tables, rule: str) -> int:
    log = tables["cleaning_log"].set_index("rule")
    return int(log.loc[rule, "rows_removed"])


def test_each_rule_counts(run_pipeline):
    good = track(219000001, [(30, 10.0, 0.0)])  # 30 valid reports
    rows = list(good)
    rows += good[:4]  # 4 exact duplicates
    rows += [format_row(DAY, 2190001, 55.5, 10.5, None, None, "Undefined", "Base Station")] * 1
    rows += [format_row(DAY + timedelta(minutes=k), 992190001, 55.5, 10.5, None, None,
                        "Undefined", "AtoN") for k in range(2)]  # fmt: skip
    rows += [format_row(DAY + timedelta(minutes=k), 111111111, 55.0, 10.0, 5.0, 0.0)
             for k in range(3)]  # 3 invalid MMSI (first digit 1)  # fmt: skip
    rows += [format_row(DAY + timedelta(minutes=k), 219000002, 91.0, 181.0, 5.0, 0.0)
             for k in range(5)]  # 5 "position not available"  # fmt: skip
    rows += [format_row(DAY, 219000003, 60.5, 10.0, 5.0, 0.0)]  # 1 north of the area
    # same vessel and second as the first good report, different speed -> rule 5 removes it
    rows += [format_row(DAY, 219000001, 55.0, 10.0, 9.9, 0.0)]
    tables = run_pipeline(rows)
    assert _removed(tables, "exact_duplicates") == 4
    assert _removed(tables, "non_vessel_transmitter") == 3
    assert _removed(tables, "invalid_ship_mmsi") == 3
    assert _removed(tables, "outside_study_area") == 6
    assert _removed(tables, "same_ship_same_second") == 1
    assert _removed(tables, "position_jumps") == 0
    assert len(tables["clean"]) == 30
    log = tables["cleaning_log"].sort_values("step")
    assert (log["rows_before"] - log["rows_removed"] == log["rows_after"]).all()
    assert (log["rows_after"].iloc[:-1].to_numpy() == log["rows_before"].iloc[1:].to_numpy()).all()


def test_same_second_keeps_first_line(run_pipeline):
    rows = [format_row(DAY, 219000001, 55.0, 10.0, 7.0, 0.0),
            format_row(DAY, 219000001, 55.0, 10.0, 3.0, 0.0)]  # fmt: skip
    clean = run_pipeline(rows)["clean"]
    assert clean["sog"].tolist() == [7.0]


def test_isolated_jump_removed_neighbours_kept(run_pipeline):
    rows = track(219000001, [(20, 10.0, 0.0)])
    # replace report 10 by a position about 111 km away: in and out speeds are far above 60 kn
    bad = format_row(DAY + timedelta(minutes=10), 219000001, 56.0, 10.0, 10.0, 0.0)
    rows[10] = bad
    tables = run_pipeline(rows)
    assert _removed(tables, "position_jumps") == 1
    assert len(tables["clean"]) == 19
    assert tables["clean"]["lat"].max() < 55.1


def test_sustained_offset_is_not_removed(run_pipeline):
    """Documented limit of rule 6: a jump that stays is kept (only one impossible speed)."""
    rows = track(219000001, [(10, 10.0, 0.0)])
    rows += track(219000001, [(10, 10.0, 0.0)], start=DAY + timedelta(minutes=10), lat=56.5)
    tables = run_pipeline(rows)
    assert _removed(tables, "position_jumps") == 0


def test_placeholder_ship_type_becomes_missing(run_pipeline):
    rows = track(219000001, [(5, 10.0, 0.0)], ship_type="Undefined")
    rows += track(219000002, [(5, 10.0, 0.0)], ship_type="Tanker")
    ves = run_pipeline(rows)["vessels"].set_index("mmsi")
    assert pd.isna(ves.loc[219000001, "ship_type_raw"])
    assert ves.loc[219000001, "n_declared_types"] == 0
    assert ves.loc[219000002, "ship_type_raw"] == "Tanker"


def test_declared_type_is_most_frequent(run_pipeline):
    rows = track(219000001, [(3, 10.0, 0.0)], ship_type="Cargo")
    rows += track(219000001, [(7, 10.0, 0.0)], start=DAY + timedelta(minutes=3), ship_type="Tug")
    ves = run_pipeline(rows)["vessels"].set_index("mmsi")
    assert ves.loc[219000001, "ship_type_raw"] == "Tug"
    assert ves.loc[219000001, "n_declared_types"] == 2
