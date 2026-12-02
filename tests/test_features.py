"""Feature definitions checked against hand-computed values on scripted tracks."""

from __future__ import annotations

from datetime import timedelta

import pytest
from conftest import DAY, track

from aisvtc.features import FEATURES

NM_KM = 1.852


def _one(tables):
    seg = tables["segments"]
    assert len(seg) == 1
    return seg.iloc[0]


def test_straight_track_at_constant_speed(run_pipeline):
    # 61 reports, one per minute, 12 kn due north: one hour, 12 nautical miles.
    s = _one(run_pipeline(track(219000001, [(61, 12.0, 0.0)])))
    assert s["n_points"] == 61
    assert s["duration_h"] == pytest.approx(1.0)
    assert s["sog_mean"] == pytest.approx(12.0)
    assert s["sog_median"] == pytest.approx(12.0)
    assert s["sog_std"] == pytest.approx(0.0, abs=1e-9)
    assert s["sog_max"] == pytest.approx(12.0)
    assert s["path_km"] == pytest.approx(12 * NM_KM, rel=2e-3)
    assert s["net_km"] == pytest.approx(12 * NM_KM, rel=2e-3)
    assert s["straightness"] == pytest.approx(1.0, abs=1e-6)
    assert s["frac_stopped"] == 0.0
    assert s["n_stops"] == 0
    assert s["longest_stop_min"] == 0
    assert s["turn_abs_mean"] == pytest.approx(0.0, abs=1e-9)
    assert s["cog_circ_var"] == pytest.approx(0.0, abs=1e-9)
    assert s["acc_abs_mean"] == pytest.approx(0.0, abs=1e-9)
    assert s["frac_fast"] == 0.0 and s["frac_slow"] == 0.0
    assert s["lat_start"] == pytest.approx(55.0)
    assert s["lat_end"] == pytest.approx(55.2, abs=1e-4)  # 12 nm = 12 minutes of latitude
    assert s["lon_mean"] == pytest.approx(10.0)
    assert s["frac_dark_hours"] == 1.0  # 00:00 to 01:00
    # the middle of the segment is 00:30 -> angle 2*pi*0.5/24
    assert s["hour_sin"] == pytest.approx(0.130526, abs=1e-5)
    assert s["hour_cos"] == pytest.approx(0.991445, abs=1e-5)


def test_out_stop_and_back(run_pipeline):
    # 20 min east at 10 kn, 21 reports stopped, 20 min back west at 10 kn.
    s = _one(run_pipeline(track(219000001, [(20, 10.0, 90.0), (21, 0.0, 90.0), (20, 10.0, 270.0)])))
    assert s["n_points"] == 61
    assert s["frac_stopped"] == pytest.approx(21 / 61)
    assert s["n_stops"] == 1
    assert s["longest_stop_min"] == pytest.approx(20.0)
    assert s["moving_sog_mean"] == pytest.approx(10.0)
    assert s["sog_mean"] == pytest.approx(400 / 61)
    assert s["sog_median"] == pytest.approx(10.0)
    assert s["sog_p10"] == pytest.approx(0.0)
    # A report moves the vessel for the following minute. 20 steps out, then the last
    # stopped report does not move, so only 19 steps back: 39 steps of 1/6 nm.
    assert s["path_km"] == pytest.approx(39 / 6 * NM_KM, rel=2e-3)
    assert s["net_km"] == pytest.approx(1 / 6 * NM_KM, rel=2e-3)
    assert s["straightness"] == pytest.approx(1 / 39, rel=2e-3)
    # half of the moving reports head east, half west: no mean direction
    assert s["cog_circ_var"] == pytest.approx(1.0, abs=1e-9)
    # speed changes twice by 10 kn within one minute, 60 steps in total
    assert s["acc_abs_mean"] == pytest.approx(20 / 60)


def test_turn_rate_wraps_around_north(run_pipeline):
    # course alternates between 350 and 10 degrees: every step turns 20 degrees, not 340
    legs = [(1, 8.0, 350.0), (1, 8.0, 10.0)] * 16
    s = _one(run_pipeline(track(219000001, legs)))
    assert s["turn_abs_mean"] == pytest.approx(20.0)
    assert s["turn_abs_p90"] == pytest.approx(20.0)
    assert s["frac_turn_gt30"] == 0.0


def test_downsampling_to_one_report_per_minute(run_pipeline):
    # a report every 10 seconds for 40 minutes -> 40 points, not 240
    tables = run_pipeline(track(219000001, [(240, 9.0, 45.0)], interval_s=10))
    assert len(tables["pts"]) == 40
    assert _one(tables)["n_points"] == 40


def test_gap_starts_a_new_trip(run_pipeline):
    rows = track(219000001, [(40, 9.0, 0.0)])
    rows += track(219000001, [(40, 9.0, 0.0)], start=DAY + timedelta(minutes=40 + 45), lat=55.3)
    seg = run_pipeline(rows)["segments"].sort_values("t_start")
    assert seg["trip_no"].tolist() == [1, 2]
    assert seg["n_points"].tolist() == [40, 40]


def test_short_gap_does_not_split(run_pipeline):
    rows = track(219000001, [(40, 9.0, 0.0)])
    rows += track(219000001, [(40, 9.0, 0.0)], start=DAY + timedelta(minutes=40 + 20), lat=55.3)
    seg = run_pipeline(rows)["segments"]
    assert len(seg) == 1 and seg["n_points"].iloc[0] == 80


def test_long_trip_is_cut_into_three_hour_windows(run_pipeline):
    seg = run_pipeline(track(219000001, [(7 * 60, 6.0, 90.0)]))["segments"].sort_values("win_no")
    assert seg["win_no"].tolist() == [0, 1, 2]
    assert seg["n_points"].tolist() == [180, 180, 60]


def test_vessel_that_never_moves_gives_no_segment(run_pipeline):
    tables = run_pipeline(track(219000001, [(120, 0.0, 0.0)]))
    assert len(tables["segments"]) == 0
    log = tables["segment_filter_log"].iloc[0]
    assert log["segments_all"] == 1 and log["segments_long_enough"] == 1
    assert log["segments_kept"] == 0


def test_too_short_segment_is_dropped(run_pipeline):
    assert len(run_pipeline(track(219000001, [(15, 10.0, 0.0)]))["segments"]) == 0


def test_missing_speed_falls_back_to_position_speed(run_pipeline):
    rows = track(219000001, [(40, 12.0, 0.0)])
    for r in rows:
        r[7] = ""  # blank SOG; positions still move at 12 kn
    s = _one(run_pipeline(rows))
    assert s["sog_median"] == pytest.approx(12.0, rel=2e-3)


def test_impossible_reported_speed_is_ignored(run_pipeline):
    rows = track(219000001, [(40, 12.0, 0.0)])
    rows[5][7] = "102.2"  # the AIS "speed 102.2 kn or more" code
    s = _one(run_pipeline(rows))
    assert s["sog_max"] < 13.0


def test_sql_produces_exactly_the_declared_features(run_pipeline):
    seg = run_pipeline(track(219000001, [(61, 12.0, 0.0)]))["segments"]
    assert set(FEATURES) <= set(seg.columns)
    extra = set(seg.columns) - set(FEATURES)
    assert extra == {"vessel_key", "trip_no", "win_no", "t_start", "t_end", "n_points",
                     "n_moving_points"}  # fmt: skip
