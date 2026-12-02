"""The feature contract: which columns are model inputs, in which group, and which are not.

Every model input is a movement feature computed in ``sql/02_segments.sql``. Identity and
declared static fields are never inputs; ``assert_allowed`` enforces that at every fit.
"""

from __future__ import annotations

from collections.abc import Iterable

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "kinematic": (
        "sog_mean", "sog_median", "sog_std", "sog_p10", "sog_p90", "sog_max",
        "moving_sog_mean", "moving_sog_std", "frac_slow", "frac_fast",
        "acc_abs_mean", "acc_abs_p90",
        "turn_abs_mean", "turn_abs_p90", "frac_turn_gt30", "cog_circ_var",
    ),
    "shape": ("duration_h", "path_km", "net_km", "straightness", "bbox_diag_km", "gyration_km"),
    "stops": ("frac_stopped", "n_stops", "longest_stop_min"),
    "spatial": ("lat_mean", "lon_mean", "lat_start", "lon_start", "lat_end", "lon_end"),
    "temporal": ("hour_sin", "hour_cos", "frac_dark_hours"),
}  # fmt: skip

FEATURES: tuple[str, ...] = tuple(f for group in FEATURE_GROUPS.values() for f in group)

# Columns of the segment table that are bookkeeping, never model inputs.
META_COLUMNS: tuple[str, ...] = (
    "day", "vessel_key", "trip_no", "win_no", "t_start", "t_end", "n_points",
    "n_moving_points", "ship_type_raw", "n_declared_types", "transponder", "label",
)  # fmt: skip

# Substrings that must never appear in a feature name: identity, declared static data,
# crew-entered status, the label itself, and report counts (which reveal the transponder class).
FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "mmsi", "vessel_key", "imo", "name", "callsign", "length", "width", "draught", "draft",
    "cargo", "destination", "eta", "ship_type", "label", "class", "transponder", "mobile",
    "nav_status", "heading", "rot", "n_points", "n_reports", "dim_",
)  # fmt: skip


def assert_allowed(columns: Iterable[str]) -> None:
    """Raise if any column is not a declared movement feature."""
    cols = list(columns)
    unknown = [c for c in cols if c not in FEATURES]
    if unknown:
        raise ValueError(f"not declared movement features: {unknown}")
    for c in cols:
        low = c.lower()
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in low:
                raise ValueError(f"feature {c!r} contains forbidden term {bad!r}")


def features_without(groups: Iterable[str]) -> list[str]:
    drop = set(groups)
    return [f for g, fs in FEATURE_GROUPS.items() if g not in drop for f in fs]


def features_of(groups: Iterable[str]) -> list[str]:
    keep = set(groups)
    return [f for g, fs in FEATURE_GROUPS.items() if g in keep for f in fs]
