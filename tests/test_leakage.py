"""Guards against leakage: forbidden inputs, vessel overlap between splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aisvtc.config import SQL_DIR, load_class_map
from aisvtc.features import (
    FEATURE_GROUPS,
    FEATURES,
    FORBIDDEN_SUBSTRINGS,
    META_COLUMNS,
    assert_allowed,
    features_of,
    features_without,
)
from aisvtc.models import MODELS, make_model
from aisvtc.splits import assert_group_disjoint, split_vessels


def test_no_feature_name_contains_a_forbidden_term():
    for f in FEATURES:
        for bad in FORBIDDEN_SUBSTRINGS:
            assert bad not in f.lower(), (f, bad)


def test_features_and_meta_columns_do_not_overlap():
    assert not set(FEATURES) & set(META_COLUMNS)
    assert len(set(FEATURES)) == len(FEATURES)


@pytest.mark.parametrize(
    "column",
    ["vessel_key", "mmsi", "label", "ship_type_raw", "transponder", "n_points", "length_m",
     "draught", "name", "callsign", "imo", "destination", "cargo_type", "nav_status"],
)  # fmt: skip
def test_forbidden_columns_are_rejected(column):
    with pytest.raises(ValueError):
        assert_allowed([*FEATURES, column])


def test_declared_features_are_accepted():
    assert_allowed(FEATURES)


def test_models_refuse_to_fit_on_identity_columns():
    from aisvtc.experiment import fit_model

    X = pd.DataFrame(np.random.default_rng(0).normal(size=(30, len(FEATURES))), columns=FEATURES)
    X["vessel_key"] = np.arange(30)
    y = np.arange(30) % 3
    with pytest.raises(ValueError):
        fit_model("logreg", {"C": 1.0}, X, y, 3, {"seed": 1, "n_jobs": 1})


def test_sql_keeps_no_static_or_identity_column_after_the_typed_copy():
    """Only the row hash of step 0 may read name, IMO, dimensions and so on."""
    clean_sql = (SQL_DIR / "01_clean.sql").read_text(encoding="utf-8")
    after_hash = clean_sql.split("AS row_hash", 1)[1]
    seg_sql = (SQL_DIR / "02_segments.sql").read_text(encoding="utf-8")
    for col in ('"Name"', '"IMO"', '"Callsign"', '"Length"', '"Width"', '"Draught"',
                '"Destination"', '"Cargo type"', '"Navigational status"', '"Heading"', '"ROT"',
                '"A"', '"B"', '"C"', '"D"', '"ETA"'):  # fmt: skip
        assert col not in after_hash, col
        assert col not in seg_sql, col


def test_segment_table_has_no_identity_or_static_column(run_pipeline):
    from conftest import track

    seg = run_pipeline(track(219000001, [(61, 12.0, 0.0)]))["segments"]
    for c in seg.columns:
        if c == "vessel_key":  # the grouping key; never a model input (tests above)
            continue
        for bad in ("name", "imo", "callsign", "length", "width", "draught", "destination",
                    "cargo", "ship_type", "nav_status"):  # fmt: skip
            assert bad not in c.lower(), c


def test_feature_groups_partition_the_features():
    assert sorted(f for g in FEATURE_GROUPS.values() for f in g) == sorted(FEATURES)
    for g in FEATURE_GROUPS:
        assert sorted(features_of([g]) + features_without([g])) == sorted(FEATURES)


def _vessels(n_per_class: int = 30) -> pd.DataFrame:
    classes = load_class_map().classes
    rows = [{"vessel_key": 219000000 + i, "label": c}
            for i, c in enumerate(np.repeat(classes, n_per_class))]  # fmt: skip
    return pd.DataFrame(rows)


def test_split_is_disjoint_complete_and_stratified():
    v = _vessels()
    s = split_vessels(v, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=7)
    assert len(s) == len(v) and s["vessel_key"].is_unique
    parts = [s.loc[s["split"] == name, "vessel_key"].to_numpy() for name in ("train", "val", "test")]
    assert_group_disjoint(*parts)
    counts = s.groupby(["label", "split"]).size().unstack()
    assert (counts["train"] == 18).all() and (counts["val"] == 6).all()
    assert (counts["test"] == 6).all()


def test_split_is_reproducible_and_independent_of_row_order():
    v = _vessels()
    a = split_vessels(v, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=7)
    b = split_vessels(v.sample(frac=1, random_state=3), {"train": 0.6, "val": 0.2, "test": 0.2}, 7)
    pd.testing.assert_frame_equal(a, b)
    c = split_vessels(v, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=8)
    assert not a["split"].equals(c["split"])


def test_split_rejects_duplicates_and_unlabelled():
    v = _vessels()
    with pytest.raises(ValueError):
        split_vessels(pd.concat([v, v.iloc[:1]]), {"train": 0.6, "val": 0.2, "test": 0.2}, 1)
    v.loc[0, "label"] = None
    with pytest.raises(ValueError):
        split_vessels(v, {"train": 0.6, "val": 0.2, "test": 0.2}, 1)


def test_group_disjoint_check_catches_overlap():
    with pytest.raises(AssertionError):
        assert_group_disjoint(np.array([1, 2, 3]), np.array([3, 4]))


def test_grouped_cv_never_puts_a_vessel_on_both_sides():
    from aisvtc.experiment import oof_predictions

    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(40), 5)  # 40 vessels with 5 segments each
    y = np.repeat(np.arange(40) % 4, 5)
    X = pd.DataFrame(rng.normal(size=(200, len(FEATURES))), columns=FEATURES)
    params = {"cv_folds": 4, "seed": 1, "n_jobs": 1}
    # oof_predictions asserts disjoint groups in every fold when grouped=True
    pred, fold_of, share = oof_predictions("logreg", {"C": 1.0}, X, y, groups, 4, params, True, 1)
    assert share == 0.0 and (pred >= 0).all()
    for g in np.unique(groups):
        assert len(set(fold_of[groups == g])) == 1
    _, _, share_random = oof_predictions("logreg", {"C": 1.0}, X, y, groups, 4, params, False, 1)
    assert share_random > 0.9  # a random split leaves almost every vessel on both sides


def test_vessel_identity_leak_shows_up_as_a_gap():
    """If segments of a vessel are near copies, a random split looks better than a grouped one.
    This is the effect RQ2 measures; the test checks that the tooling can see it."""
    from aisvtc import metrics as M
    from aisvtc.experiment import oof_predictions

    rng = np.random.default_rng(1)
    n_vessels, per = 60, 6
    groups = np.repeat(np.arange(n_vessels), per)
    y = np.repeat(rng.integers(0, 3, n_vessels), per)  # label unrelated to the features
    centres = rng.normal(size=(n_vessels, len(FEATURES)))
    X = pd.DataFrame(np.repeat(centres, per, axis=0) + rng.normal(scale=0.05, size=(n_vessels * per, len(FEATURES))),
                     columns=FEATURES)  # fmt: skip
    params = {"cv_folds": 5, "seed": 1, "n_jobs": 1}
    hp = {"max_features": "sqrt", "min_samples_leaf": 1, "class_weight": None}
    f1 = {}
    for grouped in (False, True):
        pred, _, _ = oof_predictions("random_forest", hp, X, y, groups, 3, params, grouped, 1)
        f1[grouped] = float(M.macro_f1(M.confusion(y, pred, 3)))
    assert f1[False] > 0.9
    assert f1[True] < 0.6


def test_every_model_builds():
    for name in ("majority", "stratified_random", "speed_rule", *MODELS):
        assert make_model(name, None, 7, 1) is not None
