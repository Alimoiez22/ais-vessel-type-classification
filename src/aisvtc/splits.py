"""Vessel-level splits. A vessel is in exactly one of train, validation and test."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def split_vessels(vessels: pd.DataFrame, fractions: dict[str, float], seed: int) -> pd.DataFrame:
    """Assign each labelled vessel to train/val/test, stratified by class.

    ``vessels`` has one row per vessel with columns ``vessel_key`` and ``label``.
    Returns the same rows (sorted by key) with a ``split`` column.
    """
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError("split fractions must sum to 1")
    v = vessels[["vessel_key", "label"]].sort_values("vessel_key").reset_index(drop=True)
    if v["vessel_key"].duplicated().any():
        raise ValueError("one row per vessel expected")
    if v["label"].isna().any():
        raise ValueError("only labelled vessels can be split")
    rest, test = train_test_split(
        v, test_size=fractions["test"], stratify=v["label"], random_state=seed
    )
    val_share = fractions["val"] / (fractions["train"] + fractions["val"])
    train, val = train_test_split(
        rest, test_size=val_share, stratify=rest["label"], random_state=seed + 1
    )
    out = pd.concat(
        [train.assign(split="train"), val.assign(split="val"), test.assign(split="test")]
    )
    result: pd.DataFrame = out.sort_values("vessel_key").reset_index(drop=True)
    return result


def assert_group_disjoint(*group_arrays: np.ndarray) -> None:
    """Raise if any group (vessel) appears in more than one of the given arrays."""
    seen: set[object] = set()
    for arr in group_arrays:
        cur = set(np.unique(arr).tolist())
        both = seen & cur
        if both:
            raise AssertionError(f"{len(both)} vessels appear in more than one split")
        seen |= cur
