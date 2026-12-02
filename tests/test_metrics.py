"""Metric code checked against scikit-learn and against hand-computed cases."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)

from aisvtc import metrics as M
from aisvtc.calibration import apply_temperature, fit_temperature


def _random_case(seed: int = 0, n: int = 400, k: int = 5):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    pred = np.where(rng.random(n) < 0.6, y, rng.integers(0, k, n))
    groups = rng.integers(0, 60, n)
    return y, pred, groups, k


def test_confusion_orientation():
    cm = M.confusion(np.array([0, 0, 1]), np.array([0, 1, 1]), 2)
    assert cm.tolist() == [[1, 1], [0, 1]]  # rows: declared, columns: predicted


def test_macro_f1_and_balanced_accuracy_match_sklearn():
    y, pred, _, k = _random_case()
    cm = M.confusion(y, pred, k)
    assert float(M.macro_f1(cm)) == pytest.approx(f1_score(y, pred, average="macro"))
    assert float(M.balanced_accuracy(cm)) == pytest.approx(balanced_accuracy_score(y, pred))
    assert float(M.accuracy(cm)) == pytest.approx((y == pred).mean())
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(k), zero_division=0)
    mp, mr, mf, ms = M.per_class(cm)
    np.testing.assert_allclose(mp, p)
    np.testing.assert_allclose(mr, r)
    np.testing.assert_allclose(mf, f)
    np.testing.assert_allclose(ms, s)


def test_macro_f1_hand_case():
    # class 0: tp 2, fp 1, fn 0 -> F1 0.8; class 1: tp 1, fp 0, fn 1 -> F1 2/3
    cm = np.array([[2, 0], [1, 1]])
    assert float(M.macro_f1(cm)) == pytest.approx((0.8 + 2 / 3) / 2)


def test_classes_without_true_samples_are_left_out_of_the_mean():
    cm = np.array([[3, 1, 0], [0, 4, 0], [0, 0, 0]])  # class 2 has no true sample
    f1 = M.per_class(cm)[2]
    assert float(M.macro_f1(cm)) == pytest.approx((f1[0] + f1[1]) / 2)


def test_group_confusions_sum_to_the_total():
    y, pred, groups, k = _random_case()
    gc = M.group_confusions(y, pred, groups, k)
    assert gc.shape[0] == len(np.unique(groups))
    np.testing.assert_array_equal(gc.sum(axis=0), M.confusion(y, pred, k))


def test_bootstrap_weights_resample_whole_groups():
    w = M.bootstrap_weights(n_groups=25, n_resamples=200, seed=3)
    assert w.shape == (200, 25)
    assert (w.sum(axis=1) == 25).all()  # each resample draws as many vessels as there are
    np.testing.assert_array_equal(w, M.bootstrap_weights(25, 200, 3))  # reproducible


def test_bootstrap_equals_explicit_resampling():
    y, pred, groups, k = _random_case(1)
    gc = M.group_confusions(y, pred, groups, k)
    w = M.bootstrap_weights(gc.shape[0], 20, seed=5)
    fast = M.bootstrap_metric(gc, w, M.macro_f1)
    keys = np.unique(groups)
    for b in range(20):
        idx = np.concatenate([np.flatnonzero(groups == keys[g]) for g in range(len(keys))
                              for _ in range(w[b, g])])  # fmt: skip
        assert fast[b] == pytest.approx(f1_score(y[idx], pred[idx], average="macro"))


def test_bootstrap_interval_contains_the_point_estimate_and_is_wider_for_fewer_vessels():
    y, pred, groups, k = _random_case(2, n=2000)
    gc = M.group_confusions(y, pred, groups, k)
    full = M.bootstrap_metric(gc, M.bootstrap_weights(gc.shape[0], 500, 1), M.macro_f1)
    lo, hi = M.percentile_ci(full)
    assert lo < float(M.macro_f1(gc.sum(axis=0))) < hi
    few = M.bootstrap_metric(gc[:10], M.bootstrap_weights(10, 500, 1), M.macro_f1)
    lo2, hi2 = M.percentile_ci(few)
    assert hi2 - lo2 > hi - lo


def test_aggregate_by_group_is_a_normalised_geometric_mean():
    proba = np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8]])
    keys, p = M.aggregate_by_group(proba, np.array([7, 7, 9]))
    assert keys.tolist() == [7, 9]
    g = np.sqrt(np.array([0.9 * 0.4, 0.1 * 0.6]))
    np.testing.assert_allclose(p[0], g / g.sum())
    np.testing.assert_allclose(p[1], [0.2, 0.8])


def test_ece_hand_case():
    # two bins: confidence 0.6 (1 of 2 correct) and 0.9 (2 of 2 correct)
    proba = np.array([[0.6, 0.4], [0.6, 0.4], [0.9, 0.1], [0.9, 0.1]])
    y = np.array([0, 1, 0, 0])
    assert M.ece_top_label(proba, y, 10) == pytest.approx(0.5 * 0.1 + 0.5 * 0.1)
    bins = M.reliability_bins(proba, y, 10)
    assert [(b, n) for b, n, _, _ in bins] == [(6, 2), (9, 2)]


def test_ece_is_zero_for_a_perfectly_calibrated_case():
    proba = np.tile([0.75, 0.25], (4, 1))
    assert M.ece_top_label(proba, np.array([0, 0, 0, 1]), 10) == pytest.approx(0.0)


def test_nll_and_brier_hand_cases():
    proba = np.array([[1.0, 0.0], [0.5, 0.5]])
    y = np.array([0, 1])
    assert M.brier(proba, y) == pytest.approx((0.0 + 0.5) / 2)
    assert M.nll(proba, y) == pytest.approx(-np.log(0.5) / 2)


def test_temperature_one_changes_nothing_and_keeps_the_ranking():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(4), size=50)
    np.testing.assert_allclose(apply_temperature(p, 1.0), p, atol=1e-9)
    hot = apply_temperature(p, 3.0)
    np.testing.assert_array_equal(hot.argmax(axis=1), p.argmax(axis=1))
    np.testing.assert_allclose(hot.sum(axis=1), 1.0)
    assert hot.max(axis=1).mean() < p.max(axis=1).mean()


def test_temperature_scaling_recovers_a_known_temperature():
    rng = np.random.default_rng(0)
    logits = rng.normal(scale=2.0, size=(4000, 3))
    true_p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=row) for row in true_p])
    overconfident = apply_temperature(true_p, 0.5)  # sharper than the truth
    t = fit_temperature(overconfident, y)
    assert t == pytest.approx(2.0, rel=0.15)
    assert M.ece_top_label(apply_temperature(overconfident, t), y) < M.ece_top_label(overconfident, y)
