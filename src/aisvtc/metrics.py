"""Metrics, vessel-level bootstrap and calibration measures.

All classification metrics are computed from confusion matrices so that the bootstrap can
resample whole vessels cheaply: one confusion matrix per vessel is built once, and a
resample is a weighted sum of them.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

FloatArr = NDArray[np.float64]
IntArr = NDArray[np.int64]


def confusion(y_true: IntArr, y_pred: IntArr, n_classes: int) -> IntArr:
    """Rows are the declared class, columns the predicted class."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class(cm: NDArray[np.generic]) -> tuple[FloatArr, FloatArr, FloatArr, FloatArr]:
    """Precision, recall, F1 and support per class. Undefined ratios are 0."""
    c = cm.astype(np.float64)
    tp = np.diagonal(c, axis1=-2, axis2=-1)
    support = c.sum(axis=-1)
    predicted = c.sum(axis=-2)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    return precision, recall, f1, support


def _mean_over_present(values: FloatArr, support: FloatArr) -> FloatArr:
    present = support > 0
    n = present.sum(axis=-1)
    return np.asarray(np.where(present, values, 0.0).sum(axis=-1) / np.maximum(n, 1))


def macro_f1(cm: NDArray[np.generic]) -> FloatArr:
    """Unweighted mean F1 over the classes that have at least one true sample."""
    _, _, f1, support = per_class(cm)
    return _mean_over_present(f1, support)


def balanced_accuracy(cm: NDArray[np.generic]) -> FloatArr:
    """Unweighted mean recall over the classes that have at least one true sample."""
    _, recall, _, support = per_class(cm)
    return _mean_over_present(recall, support)


def accuracy(cm: NDArray[np.generic]) -> FloatArr:
    c = cm.astype(np.float64)
    total = c.sum(axis=(-2, -1))
    return np.asarray(np.diagonal(c, axis1=-2, axis2=-1).sum(axis=-1) / np.maximum(total, 1))


METRICS: dict[str, Callable[[NDArray[np.generic]], FloatArr]] = {
    "macro_f1": macro_f1,
    "balanced_accuracy": balanced_accuracy,
    "accuracy": accuracy,
}


def group_confusions(
    y_true: IntArr, y_pred: IntArr, groups: NDArray[np.generic], n_classes: int
) -> IntArr:
    """One confusion matrix per group (vessel), shape (n_groups, K, K), groups in sorted order."""
    _, inv = np.unique(groups, return_inverse=True)
    out = np.zeros((int(inv.max()) + 1, n_classes, n_classes), dtype=np.int64)
    np.add.at(out, (inv, y_true, y_pred), 1)
    return out


def bootstrap_weights(n_groups: int, n_resamples: int, seed: int) -> IntArr:
    """Resampling groups with replacement, as counts per group. Shape (n_resamples, n_groups)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_groups, size=(n_resamples, n_groups))
    w = np.zeros((n_resamples, n_groups), dtype=np.int64)
    rows = np.repeat(np.arange(n_resamples), n_groups)
    np.add.at(w, (rows, idx.ravel()), 1)
    return w


def bootstrap_metric(
    group_cms: IntArr, weights: IntArr, fn: Callable[[NDArray[np.generic]], FloatArr]
) -> FloatArr:
    """Metric value in each resample. ``weights`` comes from ``bootstrap_weights``."""
    cms = np.tensordot(weights, group_cms, axes=(1, 0))
    return fn(cms)


def percentile_ci(samples: FloatArr, level: float = 0.95) -> tuple[float, float]:
    lo, hi = np.percentile(samples, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def aggregate_by_group(
    proba: FloatArr, groups: NDArray[np.generic]
) -> tuple[NDArray[np.generic], FloatArr]:
    """Vessel-level probabilities: normalised geometric mean of the segment probabilities."""
    keys, inv = np.unique(groups, return_inverse=True)
    logp = np.log(np.clip(proba, 1e-12, 1.0))
    sums = np.zeros((len(keys), proba.shape[1]))
    np.add.at(sums, inv, logp)
    counts = np.bincount(inv, minlength=len(keys))[:, None]
    mean = sums / counts
    mean -= mean.max(axis=1, keepdims=True)
    p = np.exp(mean)
    return keys, p / p.sum(axis=1, keepdims=True)


def ece_top_label(proba: FloatArr, y_true: IntArr, n_bins: int = 10) -> float:
    """Expected calibration error of the top predicted class, equal-width bins."""
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y_true).astype(np.float64)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    total = len(y_true)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.sum() / total * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def reliability_bins(
    proba: FloatArr, y_true: IntArr, n_bins: int = 10
) -> list[tuple[int, int, float, float]]:
    """Per bin: (bin index, count, mean confidence, accuracy). Empty bins are skipped."""
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y_true).astype(np.float64)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    out = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            out.append((b, int(m.sum()), float(conf[m].mean()), float(correct[m].mean())))
    return out


def nll(proba: FloatArr, y_true: IntArr) -> float:
    p = np.clip(proba[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    return float(-np.log(p).mean())


def brier(proba: FloatArr, y_true: IntArr) -> float:
    """Multiclass Brier score: mean squared distance to the one-hot label (0 to 2)."""
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(((proba - onehot) ** 2).sum(axis=1).mean())
