"""Temperature scaling (Guo et al. 2017): one scalar fitted on validation data only."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar

from aisvtc.metrics import nll

FloatArr = NDArray[np.float64]


def apply_temperature(proba: FloatArr, temperature: float) -> FloatArr:
    """Rescale log-probabilities by 1/T and renormalise. T > 1 makes predictions less sure."""
    logp = np.log(np.clip(proba, 1e-12, 1.0)) / temperature
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    return np.asarray(p / p.sum(axis=1, keepdims=True))


def fit_temperature(proba_val: FloatArr, y_val: NDArray[np.int64]) -> float:
    """Temperature that minimises the negative log-likelihood on the validation set."""
    res = minimize_scalar(
        lambda log_t: nll(apply_temperature(proba_val, float(np.exp(log_t))), y_val),
        bounds=(np.log(0.05), np.log(20.0)),
        method="bounded",
    )
    return float(np.exp(res.x))
