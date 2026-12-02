from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np


class DelongResult(NamedTuple):
    auc_a: float
    auc_b: float
    z: float
    p_value: float


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    matrix = np.corrcoef(x, y)
    return float(matrix[0, 1])


def bootstrap_ci(
    values: np.ndarray,
    iterations: int,
    alpha: float,
    seed: int = 0,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = values.shape[0]
    means = np.empty(iterations, dtype=np.float64)
    for i in range(iterations):
        sample = values[rng.integers(0, n, size=n)]
        means[i] = float(sample.mean())
    low = float(np.quantile(means, alpha / 2.0))
    high = float(np.quantile(means, 1.0 - alpha / 2.0))
    return low, high


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    n = x.shape[0]
    rank = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        rank[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = rank
    return out


def _fast_delong(predictions: np.ndarray, positive_count: int) -> tuple[np.ndarray, np.ndarray]:
    m = positive_count
    total = predictions.shape[1]
    n = total - m
    k = predictions.shape[0]
    positive = predictions[:, :m]
    negative = predictions[:, m:]
    tx = np.empty((k, m), dtype=np.float64)
    ty = np.empty((k, n), dtype=np.float64)
    tz = np.empty((k, total), dtype=np.float64)
    for r in range(k):
        tx[r] = _midrank(positive[r])
        ty[r] = _midrank(negative[r])
        tz[r] = _midrank(predictions[r])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    cov = sx / m + sy / n
    return aucs, cov


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def delong_auc_variance(scores: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    order = np.argsort(-target)
    positive_count = int(target.sum())
    predictions = scores[order][None, :]
    aucs, cov = _fast_delong(predictions, positive_count)
    return float(aucs[0]), float(cov[0, 0])


def delong_test(scores_a: np.ndarray, scores_b: np.ndarray, target: np.ndarray) -> DelongResult:
    order = np.argsort(-target)
    positive_count = int(target.sum())
    predictions = np.vstack([scores_a[order], scores_b[order]])
    aucs, cov = _fast_delong(predictions, positive_count)
    variance = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if variance <= 0.0:
        return DelongResult(float(aucs[0]), float(aucs[1]), 0.0, 1.0)
    z = float((aucs[0] - aucs[1]) / math.sqrt(variance))
    p_value = 2.0 * (1.0 - _normal_cdf(abs(z)))
    return DelongResult(float(aucs[0]), float(aucs[1]), z, p_value)
