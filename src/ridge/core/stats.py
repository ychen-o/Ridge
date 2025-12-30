from __future__ import annotations

from typing import Tuple

import numpy as np


def mean_var_from_sums(
    sum_y: np.ndarray,
    sum_y2: np.ndarray,
    n: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:

    n_safe = np.maximum(n, 1)
    mean = sum_y / n_safe
    var = np.maximum(0.0, (sum_y2 / n_safe) - mean * mean)

    mean = np.where(n <= 0, 0.0, mean)
    var = np.where(n <= 0, 0.0, var)
    return mean, var


def finite_pop_correction(
    n_total: np.ndarray,
    n: np.ndarray,
) -> np.ndarray:

    n_total = np.asarray(n_total, dtype=float)
    n = np.asarray(n, dtype=float)

    out = np.ones_like(n, dtype=float)
    mask = n_total > 1

    num = n_total[mask] - n[mask]
    den = n_total[mask] - 1.0

    out[mask] = np.maximum(0.0, num / den)
    return out

def fpc_gaussian_radius(
    var_v: np.ndarray,
    N_v: np.ndarray,
    delta_v: np.ndarray,
    n_total_v: np.ndarray,
) -> np.ndarray:

    var_v = np.asarray(var_v, dtype=float)
    N_v = np.asarray(N_v, dtype=float)
    n_total_v = np.asarray(n_total_v, dtype=float)
    delta_v = np.asarray(delta_v, dtype=float)

    N_eff = np.clip(N_v, 1.0, None)

    fpc = finite_pop_correction(n_total_v, N_v)

    var_mean = np.maximum(var_v, 0.0) * fpc / N_eff

    beta = np.log(2.0 / np.clip(delta_v, 1e-15, None))

    rad = np.sqrt(2.0 * var_mean * beta)
    return rad

