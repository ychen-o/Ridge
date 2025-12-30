from __future__ import annotations

import numpy as np

from .state import RidgeState
from .stats import mean_var_from_sums, fpc_gaussian_radius

def refresh_bounds_full(state: RidgeState) -> None:
  
    mean, var = mean_var_from_sums(state.sum_y, state.sum_y2, state.N)

    B_g = state.oracle_range + np.abs(state.beta_g) * state.proxy_range
    worst_case_var = 0.25 * (B_g * B_g)
    use_worst = state.N <= 1
    var = np.where(use_worst, worst_case_var, var)

    state.s_hat = mean
    state.var_hat = var

    rad = fpc_gaussian_radius(
        state.var_hat,
        state.N,
        state.delta_g,
        state.window_sz,
    )
    state.L = state.s_hat - rad
    state.U = state.s_hat + rad


def refresh_bounds_one(state: RidgeState, w: int) -> None:
    n = state.N[w]
    state.s_hat[w] = state.sum_y[w] / max(n, 1)

    if n <= 1:
        B_g = state.oracle_range + abs(state.beta_g[w]) * state.proxy_range
        var_w = 0.25 * (B_g * B_g)
    else:
        var_w = max(
            0.0,
            (state.sum_y2[w] / n) - state.s_hat[w] * state.s_hat[w],
        )

    state.var_hat[w] = var_w

    rad_w = fpc_gaussian_radius(
        np.array([state.var_hat[w]]),
        np.array([max(n, 1)]),
        np.array([state.delta_g[w]]),
        np.array([state.window_sz[w]]),
    )[0]

    state.L[w] = state.s_hat[w] - rad_w
    state.U[w] = state.s_hat[w] + rad_w
