from __future__ import annotations
from typing import Tuple
import numpy as np

from .state import RidgeState
from .planning import compute_boi
from .stats import fpc_gaussian_radius,finite_pop_correction
from .bounds import refresh_bounds_full


def compute_R_and_active(
    state: RidgeState,
    k: int,
    rho: float,
) -> Tuple[np.ndarray, float, np.ndarray]:
  
    M = state.num_windows
    r_size = max(1, int(np.ceil(rho * k)))

    partial = np.argpartition(-state.L, r_size - 1)[:r_size]
    R_idx = partial[np.argsort(-state.L[partial], kind="mergesort")]

    Lmin_in = np.min(state.L[R_idx]) if R_idx.size > 0 else -np.inf
    A_mask = state.U >= Lmin_in
    return R_idx, float(Lmin_in), A_mask


def check_certified(state: RidgeState, R_idx: np.ndarray) -> bool:
    
    if R_idx.size == 0:
        return False
    Lmin = float(np.min(state.L[R_idx]))
    non_R = np.ones(state.num_windows, dtype=bool)
    non_R[R_idx] = False

    Umax = float(np.max(state.U[non_R])) if np.any(non_R) else -np.inf
    return Lmin > Umax


def reallocate_delta(state: RidgeState, k: int, rho: float) -> None:
    R_idx, Lmin_in, A_mask = compute_R_and_active(state, k, rho)

    if state.ablate_confidence_budgeting:
        state.delta_g[:] = state.delta_round / max(1, state.num_windows)
        refresh_bounds_full(state)
        return

    M = state.num_windows
    old_delta = state.delta_g.copy()
    new_delta = old_delta.copy()

    inactive = ~A_mask
    active = A_mask

   
    fpc = finite_pop_correction(state.window_sz, state.N)
    var_mean = np.maximum(state.var_hat, 1e-15) * fpc / np.maximum(state.N, 1)

   
    Delta_all = (Lmin_in - 1e-15) - state.s_hat

  
    inactive_mask = (
        inactive
        & (state.N > 0)
        & (Delta_all > 0.0)
    )
    
    if np.any(inactive_mask):
        delta_min_global = state.delta_round / (5 * state.num_windows)

        Delta_g = Delta_all[inactive_mask]                     
        rad_target = Delta_g                                   
        beta_target = (rad_target * rad_target) / (2.0 * var_mean[inactive_mask] + 1e-15)
        delta_target = 2.0 * np.exp(-beta_target)              

        delta_clipped = np.minimum(delta_target, old_delta[inactive_mask])
        delta_clipped = np.maximum(delta_clipped, delta_min_global)

        freed = float(np.sum(old_delta[inactive_mask] - delta_clipped))

        new_delta[inactive_mask] = delta_clipped
    else:
        freed = 0.0

    R_mask = np.zeros(M, dtype=bool)
    R_mask[R_idx] = True
    BOI = compute_boi(state.L, state.U, R_mask, A_mask).astype(float)

    rad_now = fpc_gaussian_radius(
        state.var_hat,
        state.N,
        old_delta,
        state.window_sz,
    )
    beta = np.log(2.0 / np.clip(old_delta, 1e-15, None))
    eta = 0.5 * rad_now / np.maximum(beta, 1e-15)

    weights = BOI * eta
    weights = np.where(active, weights, 0.0)

    active_idx = np.where(active)[0]

    if freed > 0.0 and active_idx.size > 0:
        w_sum = float(np.sum(weights[active_idx]))
        if w_sum > 0.0:
            incr = freed * (weights[active_idx] / w_sum)
        else:
            incr = freed / float(active_idx.size) * np.ones_like(active_idx, dtype=float)
        new_delta[active_idx] = old_delta[active_idx] + incr

    lam = getattr(state, "lambda_smooth", 0.5)
    state.delta_g[:] = (1.0 - lam) * old_delta + lam * new_delta
    state.delta_g[:] = np.clip(state.delta_g, 1e-15, None)

    refresh_bounds_full(state)

