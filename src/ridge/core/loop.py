from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np


from .state import RidgeState
from .stats import mean_var_from_sums, fpc_gaussian_radius
from .bounds import refresh_bounds_full, refresh_bounds_one
from .sampling import choose_one_from_remaining, observe_one
from .planning import compute_boi, choose_window_to_sample
from .control import compute_R_and_active, check_certified, reallocate_delta


def run_pilot_phase(
    state: RidgeState,
    rng: np.random.Generator,
    pilot_ratio: float = 0.01,
) -> None:
   
    
    if state.ablate_variance_reduction or pilot_ratio <= 0.0:
        state.beta_g[:] = 0.0
        refresh_bounds_full(state)
        return

    total_pilot = int(pilot_ratio * float(state.T_max))

    pilot_oracle: list[float] = []
    pilot_proxy: list[float] = []
    per_window_indices: list[list[int]] = [[] for _ in range(state.num_windows)]

    for _ in range(total_pilot):
       
        avail = np.where(state.ptr < state.window_sz)[0]
        if avail.size == 0:
            break

        w = int(rng.choice(avail))
        idx = choose_one_from_remaining(rng, state.perm, state.ptr, w)
        if idx == -1:
            continue

        per_window_indices[w].append(idx)
        pilot_oracle.append(float(state.oracle_vals[idx]))
        pilot_proxy.append(float(state.proxy_vals[idx]))

    pilot_oracle_arr = np.asarray(pilot_oracle, dtype=float)
    pilot_proxy_arr = np.asarray(pilot_proxy, dtype=float)
    
    if pilot_proxy_arr.size > 1:
        proxy_centered = pilot_proxy_arr - float(np.mean(pilot_proxy_arr))
        var_proxy = float(np.var(proxy_centered, ddof=0))
        if var_proxy > 1e-12:
            cov = float(
                np.mean(
                    (pilot_oracle_arr - float(np.mean(pilot_oracle_arr)))
                    * proxy_centered
                )
            )
            beta_global = -cov / var_proxy
        else:
            beta_global = 0.0
    else:
        beta_global = 0.0

    state.beta_g[:] = float(beta_global)

 
    for w in range(state.num_windows):
        if not per_window_indices[w]:
            continue

        idxs = np.asarray(per_window_indices[w], dtype=int)
        a = state.oracle_vals[idxs]
        z = state.proxy_vals[idxs]
        y = a + beta_global * (z - state.alpha_g[w])

        state.N[w] += idxs.size
        state.sum_y[w] += float(np.sum(y))
        state.sum_y2[w] += float(np.sum(y * y))
        state.oracle_calls += int(idxs.size)

        ymin, ymax = float(np.min(y)), float(np.max(y))
        state.r_min[w] = min(state.r_min[w], ymin)
        state.r_max[w] = max(state.r_max[w], ymax)

    refresh_bounds_full(state)


def run_main_loop(
    state: RidgeState,
    rng: np.random.Generator,
    k: int,
    rho: float,
    sample_batch_size: int = 1,
    realloc_batch: int = 50,
) -> None:
    while state.oracle_calls < state.T:
        R_idx, _, A_mask = compute_R_and_active(state, k, rho)
  
        if check_certified(state, R_idx):
            state.certified = True
            break

        chosen_w = choose_window_to_sample(state, rng, R_idx, A_mask)
        if chosen_w is None:
            break

        batch_size = min(
            int(sample_batch_size),
            int(state.window_sz[chosen_w] - state.ptr[chosen_w]),
        )
        for _ in range(batch_size):
            if state.oracle_calls >= state.T:
                break
            if not observe_one(state, rng, chosen_w):
                break

        state.batch_ctr += batch_size

        if state.batch_ctr >= realloc_batch:
            reallocate_delta(state, k, rho)
            state.batch_ctr = 0

    if not state.certified:
        R_idx, _, _ = compute_R_and_active(state, k, rho)
        state.certified = check_certified(state, R_idx)
