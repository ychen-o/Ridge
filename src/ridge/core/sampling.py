from __future__ import annotations
from typing import Optional
import numpy as np

from .state import RidgeState
from .planning import compute_boi
from .bounds import refresh_bounds_one
from .stats import fpc_gaussian_radius

def choose_one_from_remaining(
    rng: np.random.Generator,
    perm: Sequence[np.ndarray],
    ptr: np.ndarray,
    w: int,
) -> int:
    p = ptr[w]
    n = perm[w].shape[0]
    if p >= n:
        return -1

    j = int(rng.integers(p, n))

    tmp = perm[w][p]
    perm[w][p] = perm[w][j]
    perm[w][j] = tmp

    idx = int(perm[w][p])
    ptr[w] = p + 1
    return idx

def observe_one(
    state: RidgeState,
    rng: np.random.Generator,
    w: int,
) -> bool:

    idx = choose_one_from_remaining(rng, state.perm, state.ptr, w)
    if idx == -1:
        return False

    a = float(state.oracle_vals[idx])
    z = float(state.proxy_vals[idx])
    y = a + state.beta_g[w] * (z - state.alpha_g[w])

    state.oracle_calls += 1
    state.N[w] += 1
    state.sum_y[w] += y
    state.sum_y2[w] += y * y

    state.r_min[w] = y if state.r_min[w] == np.inf else min(state.r_min[w], y)
    state.r_max[w] = y if state.r_max[w] == -np.inf else max(state.r_max[w], y)

    refresh_bounds_one(state, w)
    return True


