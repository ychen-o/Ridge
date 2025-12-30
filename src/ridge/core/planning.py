from __future__ import annotations

from typing import Sequence

import numpy as np
from .stats import mean_var_from_sums, fpc_gaussian_radius

def compute_boi(
    L: np.ndarray,
    U: np.ndarray,
    R_mask: np.ndarray,
    A_mask: np.ndarray,
) -> np.ndarray:

    M = L.shape[0]
    BOI = np.zeros(M, dtype=int)

    active_mask = A_mask.astype(bool)
    active_idx = np.nonzero(active_mask)[0]
    if active_idx.size == 0:
        return BOI

    R_active_mask = R_mask & active_mask
    R_idx = np.nonzero(R_active_mask)[0]
    NR_idx = np.nonzero(active_mask & ~R_mask)[0]

    if R_idx.size == 0 or NR_idx.size == 0:
        return BOI

    U_NR_sorted = np.sort(U[NR_idx])
    L_R_sorted = np.sort(L[R_idx])

    len_NR = U_NR_sorted.size
    Lg = L[R_idx]
    pos = np.searchsorted(U_NR_sorted, Lg, side="left")
    BOI[R_idx] = len_NR - pos

    Ug = U[NR_idx]
    pos2 = np.searchsorted(L_R_sorted, Ug, side="right")
    BOI[NR_idx] = pos2

    return BOI


def choose_window_to_sample(
    state: RidgeState,
    rng: np.random.Generator,
    R_idx: np.ndarray,
    A_mask: np.ndarray,
) -> Optional[int]:
  
    has_remaining = state.ptr < state.window_sz

    if state.ablate_boundary_focused_sampling:
        avail = np.where(has_remaining)[0]
        if avail.size == 0:
            return None
        return int(rng.choice(avail))

    R_mask = np.zeros(state.num_windows, dtype=bool)
    R_mask[R_idx] = True
    BOI = compute_boi(state.L, state.U, R_mask, A_mask).astype(float)


    rad_now = fpc_gaussian_radius(
        state.var_hat,
        state.N,
        state.delta_g,
        state.window_sz,
    )
    rad_next = fpc_gaussian_radius(
        state.var_hat,
        state.N + 1,
        state.delta_g,
        state.window_sz,
    )

    shrink = np.maximum(0.0, rad_now - rad_next)
    shrink = np.where(state.N <= 0, 1.0, shrink)  # Encourage unseen windows

    candidate_mask = A_mask & has_remaining
    if not np.any(candidate_mask):
        candidate_mask = has_remaining
    if not np.any(candidate_mask):
        return None

    scores = np.full(state.num_windows, -np.inf, dtype=float)
    scores[candidate_mask] = BOI[candidate_mask] * shrink[candidate_mask]

    chosen_w = int(np.argmax(scores))
    return chosen_w


