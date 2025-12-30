from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd


@dataclass
class RidgeState:


    df: pd.DataFrame
    windows: np.ndarray
    num_windows: int
    window_idx_per_frame: np.ndarray

    perm: list[np.ndarray]
    ptr: np.ndarray
    window_sz: np.ndarray
    total_frames: int

    oracle_vals: np.ndarray
    proxy_vals: np.ndarray
    oracle_range: float
    proxy_range: float
    alpha_g: np.ndarray 

   
    beta_g: np.ndarray          
    sum_y: np.ndarray            
    sum_y2: np.ndarray           
    N: np.ndarray                
    s_hat: np.ndarray       
    var_hat: np.ndarray          
    L: np.ndarray                 
    U: np.ndarray             


    r_min: np.ndarray
    r_max: np.ndarray
    r_min_smooth: Optional[np.ndarray]
    r_max_smooth: Optional[np.ndarray]

    T: int
    T_max: int
    delta_global: float
    delta_round: float
    delta_g: np.ndarray

    oracle_calls: int = 0
    certified: bool = False
    batch_ctr: int = 0

    ablate_variance_reduction: bool = False
    ablate_boundary_focused_sampling: bool = False
    ablate_confidence_budgeting: bool = False

    
def init_state(
    dataset: Any,
    config: Mapping[str, Any],
    rng: np.random.Generator,
) -> RidgeState:
    
    ablate_variance_reduction: bool = bool(config.get("ablate_variance_reduction", False))
    ablate_boundary_focused_sampling: bool = bool(config.get("ablate_boundary_focused_sampling", False))
    ablate_confidence_budgeting: bool = bool(config.get("ablate_confidence_budgeting", False))
    
    df: pd.DataFrame = dataset.frame_table()

    windows = np.array(sorted(dataset.window_ids()), dtype=object)
    num_windows = int(windows.shape[0])

    window_index_map: Dict[Any, int] = {w: i for i, w in enumerate(windows)}
    window_idx_per_frame = df["window_id"].map(window_index_map).to_numpy(dtype=int)

    total_frames = int(df.shape[0])

    perm: list[np.ndarray] = []
    ptr = np.zeros(num_windows, dtype=int)
    window_sz = np.zeros(num_windows, dtype=int)

    for w in range(num_windows):
        frame_idx = np.where(window_idx_per_frame == w)[0]
        perm.append(frame_idx.copy())
        window_sz[w] = frame_idx.size

    oracle_vals = df["oracle"].to_numpy(dtype=float)
    proxy_vals = df["proxy"].to_numpy(dtype=float)

    oracle_min, oracle_max = float(np.min(oracle_vals)), float(np.max(oracle_vals))
    proxy_min, proxy_max = float(np.min(proxy_vals)), float(np.max(proxy_vals))

    oracle_range = max(1e-12, oracle_max - oracle_min)
    proxy_range = max(1e-12, proxy_max - proxy_min)


    alpha_g = np.zeros(num_windows, dtype=float)
    for w in range(num_windows):
        idx = perm[w]
        alpha_g[w] = float(np.mean(proxy_vals[idx])) if idx.size > 0 else 0.0

    beta_g = np.zeros(num_windows, dtype=float)
    sum_y = np.zeros(num_windows, dtype=float)
    sum_y2 = np.zeros(num_windows, dtype=float)
    N = np.zeros(num_windows, dtype=int)

    s_hat = np.zeros(num_windows, dtype=float)
    var_hat = np.zeros(num_windows, dtype=float)
    L = np.full(num_windows, -np.inf, dtype=float)
    U = np.full(num_windows, np.inf, dtype=float)

    r_min = np.full(num_windows, np.inf, dtype=float)
    r_max = np.full(num_windows, -np.inf, dtype=float)
    r_min_smooth: Optional[np.ndarray] = None
    r_max_smooth: Optional[np.ndarray] = None

    oracle_ratio = float(config["oracle_ratio"])
    delta_global = float(config["delta"])

    T = int(np.floor(oracle_ratio * total_frames))
    T_max = max(1, T)

    delta_round = delta_global / float(T_max)
    delta_g = np.full(num_windows, delta_round / max(1, num_windows), dtype=float)


    return RidgeState(
        df=df,
        windows=windows,
        num_windows=num_windows,
        window_idx_per_frame=window_idx_per_frame,
        perm=perm,
        ptr=ptr,
        window_sz=window_sz,
        total_frames=total_frames,
        oracle_vals=oracle_vals,
        proxy_vals=proxy_vals,
        oracle_range=oracle_range,
        proxy_range=proxy_range,
        alpha_g=alpha_g,
        beta_g=beta_g,
        sum_y=sum_y,
        sum_y2=sum_y2,
        N=N,
        s_hat=s_hat,
        var_hat=var_hat,
        L=L,
        U=U,   
        r_min=r_min,
        r_max=r_max,
        r_min_smooth=r_min_smooth,
        r_max_smooth=r_max_smooth,
        T=T,
        T_max=T_max,
        delta_global=delta_global,
        delta_round=delta_round,
        delta_g=delta_g,    
        ablate_variance_reduction=ablate_variance_reduction,
        ablate_boundary_focused_sampling=ablate_boundary_focused_sampling,
        ablate_confidence_budgeting=ablate_confidence_budgeting,  
    )
