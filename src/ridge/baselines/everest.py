from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, Tuple
from time import perf_counter
import math, random

import numpy as np
import pandas as pd

from types import SimpleNamespace
from ridge.baselines.external.everest.phase2 import topk
from ridge.baselines.base import BaseBaseline
from ridge.schemas.runlog import RunLog



def _ensure_monotone_unit(F: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    out = F.astype(float, copy=True)
    np.clip(out, eps, 1.0 - eps, out=out)
    out = np.maximum.accumulate(out, axis=1)
    return out

def _cdf_to_pmf(F: np.ndarray, renormalize: bool = True) -> np.ndarray:
    P = np.empty_like(F, dtype=float)
    P[:, 0] = F[:, 0]
    if F.shape[1] > 1:
        P[:, 1:] = F[:, 1:] - F[:, :-1]
    np.clip(P, 0.0, 1.0, out=P)
    if renormalize:
        rs = P.sum(axis=1, keepdims=True)
        mask = rs.squeeze() > 0
        P[mask] = P[mask] / rs[mask]
    return P

def _pmf_moments(P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    M = P.shape[1]
    vals = np.arange(M, dtype=float)
    mu = (P * vals.reshape(1, -1)).sum(axis=1)
    var = ((vals.reshape(1, -1) - mu.reshape(-1, 1)) ** 2 * P).sum(axis=1)
    return mu, var

def _framecdf_to_windowcdf(F_frame: np.ndarray, window: int, max_score: int) -> np.ndarray:

    
    P = _cdf_to_pmf(_ensure_monotone_unit(F_frame))
    mu_f, var_f = _pmf_moments(P)
    num_windows = int(F_frame.shape[0] / window)
    mus = []
    sigmas = []
    N = F_frame.shape[0]
    for w in range(num_windows):
        s = w * window
        e = min(N, (w + 1) * window)

        mus.append(float(mu_f[s:e].mean()))
        sigmas.append(float(np.sqrt(var_f[s:e].mean())))
    
    ticks = np.arange(0.5, max_score + 0.5, 1.0).reshape(1, -1)  # shape [1, M]
    mu_arr = np.array(mus, dtype=float).reshape(-1, 1)
    sigma_arr = np.array(sigmas, dtype=float).reshape(-1, 1)
    
    def _phi(x):
        return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))
    Z = (ticks - mu_arr) / np.clip(sigma_arr, 1e-6, None)
    F_win = _phi(Z)
    np.clip(F_win, 1e-8, 1-1e-8, out=F_win)
    return F_win

class ArrayLabelReader:
    
    def __init__(self, oracle_array: np.ndarray):
        self.oracle = np.asarray(oracle_array).astype(int)

    def __len__(self):
        return self.oracle.shape[0]

    def get_batch(self, indices):
        idx = np.asarray(indices, dtype=int)
        return self.oracle[idx]
    

class DummyVideoReader:
    def __init__(self, length: int):
        self._length = length

    def __len__(self):
        return self._length

@dataclass
class EverestConfig:
    conf_thres: float = 0.95
    sample_fraction_per_window: float = None 
    
class Everest(BaseBaseline):
   
    def __init__(self, name: str, **kwargs: Any) -> None:
        super().__init__(name)
        cfg = EverestConfig()
        for k in cfg.__dict__.keys():
            if k in kwargs:
                setattr(cfg, k, kwargs[k])
        self.cfg = cfg
        
    def run(self, dataset: Any, seed: int, config: Dict[str, Any]) -> RunLog:
        random.seed(seed)
        np.random.seed(seed)
        
        start = perf_counter()

        df: pd.DataFrame = dataset.frame_table()
        gt = dataset.gt_aggregate()
        
        cdf_cols = [c for c in df.columns if c not in ("oracle", "proxy", "frame_idx", "window_id")]
        cdf_cols = sorted(cdf_cols, key=lambda x: int(x))
        F_frame = df[cdf_cols].to_numpy(dtype=float, copy=True)
        oracle = df["oracle"].to_numpy(dtype=float)
        window = dataset.cfg.frames_per_win

        max_score= F_frame.shape[1]
        cdf = _framecdf_to_windowcdf(F_frame, window=window, max_score=max_score)
        sample_fraction_per_window = self.cfg.sample_fraction_per_window 
        
        lr = ArrayLabelReader(oracle)
        opt = SimpleNamespace()
        opt.k = int(config["k"])
        opt.conf_thres = float(self.cfg.conf_thres)
        opt.window = int(window)                
        opt.window_samples = sample_fraction_per_window
        opt.udf_batch = 1               
        opt.max_score = int(max_score)
        opt.length = int(len(oracle))                   
    
        vr = DummyVideoReader(len(oracle))
    
        remained_ref = None
        train_idx = np.array([], dtype=int)
        val_idx = np.array([], dtype=int)
    
        res = topk(opt, cdf, remained_ref, train_idx, val_idx, lr, vr)
        
        est = {wid: 0.0 for wid in gt.keys()}  
        win_ids = dataset.window_ids()          
        
        for f_idx, s in res["topk"]:
            wid = win_ids[f_idx] if f_idx < len(win_ids) else f"w{f_idx}"
            est[wid] = float(s)
        
        end = perf_counter()

        oracle_calls = res["oracle_calls"]
        proxy_calls = len(df)

        t_oracle = oracle_calls * config["costs"]["oracle"]
        t_proxy =  proxy_calls * config["costs"]["proxy"]
        t_other = end - start
        latency_total=t_proxy + t_oracle + t_other

        t_oracle_full = len(df) * config["costs"]["oracle"]     

        return RunLog(
            method_name=self.name,
            dataset=dataset,
            seed=seed,
            config=config,
            gt_agg=gt,
            est_agg=est,
            oracle_calls=oracle_calls,
            proxy_calls=proxy_calls,
            t_oracle=t_oracle,
            t_proxy=t_proxy,
            t_other=t_other,
            latency_total=latency_total,
            t_oracle_full = t_oracle_full    

        )

