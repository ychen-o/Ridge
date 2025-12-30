from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd


class BaseDataset:
    name: str

    def __init__(self, name: str):
        self.name = name

    def load(self) -> Any:
        raise NotImplementedError

    def frame_table(self) -> pd.DataFrame:
        raise NotImplementedError

    def window_ids(self) -> List[str]:
        raise NotImplementedError

    def gt_aggregate(self, agg: str) -> Dict[str, float]:
        raise NotImplementedError

@dataclass
class CSVDatasetConfig:
    path: str
    frames_per_win: int

    

def _assign_windows(usable_frames: int, frames_per_win: int) -> np.ndarray:
    win_ids = np.arange(usable_frames, dtype=np.int64) // frames_per_win
    return np.array([f"w{w}" for w in win_ids], dtype=object)


class CSVVideoDataset(BaseDataset):
    def __init__(self, name: str, cfg: CSVDatasetConfig, proxy_corr: float= None, seed: int | None = None):
        super().__init__(name=name)
        self.cfg = cfg
        self.proxy_corr = proxy_corr
        self.seed = seed

    def load(self) -> pd.DataFrame:
        cfg = self.cfg
        df = pd.read_csv(cfg.path)

        df["proxy"]  = df["proxy"].astype(float)
        
        df["oracle"] = df["oracle"].astype(float)
        
            

        n = len(df)
        frames_per_win = cfg.frames_per_win
        usable_frames = (n // frames_per_win) * frames_per_win

        df = df.iloc[:usable_frames].copy()

        
        if self.proxy_corr is not None:
            proxy_corr = self.proxy_corr
            if not -1.0 <= proxy_corr <= 1.0:
                raise ValueError(f"proxy_corr must be in [-1, 1], got {proxy_corr}")
    
            x = df["oracle"].to_numpy(dtype=float)
            orig_proxy = df["proxy"].to_numpy(dtype=float)
    
           
            x = x - x.mean()
            x_norm2 = np.dot(x, x)
            if x_norm2 == 0.0:
                raise ValueError("oracle is constant; cannot define correlation with a constant vector.")
    
            
            rng = np.random.default_rng(self.seed)
            z = rng.standard_normal(len(x))
            z = z - z.mean()
    
            proj_coef = np.dot(z, x) / x_norm2
            z = z - proj_coef * x
            z_norm2 = np.dot(z, z)
            if z_norm2 == 0.0:
                raise RuntimeError("Failed to generate noise orthogonal to oracle (degenerate z).")
    
        
            if abs(proxy_corr) == 1.0:
                y = np.sign(proxy_corr) * x
            else:
                if proxy_corr == 0.0:
                   
                    y = z
                else:
                    a = np.sign(proxy_corr)
                    b_sq = x_norm2 * (1.0 / (proxy_corr**2) - 1.0) / z_norm2
                    b = np.sqrt(b_sq)
                    y = a * x + b * z
    
           
            y_mean = y.mean()
            y_std = y.std(ddof=0)
            if y_std == 0.0:
                y = x
                y_mean = y.mean()
                y_std = y.std(ddof=0)
    
            target_mean = orig_proxy.mean()
            target_std = orig_proxy.std(ddof=0)
    
            if y_std > 0:
                y_scaled = (y - y_mean) / y_std
            else:
                y_scaled = y - y_mean
    
            y_scaled = y_scaled * (target_std if target_std > 0 else 1.0) + target_mean
    
            df["proxy"] = y_scaled.astype(float)


        df["frame_idx"] = np.arange(usable_frames, dtype=np.int64)
        df["window_id"] = _assign_windows(usable_frames, frames_per_win)
        

        return df
  

    def frame_table(self) -> pd.DataFrame:
        return self.load().copy()   


    def window_ids(self) -> List[str]:
        return list(self.load()["window_id"].unique())

    def gt_aggregate(self, agg: str = "mean") -> Dict[str, float]:
        df = self.load()
        if agg == "mean":
            out = df.groupby("window_id")["oracle"].mean()
        else:
            raise ValueError(f"Unsupported agg: {agg}")
        return out.to_dict()

    def gt_aggregate_proxy(self, agg: str = "mean") -> Dict[str, float]:
        df = self.load()
        if agg == "mean":
            out = df.groupby("window_id")["proxy"].mean()
        else:
            raise ValueError(f"Unsupported agg: {agg}")
        return out.to_dict()



def build_datasets(datasets_cfg: List[Dict[str, Any]],frames_per_win: int, proxy_corr: float= None, seed: int | None = None,) -> Dict[str, BaseDataset]:
    datasets: Dict[str, BaseDataset] = {}

    for d in datasets_cfg:
        ds_cfg = CSVDatasetConfig(
            path=d["path"],
            frames_per_win=frames_per_win
        )
        name = d["name"]
        
        datasets[name] = CSVVideoDataset(name, ds_cfg, proxy_corr, seed=seed)

    return datasets


