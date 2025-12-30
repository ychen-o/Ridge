from dataclasses import dataclass
from typing import Dict, Any, Optional

@dataclass
class RunLog:    
    
    method_name: str
    
    dataset: Any
    seed: int
    config: Any
    gt_agg: Dict[Any, float]
    est_agg: Dict[Any, float]
    oracle_calls: int
    proxy_calls: int
    t_oracle: float
    t_proxy: float
    t_other: float
    latency_total: float
    t_oracle_full: float

    dataset_name: str=None
    certified: bool = False 

    speed_e2e: float= None
    r_at_k: float= None
    ndcg_at_k: float= None
    score_error: float= None

    proxy_corr: float=None
    sweep_window_frames: int=None

 