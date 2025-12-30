# -*- coding: utf-8 -*-
from __future__ import annotations

from time import perf_counter
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import random
import pandas as pd

from ridge.baselines.base import BaseBaseline
from ridge.schemas.runlog import RunLog





class ProxyOnly(BaseBaseline):
   

    def __init__(self, name: str, **kwargs: Any) -> None:
        super().__init__(name)
 

    def run(self, dataset: Any, seed: int, config: Dict[str, Any]) -> RunLog:
        random.seed(seed)
        np.random.seed(seed)
        
        start = perf_counter()
        
        df: pd.DataFrame = dataset.frame_table()
        gt = dataset.gt_aggregate()
        est = dataset.gt_aggregate_proxy()

        end = perf_counter()

        oracle_calls = 0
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

