from __future__ import annotations

from time import perf_counter
from typing import Any, Mapping, Optional

import random
import numpy as np
import pandas as pd

from ridge.baselines.base import BaseBaseline
from ridge.schemas.runlog import RunLog

from .state import init_state
from .loop import run_pilot_phase, run_main_loop


class Ridge(BaseBaseline):

    def __init__(self, name: str, **kwargs: Any) -> None:
        super().__init__(name)
        self.override_params = kwargs

    def run(self, dataset: Any, seed: int, config: Mapping[str, Any]) -> RunLog:
        random.seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        start = perf_counter()

        df: pd.DataFrame = dataset.frame_table()
        gt_agg = dataset.gt_aggregate()

        k = int(config["k"])
        rho = float(config["rho"])

        # Build initial state
        state = init_state(dataset=dataset, config=config, rng=rng)

        for key, value in self.override_params.items():
            if hasattr(state, key):
                setattr(state, key, value)
                
        # Pilot phase
        run_pilot_phase(state, rng)

        # Main loop
        run_main_loop(state, rng,  k=k, rho=rho)

        # Estimates
        est_agg = {
            state.windows[w]: float(state.s_hat[w])
            for w in range(state.num_windows)
        }
        certified = state.certified

        end = perf_counter()

        oracle_calls = state.oracle_calls
        proxy_calls = len(df)
        
        t_oracle = oracle_calls * config["costs"]["oracle"]
        t_proxy = proxy_calls * config["costs"]["proxy"]
        t_other = end - start
        latency_total = t_proxy + t_oracle + t_other
        
        t_oracle_full = len(df) * config["costs"]["oracle"]

        return RunLog(
            method_name=self.name,
            dataset=dataset,
            seed=seed,
            config=config,
            gt_agg=gt_agg,
            est_agg=est_agg,
            oracle_calls=oracle_calls,
            proxy_calls=proxy_calls,
            t_oracle=t_oracle,
            t_proxy=t_proxy,
            t_other=t_other,
            latency_total=latency_total,
            t_oracle_full=t_oracle_full,
            certified=certified,
        )