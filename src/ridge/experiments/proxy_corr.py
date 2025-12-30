from __future__ import annotations
from typing import Any, Dict, List
import os
import numpy as np
from .base import BaseExperimentTemplate
from ridge.baselines.registry import BASELINE_REGISTRY
from ridge.data.datasets import build_datasets
from ridge.data.costs import build_cost_models
from ridge.metrics.evaluator import evaluate
from ridge.utils.io_utils import save_csv


class ProxyCorr(BaseExperimentTemplate):

    def run(self) -> List[Dict[str, Any]]:
        cfg = self.cfg
        exp_cfg = cfg.get("experiment", {})

        costs = build_cost_models(exp_cfg.get("costs"))

        sweep_corr = exp_cfg.get("sweep_proxy_corr")
        logs = []

        for corr in sweep_corr:
            for seed in exp_cfg["seeds"]:
                np.random.seed(seed)
                rng = np.random.default_rng(seed)
                datasets = build_datasets(cfg.get("datasets"), exp_cfg.get("frames_per_win"), corr, seed)
                for ds_name, ds in datasets.items():
                    for bl_name in cfg["baselines"]:
                        params = cfg.get("baseline_params", {}).get(bl_name, {})
                        bl_cls = BASELINE_REGISTRY[bl_name]
                        bl = bl_cls(bl_name,**params)
                    
                        run_cfg = {
                            "name":bl_name,
                            "k": exp_cfg["k"],
                            "rho": exp_cfg["rho"],
                            "delta": exp_cfg["delta"],
                            "costs": costs[ds_name],
                            "oracle_ratio": exp_cfg["oracle_ratio"],
                            "proxy_corr": corr,
                        }
                        rl = bl.run(dataset=ds, seed=seed, config=run_cfg)
                        rl.dataset_name=ds_name
                        rl.proxy_corr=corr
                        logs.append(rl)



        run_logs = evaluate(logs)
        out_dir = "results"
        os.makedirs(out_dir, exist_ok=True)
        save_csv(run_logs, os.path.join(out_dir, "proxy_corr.csv"))
        return run_logs