from __future__ import annotations
from typing import Any, Dict, List
import os
from .base import BaseExperimentTemplate
from ridge.baselines.registry import BASELINE_REGISTRY
from ridge.data.datasets import build_datasets
from ridge.data.costs import build_cost_models
from ridge.metrics.evaluator import evaluate
from ridge.utils.io_utils import save_csv



class Sensitivity(BaseExperimentTemplate):
    def run(self) -> Dict[str, List[Dict[str, Any]]]:
        cfg = self.cfg
        exp_cfg = cfg.get("experiment")
        costs = build_cost_models(exp_cfg.get("costs"))
        sweep_logs: Dict[str, List[Any]] = {}



        sweep_cfg = {
            "rho": exp_cfg.get("sweep_rho"),
           "delta": exp_cfg.get("sweep_delta"),
            "k": exp_cfg.get("sweep_k"),
        }
        for k in sweep_cfg.keys():
            sweep_logs[k] = []

        datasets = build_datasets(cfg.get("datasets"),exp_cfg.get("frames_per_win"))
        
        

        
        for ds_name, ds in datasets.items():

            for bl_name in cfg["baselines"]:
        
                params = cfg.get("baseline_params", {}).get(bl_name, {})
                bl_cls = BASELINE_REGISTRY[bl_name]
                bl = bl_cls(bl_name,**params)
                for seed in exp_cfg["seeds"]:
                    for sweep_param, sweep_values in sweep_cfg.items():
                        for val in sweep_values:
                            run_cfg = {
                                "name":bl_name,
                                "k": exp_cfg["k"],
                                "rho": exp_cfg["rho"],
                                "delta": exp_cfg["delta"],
                                "oracle_ratio": exp_cfg["oracle_ratio"],
                                "costs": costs[ds_name] 
                            }
                            run_cfg[sweep_param]=val
            
                            rl = bl.run(dataset=ds, seed=seed, config=run_cfg)
                            rl.dataset_name=ds_name
                            setattr(rl, sweep_param, val)
                            sweep_logs[sweep_param].append(rl)
    
        
        sweep_window_frames = exp_cfg.get("sweep_window_frames")
        sweep_name = "window_frames"
        sweep_logs.setdefault(sweep_name, []) 
        
        for val in sweep_window_frames:
            datasets = build_datasets(cfg.get("datasets"),val)
            for ds_name, ds in datasets.items():
                for bl_name in cfg["baselines"]:
                
                    params = cfg.get("baseline_params", {}).get(bl_name, {})
                    bl_cls = BASELINE_REGISTRY[bl_name]
                    bl = bl_cls(bl_name,**params)
                    for seed in exp_cfg["seeds"]:
                        
                            
                        run_cfg = {
                             "name":bl_name,
                            "k": exp_cfg["k"],
                            "rho": exp_cfg["rho"],
                                "delta": exp_cfg["delta"],
                            "oracle_ratio": exp_cfg["oracle_ratio"], 
                            "costs": costs[ds_name], 
                            "window_frames": val,
                        }
                                    
                        
                   
                        rl = bl.run(dataset=ds, seed=seed, config=run_cfg)
                        rl.sweep_window_frames=val
                        rl.dataset_name=ds_name
                        setattr(rl, "window_frames", val)
                        sweep_logs[sweep_name].append(rl)

    
        out_dir = "results"
        os.makedirs(out_dir, exist_ok=True)

        all_run_logs: Dict[str, List[Dict[str, Any]]] = {}

        for sweep_name, logs in sweep_logs.items():
            if not logs:
                continue
            run_logs = evaluate(logs)
            all_run_logs[sweep_name] = run_logs
            save_csv(run_logs, os.path.join(out_dir, f"sensitivity_{sweep_name}.csv"))

        return all_run_logs
            

            