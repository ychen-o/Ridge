
from __future__ import annotations

from typing import List

from ridge.metrics.registry import METRIC_REGISTRY
from ridge.schemas.runlog import RunLog


def evaluate(run_logs: List[RunLog]) -> List[RunLog]:
    
    for run_log in run_logs:
        for name, metric in METRIC_REGISTRY.items():
            setattr(run_log, name, metric(run_log))
    return run_logs
