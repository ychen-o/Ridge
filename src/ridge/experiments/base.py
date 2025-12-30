from __future__ import annotations
from typing import Any, Dict, List
from dataclasses import dataclass

@dataclass
class BaseExperimentTemplate:
    cfg: Dict[str, Any]

    def run(self) -> List[Dict[str, Any]]:
        raise NotImplementedError
