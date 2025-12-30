from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from ridge.schemas.runlog import RunLog


class BaseBaseline(ABC):
    
    name: str

    def __init__(self, name: str) -> None:
        self.name = name 

    @abstractmethod
    def run(self, dataset: Any, seed: int, config: Dict[str, Any]) -> RunLog:
        raise NotImplementedError
