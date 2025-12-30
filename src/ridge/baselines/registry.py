from __future__ import annotations

from typing import Any, Dict, Type

from .base import BaseBaseline
from .full_oracle import FullOracle
from .proxy_only import ProxyOnly
from .everest import Everest
from ridge.core.core import Ridge

BASELINE_REGISTRY: Dict[str, Type[BaseBaseline]] = {
    "FO": FullOracle,
    "PO": ProxyOnly,
    "Everest-WS": Everest,
    "Everest-WC": Everest,
    "Ridge": Ridge,
    "Ridge-NoVR-NoBFS-NoCB": Ridge,
    "Ridge-NoVR": Ridge,
    "Ridge-NoBFS": Ridge,
    "Ridge-NoCB": Ridge,
    "Ridge-NoVR-NoBFS":Ridge,
    "Ridge-NoBFS-NoCB":Ridge,
    "Ridge-NoVR-NoCB":Ridge
}


