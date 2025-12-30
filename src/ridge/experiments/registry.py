from .overall import Overall
from .latency_breakdown import LatencyBreakdown
from .progressive import Progressive
from .sensitivity import Sensitivity
from .ablation import Ablation
from .proxy_corr import ProxyCorr

EXPERIMENT_REGISTRY = {
    "overall": Overall,
    "latency_breakdown": LatencyBreakdown,
    "progressive": Progressive,
    "sensitivity": Sensitivity,
    "ablation": Ablation,
    "proxy_corr": ProxyCorr,
    
}

