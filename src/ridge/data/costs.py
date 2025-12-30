from __future__ import annotations

from typing import Any, Dict, Mapping
import pandas as pd


def build_cost_models(costs: str) -> Dict[str, Dict[str, float]]:
  
    df = pd.read_csv(costs)

    return {
        str(row["dataset"]): {
            "proxy": float(row["proxy"]),
            "oracle": float(row["oracle"]),
        }
        for _, row in df.iterrows()
    }