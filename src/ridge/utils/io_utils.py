import csv
import os
from dataclasses import asdict
from typing import Iterable

from ridge.schemas.runlog import RunLog

def save_csv(run_logs: Iterable[RunLog], out_csv: str):
    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    
    rows = [asdict(r) for r in run_logs]

    keys = sorted({k for row in rows for k in row.keys()})
  
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
