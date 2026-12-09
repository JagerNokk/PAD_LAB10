"""Простой журнал экспериментов: параметры и метрики в JSON."""
import json
from datetime import datetime
from pathlib import Path

import pandas as pd


class ExperimentTracker:
    def __init__(self, path="reports/experiments.json"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.runs = []
        if self.path.exists():
            self.runs = json.loads(self.path.read_text(encoding="utf-8"))

    def log(self, name, params, metrics):
        self.runs.append({"name": name,
                          "time": datetime.now().isoformat(timespec="seconds"),
                          "params": params,
                          "metrics": {k: round(float(v), 4) for k, v in metrics.items()}})
        self.path.write_text(json.dumps(self.runs, ensure_ascii=False, indent=2),
                             encoding="utf-8")

    def to_frame(self):
        rows = [{"name": r["name"], **r["metrics"]} for r in self.runs]
        return pd.DataFrame(rows).set_index("name")
