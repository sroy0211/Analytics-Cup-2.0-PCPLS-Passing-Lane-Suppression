"""Run registry for validation_metrics.json and gate_status.json."""

import json
import os
from datetime import datetime, timezone

import numpy as np

from pcpls.config import DATA_COMMIT


def _to_builtin(v):
    if isinstance(v, dict):
        return {k: _to_builtin(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_to_builtin(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


class RunRegistry:
    """Tracks metrics and gate status for a single pipeline run."""

    def __init__(self, metrics_dir: str, data_commit: str = DATA_COMMIT, run_id=None):
        self.metrics_dir = metrics_dir
        self.data_commit = data_commit
        self.run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.val_metrics_path = os.path.join(metrics_dir, "validation_metrics.json")
        self.gate_status_path = os.path.join(metrics_dir, "gate_status.json")
        self.metrics = {}
        os.makedirs(metrics_dir, exist_ok=True)
        with open(self.gate_status_path, "w", encoding="utf-8") as f:
            json.dump(
                {"run_id": self.run_id, "gate_passed": False, "status": "running"},
                f,
                indent=2,
            )

    def record_metric(self, key: str, **fields):
        try:
            with open(self.val_metrics_path, "r", encoding="utf-8") as f:
                blob = json.load(f)
        except Exception:
            blob = {}
        if blob.get("run_id") != self.run_id:
            blob = {"run_id": self.run_id, "data_commit": self.data_commit, "metrics": {}}
        rec = _to_builtin(fields)
        rec["recorded_at"] = datetime.now(timezone.utc).isoformat()
        blob["metrics"][key] = rec
        with open(self.val_metrics_path, "w", encoding="utf-8") as f:
            json.dump(blob, f, indent=2)
        self.metrics[key] = rec

    def write_gate_status(self, checks: dict, counts: dict, rows: dict) -> bool:
        gate_passed = all(checks.values())
        payload = {
            "run_id": self.run_id,
            "data_commit": self.data_commit,
            "gate_passed": gate_passed,
            "status": "passed" if gate_passed else "failed",
            "written_at": datetime.now(timezone.utc).isoformat(),
            "counts": _to_builtin(counts),
            "rows": _to_builtin(rows),
            "checks": {k: bool(v) for k, v in checks.items()},
        }
        with open(self.gate_status_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return gate_passed
