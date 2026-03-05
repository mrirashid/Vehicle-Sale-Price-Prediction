"""Simple local experiment tracker for model runs."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class ExperimentTracker:
    """Persist experiment metadata and metrics to JSONL and CSV."""

    log_dir: Path

    def __post_init__(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / "experiments.jsonl"
        self.csv_path = self.log_dir / "experiments.csv"

    def log(
        self,
        model_name: str,
        split_name: str,
        metrics: dict[str, float],
        params: dict[str, str | int | float | bool],
        notes: str = "",
    ) -> None:
        timestamp = datetime.now(timezone.utc).isoformat()
        record = {
            "timestamp_utc": timestamp,
            "model_name": model_name,
            "split_name": split_name,
            "notes": notes,
            "metrics": metrics,
            "params": params,
        }

        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        flat_row = {
            "timestamp_utc": timestamp,
            "model_name": model_name,
            "split_name": split_name,
            "notes": notes,
            "metrics_json": json.dumps(metrics, sort_keys=True),
            "params_json": json.dumps(params, sort_keys=True),
        }

        file_exists = self.csv_path.exists()
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat_row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(flat_row)
