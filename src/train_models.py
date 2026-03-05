"""Train multiple models, compare metrics, and persist artifacts."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

# Suppress known loky core-detection warning on some macOS setups.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from datium_price_prediction.config import LOG_DIR, MODEL_DIR, TARGET_COL, TEST_PATH, TRAIN_PATH
from datium_price_prediction.data import load_rpt
from datium_price_prediction.tracker import ExperimentTracker
from datium_price_prediction.trainer import ModelTrainer


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Create a simple markdown table without external dependencies."""
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        values = []
        for col in headers:
            val = row[col]
            if isinstance(val, float):
                values.append(f"{val:.3f}")
            else:
                values.append(str(val))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_df = load_rpt(TRAIN_PATH)
    test_df = load_rpt(TEST_PATH)

    tracker = ExperimentTracker(log_dir=LOG_DIR)
    trainer = ModelTrainer(tracker=tracker)

    # Step 1: fit and compare model candidates on temporal validation.
    results_df = trainer.fit_and_select(train_df=train_df, target_col=TARGET_COL, train_ratio=0.8)
    print("Validation leaderboard:")
    print(results_df.to_string(index=False))

    # Step 2: retrain the selected model on full train and score the provided test file.
    pred_df, test_metrics = trainer.retrain_best_and_predict_test(
        train_df=train_df,
        test_df=test_df,
        target_col=TARGET_COL,
    )
    print(f"\nSaved {len(pred_df)} test predictions.")

    run_summary_path = MODEL_DIR / "run_summary.json"
    if run_summary_path.exists():
        summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
        print("\nRun summary:")
        print(json.dumps(summary, indent=2))

    # Also export a markdown-ready metric table to simplify report writing.
    markdown_table = dataframe_to_markdown(results_df)
    (MODEL_DIR / "validation_results.md").write_text(markdown_table, encoding="utf-8")

    if test_metrics is not None:
        print("\nProvided test metrics:")
        print(pd.Series(test_metrics).to_string())


if __name__ == "__main__":
    main()
