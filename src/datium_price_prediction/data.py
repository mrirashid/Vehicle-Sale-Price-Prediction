"""Data loading and split utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class DataSplit:
    """Container for training and validation splits."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame


def load_rpt(path: Path | str) -> pd.DataFrame:
    """Load .rpt file using tab separator with BOM-safe encoding."""
    return pd.read_csv(path, sep="\t", encoding="utf-8-sig", low_memory=False)


def temporal_holdout_split(
    df: pd.DataFrame,
    sold_date_col: str = "Sold_Date",
    train_ratio: float = 0.8,
) -> DataSplit:
    """
    Create time-aware split by sorting on sold date.

    If sold date cannot be parsed, fallback to row-order split.
    """
    if sold_date_col in df.columns:
        sold_dt = pd.to_datetime(df[sold_date_col], errors="coerce")
        if sold_dt.notna().any():
            ordered = df.assign(_sold_dt=sold_dt).sort_values("_sold_dt")
            cutoff_idx = int(len(ordered) * train_ratio)
            train_df = ordered.iloc[:cutoff_idx].drop(columns=["_sold_dt"])
            val_df = ordered.iloc[cutoff_idx:].drop(columns=["_sold_dt"])
            return DataSplit(train_df=train_df, val_df=val_df)

    cutoff_idx = int(len(df) * train_ratio)
    return DataSplit(train_df=df.iloc[:cutoff_idx].copy(), val_df=df.iloc[cutoff_idx:].copy())

