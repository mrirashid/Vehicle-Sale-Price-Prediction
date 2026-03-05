"""Feature engineering and preprocessing rules learned from training data."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import FORBIDDEN_FEATURES, ID_LIKE_COLUMNS, TARGET_COL


@dataclass
class FeatureBuilder:
    """
    Build stable, leak-safe features and preprocessing decisions.

    Learned on training split only:
    - numeric-like object coercions
    - high-missing / constant / high-cardinality columns to drop
    - rare-category mappings
    - numeric clipping thresholds for outlier robustness
    """

    missing_threshold: float = 0.97
    high_cardinality_limit: int = 300
    rare_min_count: int = 60
    clip_lower_q: float = 0.001
    clip_upper_q: float = 0.999

    numeric_coerce_cols_: list[str] = field(default_factory=list)
    drop_missing_cols_: list[str] = field(default_factory=list)
    drop_constant_cols_: list[str] = field(default_factory=list)
    drop_high_card_cols_: list[str] = field(default_factory=list)
    rare_categories_: dict[str, set[str]] = field(default_factory=dict)
    clip_bounds_: dict[str, tuple[float, float]] = field(default_factory=dict)
    feature_columns_: list[str] = field(default_factory=list)

    def _basic_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        sold_dt = pd.to_datetime(out.get("Sold_Date"), errors="coerce")
        out["Sold_Year"] = sold_dt.dt.year
        out["Sold_Month"] = sold_dt.dt.month
        out["Sold_Quarter"] = sold_dt.dt.quarter

        comp_dt = pd.to_datetime(out.get("Compliance_Date"), format="%m/%Y", errors="coerce")
        out["Comp_Year"] = comp_dt.dt.year
        out["Comp_Month"] = comp_dt.dt.month

        age_months = pd.to_numeric(out.get("Age_Comp_Months"), errors="coerce")
        out["Vehicle_Age_Years"] = age_months / 12.0
        out["Vehicle_Age_Years"] = out["Vehicle_Age_Years"].clip(lower=0)

        year_group = pd.to_numeric(out.get("YearGroup"), errors="coerce")
        out["Age_From_YearGroup"] = out["Sold_Year"] - year_group
        out["Age_From_YearGroup"] = out["Age_From_YearGroup"].clip(lower=0, upper=70)

        km = pd.to_numeric(out.get("KM"), errors="coerce")
        out["KM_Per_Year"] = np.where(
            (age_months > 0) & age_months.notna(),
            km / (age_months / 12.0),
            np.nan,
        )
        out["Log_KM"] = np.log1p(km.clip(lower=0))

        out = out.replace([np.inf, -np.inf], np.nan)
        out = out.drop(columns=["Sold_Date", "Compliance_Date"], errors="ignore")
        return out

    def _coerce_numeric_like(self, df: pd.DataFrame, fit_mode: bool) -> pd.DataFrame:
        out = df.copy()
        object_cols = out.select_dtypes(include=["object"]).columns.tolist()

        if fit_mode:
            cols: list[str] = []
            for col in object_cols:
                coerced = pd.to_numeric(out[col], errors="coerce")
                ratio = coerced.notna().mean()
                # Coerce strings that are effectively numeric measurements.
                if ratio >= 0.985 and out[col].nunique(dropna=True) >= 15:
                    cols.append(col)
            self.numeric_coerce_cols_ = cols

        for col in self.numeric_coerce_cols_:
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce")

        return out

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        transformed = self._basic_engineering(df)
        transformed = transformed.drop(columns=FORBIDDEN_FEATURES, errors="ignore")
        transformed = transformed.drop(columns=ID_LIKE_COLUMNS, errors="ignore")
        transformed = self._coerce_numeric_like(transformed, fit_mode=True)

        candidate = transformed.drop(columns=[TARGET_COL], errors="ignore")

        missing_fraction = candidate.isna().mean()
        self.drop_missing_cols_ = missing_fraction[missing_fraction > self.missing_threshold].index.tolist()
        reduced = candidate.drop(columns=self.drop_missing_cols_, errors="ignore")

        nunique = reduced.nunique(dropna=False)
        self.drop_constant_cols_ = nunique[nunique <= 1].index.tolist()
        reduced = reduced.drop(columns=self.drop_constant_cols_, errors="ignore")

        high_card: list[str] = []
        for col in reduced.select_dtypes(include=["object"]).columns:
            unique_count = int(reduced[col].nunique(dropna=True))
            if unique_count > self.high_cardinality_limit:
                high_card.append(col)
        self.drop_high_card_cols_ = high_card
        reduced = reduced.drop(columns=self.drop_high_card_cols_, errors="ignore")

        self.rare_categories_ = {}
        for col in reduced.select_dtypes(include=["object"]).columns:
            counts = reduced[col].value_counts(dropna=True)
            rare = set(counts[counts < self.rare_min_count].index.astype(str))
            self.rare_categories_[col] = rare

        self.clip_bounds_ = {}
        numeric_cols = reduced.select_dtypes(include=["number"]).columns
        for col in numeric_cols:
            s = pd.to_numeric(reduced[col], errors="coerce")
            if s.notna().sum() < 80:
                continue
            lo = float(s.quantile(self.clip_lower_q))
            hi = float(s.quantile(self.clip_upper_q))
            if np.isfinite(lo) and np.isfinite(hi) and lo < hi:
                self.clip_bounds_[col] = (lo, hi)

        reduced = self._apply_rare_category_mapping(reduced)
        reduced = self._apply_numeric_clipping(reduced)
        self.feature_columns_ = reduced.columns.tolist()
        return self

    def _apply_rare_category_mapping(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col, rare_values in self.rare_categories_.items():
            if col not in out.columns:
                continue
            as_str = out[col].astype(str)
            out[col] = np.where(as_str.isin(rare_values), "__RARE__", out[col])
        return out

    def _apply_numeric_clipping(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col, bounds in self.clip_bounds_.items():
            if col not in out.columns:
                continue
            lo, hi = bounds
            out[col] = pd.to_numeric(out[col], errors="coerce").clip(lower=lo, upper=hi)
        return out

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        transformed = self._basic_engineering(df)
        transformed = transformed.drop(columns=FORBIDDEN_FEATURES, errors="ignore")
        transformed = transformed.drop(columns=ID_LIKE_COLUMNS, errors="ignore")
        transformed = self._coerce_numeric_like(transformed, fit_mode=False)
        transformed = transformed.drop(columns=self.drop_missing_cols_, errors="ignore")
        transformed = transformed.drop(columns=self.drop_constant_cols_, errors="ignore")
        transformed = transformed.drop(columns=self.drop_high_card_cols_, errors="ignore")
        transformed = self._apply_rare_category_mapping(transformed)
        transformed = self._apply_numeric_clipping(transformed)

        if TARGET_COL in transformed.columns:
            y = transformed[TARGET_COL]
            x = transformed.drop(columns=[TARGET_COL], errors="ignore")
            x = x.reindex(columns=self.feature_columns_)
            out = x.copy()
            out[TARGET_COL] = y.values
            return out

        return transformed.reindex(columns=self.feature_columns_)

