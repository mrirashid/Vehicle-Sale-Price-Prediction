"""Model training, comparison, diagnostics, and artifact persistence."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .config import MODEL_DIR, PREDICTION_DIR, RANDOM_STATE, TARGET_COL
from .data import temporal_holdout_split
from .features import FeatureBuilder
from .tracker import ExperimentTracker


@dataclass
class ModelRunResult:
    """Small container for train/validation model results."""

    model_name: str
    mae: float
    rmse: float
    r2: float
    mape: float
    fit_seconds: float


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression metrics used for experiment comparison."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    non_zero = y_true != 0
    if np.any(non_zero):
        mape = np.mean(np.abs((y_true[non_zero] - y_pred[non_zero]) / y_true[non_zero])) * 100
    else:
        mape = np.nan
    return {"mae": float(mae), "rmse": float(rmse), "r2": float(r2), "mape": float(mape)}


class ModelTrainer:
    """Train and compare multiple models with tracked metrics and diagnostics."""

    def __init__(
        self,
        tracker: ExperimentTracker,
        model_dir: Path = MODEL_DIR,
        prediction_dir: Path = PREDICTION_DIR,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.tracker = tracker
        self.model_dir = model_dir
        self.prediction_dir = prediction_dir
        self.random_state = random_state

        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.prediction_dir.mkdir(parents=True, exist_ok=True)

        self.results_: list[ModelRunResult] = []
        self.best_model_name_: str | None = None
        self.feature_builder_: FeatureBuilder | None = None
        self.best_estimator_: Pipeline | None = None

    def _build_preprocessor(
        self,
        numeric_cols: list[str],
        categorical_cols: list[str],
        encoding: str,
        scale_numeric: bool,
    ) -> ColumnTransformer:
        numeric_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))
        numeric_pipe = Pipeline(steps=numeric_steps)

        if encoding == "onehot":
            categorical_pipe = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                    (
                        "encoder",
                        OneHotEncoder(
                            handle_unknown="ignore",
                            min_frequency=30,
                            sparse_output=True,
                        ),
                    ),
                ]
            )
        elif encoding == "ordinal":
            categorical_pipe = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                    (
                        "encoder",
                        OrdinalEncoder(
                            handle_unknown="use_encoded_value",
                            unknown_value=-1,
                            encoded_missing_value=-2,
                        ),
                    ),
                ]
            )
        else:
            raise ValueError(f"Unsupported encoding: {encoding}")

        return ColumnTransformer(
            transformers=[
                ("num", numeric_pipe, numeric_cols),
                ("cat", categorical_pipe, categorical_cols),
            ],
            remainder="drop",
        )

    def _build_model_catalog(
        self,
        numeric_cols: list[str],
        categorical_cols: list[str],
    ) -> dict[str, Pipeline]:
        onehot_preprocessor = self._build_preprocessor(
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            encoding="onehot",
            scale_numeric=True,
        )

        ordinal_preprocessor = self._build_preprocessor(
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            encoding="ordinal",
            scale_numeric=False,
        )

        return {
            "Dummy_Median_Baseline": Pipeline(
                steps=[
                    ("preprocess", ordinal_preprocessor),
                    ("model", DummyRegressor(strategy="median")),
                ]
            ),
            "Ridge_OneHot_LogTarget": TransformedTargetRegressor(
                regressor=Pipeline(
                    steps=[
                        ("preprocess", onehot_preprocessor),
                        ("model", Ridge(alpha=8.0, random_state=self.random_state)),
                    ]
                ),
                func=np.log1p,
                inverse_func=np.expm1,
                check_inverse=False,
            ),
            "RandomForest_Ordinal": Pipeline(
                steps=[
                    ("preprocess", ordinal_preprocessor),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=250,
                            max_depth=28,
                            min_samples_leaf=2,
                            n_jobs=-1,
                            random_state=self.random_state,
                        ),
                    ),
                ]
            ),
            "HistGradientBoosting_Ordinal": Pipeline(
                steps=[
                    ("preprocess", ordinal_preprocessor),
                    (
                        "model",
                        HistGradientBoostingRegressor(
                            learning_rate=0.05,
                            max_iter=500,
                            max_leaf_nodes=63,
                            l2_regularization=1.0,
                            early_stopping=True,
                            random_state=self.random_state,
                        ),
                    ),
                ]
            ),
        }

    def _save_residual_plots(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        plot_prefix: str,
    ) -> None:
        residuals = y_true - y_pred

        sns.set_theme(style="whitegrid", context="talk")

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.scatterplot(x=y_pred, y=residuals, alpha=0.25, s=20, ax=ax, edgecolor=None)
        ax.axhline(0, color="black", linestyle="--", linewidth=1)
        ax.set_title("Residuals vs Predicted")
        ax.set_xlabel("Predicted Sold_Amount")
        ax.set_ylabel("Residual (Actual - Predicted)")
        fig.tight_layout()
        fig.savefig(self.model_dir / f"{plot_prefix}_residuals_vs_pred.png", dpi=180)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.scatterplot(x=y_true, y=y_pred, alpha=0.25, s=20, ax=ax, edgecolor=None)
        lower = float(min(y_true.min(), y_pred.min()))
        upper = float(max(y_true.max(), y_pred.max()))
        ax.plot([lower, upper], [lower, upper], color="black", linestyle="--")
        ax.set_title("Actual vs Predicted")
        ax.set_xlabel("Actual Sold_Amount")
        ax.set_ylabel("Predicted Sold_Amount")
        fig.tight_layout()
        fig.savefig(self.model_dir / f"{plot_prefix}_actual_vs_pred.png", dpi=180)
        plt.close(fig)

    def _save_segment_diagnostics(
        self,
        base_df: pd.DataFrame,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        split_name: str,
    ) -> None:
        diag = base_df.copy()
        diag["_actual"] = y_true
        diag["_pred"] = y_pred
        diag["_abs_error"] = np.abs(diag["_actual"] - diag["_pred"])

        segment_cols = ["SaleCategory", "BodyStyleDescription", "Branch"]
        for col in segment_cols:
            if col not in diag.columns:
                continue
            grouped = (
                diag.groupby(col, dropna=False)
                .agg(
                    samples=("_abs_error", "size"),
                    mae=("_abs_error", "mean"),
                    mean_actual=("_actual", "mean"),
                )
                .sort_values(["samples", "mae"], ascending=[False, False])
            )
            grouped = grouped[grouped["samples"] >= 40].head(20).reset_index()
            grouped.to_csv(self.model_dir / f"segment_diagnostics_{split_name}_{col}.csv", index=False)

    def fit_and_select(
        self,
        train_df: pd.DataFrame,
        target_col: str = TARGET_COL,
        train_ratio: float = 0.8,
    ) -> pd.DataFrame:
        """
        Train and evaluate all model candidates on a validation split.

        Returns a DataFrame with per-model validation metrics.
        """
        train_clean = train_df.dropna(subset=[target_col]).copy()
        split = temporal_holdout_split(train_clean, sold_date_col="Sold_Date", train_ratio=train_ratio)

        self.feature_builder_ = FeatureBuilder()
        self.feature_builder_.fit(split.train_df)

        train_transformed = self.feature_builder_.transform(split.train_df)
        val_transformed = self.feature_builder_.transform(split.val_df)

        x_train = train_transformed.drop(columns=[target_col], errors="ignore")
        y_train = train_transformed[target_col].to_numpy(dtype=float)
        x_val = val_transformed.drop(columns=[target_col], errors="ignore")
        y_val = val_transformed[target_col].to_numpy(dtype=float)

        numeric_cols = x_train.select_dtypes(include=["number"]).columns.tolist()
        categorical_cols = [c for c in x_train.columns if c not in numeric_cols]

        model_catalog = self._build_model_catalog(
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
        )

        run_rows: list[dict[str, float | str]] = []
        best_mae = float("inf")
        best_name = None
        best_model = None
        best_pred = None

        for name, model in model_catalog.items():
            start = time.perf_counter()
            model.fit(x_train, y_train)
            pred = model.predict(x_val)
            duration = time.perf_counter() - start

            metrics = regression_metrics(y_val, pred)
            result = ModelRunResult(
                model_name=name,
                mae=metrics["mae"],
                rmse=metrics["rmse"],
                r2=metrics["r2"],
                mape=metrics["mape"],
                fit_seconds=float(duration),
            )
            self.results_.append(result)

            params = model.get_params(deep=False)
            serializable_params = {k: str(v) for k, v in params.items()}
            self.tracker.log(
                model_name=name,
                split_name="validation",
                metrics=metrics | {"fit_seconds": float(duration)},
                params=serializable_params,
                notes="Temporal holdout split",
            )

            run_rows.append(
                {
                    "model_name": name,
                    "mae": metrics["mae"],
                    "rmse": metrics["rmse"],
                    "r2": metrics["r2"],
                    "mape": metrics["mape"],
                    "fit_seconds": duration,
                }
            )

            if metrics["mae"] < best_mae:
                best_mae = metrics["mae"]
                best_name = name
                best_model = model
                best_pred = pred

        assert best_name is not None and best_model is not None and best_pred is not None
        self.best_model_name_ = best_name
        self.best_estimator_ = best_model

        self._save_residual_plots(y_true=y_val, y_pred=best_pred, plot_prefix="validation_best_model")
        self._save_segment_diagnostics(
            base_df=split.val_df,
            y_true=y_val,
            y_pred=best_pred,
            split_name="validation",
        )

        results_df = pd.DataFrame(run_rows).sort_values("mae", ascending=True).reset_index(drop=True)
        results_df.to_csv(self.model_dir / "validation_results.csv", index=False)
        return results_df

    def retrain_best_and_predict_test(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        target_col: str = TARGET_COL,
    ) -> tuple[pd.DataFrame, dict[str, float] | None]:
        """
        Refit the selected best model on full training data and score test data.

        Returns:
        - prediction DataFrame
        - optional test metrics when test target is available
        """
        if self.best_model_name_ is None:
            raise RuntimeError("No selected model. Call fit_and_select first.")

        full_train = train_df.dropna(subset=[target_col]).copy()
        feature_builder = FeatureBuilder()
        feature_builder.fit(full_train)

        train_transformed = feature_builder.transform(full_train)
        test_transformed = feature_builder.transform(test_df.copy())

        x_train = train_transformed.drop(columns=[target_col], errors="ignore")
        y_train = train_transformed[target_col].to_numpy(dtype=float)

        x_test = test_transformed.drop(columns=[target_col], errors="ignore")
        y_test = None
        if target_col in test_transformed.columns:
            y_test = test_transformed[target_col].to_numpy(dtype=float)

        numeric_cols = x_train.select_dtypes(include=["number"]).columns.tolist()
        categorical_cols = [c for c in x_train.columns if c not in numeric_cols]
        model_catalog = self._build_model_catalog(
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
        )
        model = model_catalog[self.best_model_name_]

        start = time.perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - start

        pred_test = model.predict(x_test)

        model_artifact = {
            "best_model_name": self.best_model_name_,
            "feature_builder": feature_builder,
            "model": model,
        }
        artifact_path = self.model_dir / "best_model.joblib"
        joblib.dump(model_artifact, artifact_path)

        pred_df = pd.DataFrame(
            {
                "row_id": np.arange(len(pred_test)),
                "Predicted_Sold_Amount": pred_test,
            }
        )
        pred_path = self.prediction_dir / "test_predictions.csv"
        pred_df.to_csv(pred_path, index=False)

        test_metrics = None
        if y_test is not None and np.isfinite(y_test).all():
            test_metrics = regression_metrics(y_test, pred_test)
            self.tracker.log(
                model_name=self.best_model_name_,
                split_name="provided_test",
                metrics=test_metrics | {"fit_seconds": float(fit_seconds)},
                params={"artifact_path": str(artifact_path)},
                notes="Refit on full training data",
            )
            self._save_segment_diagnostics(
                base_df=test_df,
                y_true=y_test,
                y_pred=pred_test,
                split_name="provided_test",
            )

        summary = {
            "best_model_name": self.best_model_name_,
            "n_train_rows": int(len(x_train)),
            "n_test_rows": int(len(x_test)),
            "n_features_after_engineering": int(x_train.shape[1]),
        }
        if test_metrics is not None:
            summary["provided_test_metrics"] = test_metrics

        with (self.model_dir / "run_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        return pred_df, test_metrics
