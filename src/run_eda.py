"""Run detailed EDA with presentation-quality visual outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from datium_price_prediction.config import EDA_DIR, FORBIDDEN_FEATURES, TARGET_COL, TEST_PATH, TRAIN_PATH
from datium_price_prediction.data import load_rpt


PRIMARY = "#1d3557"
ACCENT = "#e76f51"
SUCCESS = "#2a9d8f"
NEUTRAL = "#8d99ae"
BG = "#f5f7fb"


def configure_style() -> None:
    """Global plotting style for cleaner, more professional visuals."""
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams["figure.facecolor"] = BG
    plt.rcParams["axes.facecolor"] = "#ffffff"
    plt.rcParams["axes.edgecolor"] = "#dce1ea"
    plt.rcParams["grid.color"] = "#e9edf4"
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.titlesize"] = 15
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["font.family"] = "DejaVu Sans"


def distribution_tvd(train_s: pd.Series, test_s: pd.Series) -> float:
    """Total variation distance for categorical drift."""
    tr = train_s.astype(str).value_counts(normalize=True)
    te = test_s.astype(str).value_counts(normalize=True)
    all_idx = tr.index.union(te.index)
    tr = tr.reindex(all_idx, fill_value=0.0)
    te = te.reindex(all_idx, fill_value=0.0)
    return float(0.5 * np.abs(tr - te).sum())


def build_data_quality_summary(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Create compact but useful diagnostics for report writing."""
    sold_dt = pd.to_datetime(train_df["Sold_Date"], errors="coerce")
    comp_dt = pd.to_datetime(train_df["Compliance_Date"], format="%m/%Y", errors="coerce")

    miss = train_df.isna().mean()
    high_card = (
        train_df.select_dtypes(include=["object"])
        .nunique(dropna=True)
        .sort_values(ascending=False)
        .head(20)
        .to_dict()
    )

    drift_cols = ["SaleCategory", "BodyStyleDescription", "FuelTypeDescription", "DriveCode", "Branch"]
    drift_scores = {}
    for col in drift_cols:
        if col in train_df.columns and col in test_df.columns:
            drift_scores[col] = round(distribution_tvd(train_df[col], test_df[col]), 4)

    return {
        "train_shape": list(train_df.shape),
        "test_shape": list(test_df.shape),
        "train_target_missing": int(train_df[TARGET_COL].isna().sum()),
        "test_target_missing": int(test_df[TARGET_COL].isna().sum()) if TARGET_COL in test_df.columns else None,
        "train_duplicates": int(train_df.duplicated().sum()),
        "test_duplicates": int(test_df.duplicated().sum()),
        "sold_date_parse_fail": int(sold_dt.isna().sum()),
        "compliance_date_parse_fail": int(comp_dt.isna().sum()),
        "sold_date_min": str(sold_dt.min()),
        "sold_date_max": str(sold_dt.max()),
        "missing_columns_over_95pct": int((miss > 0.95).sum()),
        "missing_columns_40_to_95pct": int(((miss > 0.40) & (miss <= 0.95)).sum()),
        "top_missing_columns_pct": (miss.sort_values(ascending=False).head(25) * 100).round(2).to_dict(),
        "top_object_cardinality": high_card,
        "train_test_tvd": drift_scores,
    }


def plot_eda_dashboard(train_df: pd.DataFrame, out_dir: Path) -> None:
    """Single dashboard view for quick understanding of target behavior."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("Vehicle Price EDA Dashboard", fontsize=20, fontweight="bold", color=PRIMARY)

    target = train_df[TARGET_COL].dropna()
    sns.histplot(target, bins=65, color=PRIMARY, ax=axes[0, 0], alpha=0.8)
    axes[0, 0].axvline(target.median(), color=ACCENT, linestyle="--", linewidth=2, label="Median")
    axes[0, 0].axvline(target.mean(), color=SUCCESS, linestyle="-.", linewidth=2, label="Mean")
    axes[0, 0].set_title("Sold_Amount Distribution")
    axes[0, 0].set_xlabel("Sold_Amount")
    axes[0, 0].legend(frameon=False)

    log_target = np.log1p(target)
    sns.histplot(log_target, bins=65, color=ACCENT, ax=axes[0, 1], alpha=0.8)
    axes[0, 1].set_title("log1p(Sold_Amount) Distribution")
    axes[0, 1].set_xlabel("log1p(Sold_Amount)")

    km_price = train_df[["KM", TARGET_COL]].dropna().copy()
    km_price = km_price[km_price["KM"] <= km_price["KM"].quantile(0.99)]
    km_price = km_price[km_price[TARGET_COL] <= km_price[TARGET_COL].quantile(0.995)]
    hb = axes[1, 0].hexbin(
        km_price["KM"],
        km_price[TARGET_COL],
        gridsize=45,
        cmap="viridis",
        mincnt=1,
    )
    fig.colorbar(hb, ax=axes[1, 0], label="Density")
    axes[1, 0].set_title("KM vs Sold_Amount")
    axes[1, 0].set_xlabel("KM")
    axes[1, 0].set_ylabel("Sold_Amount")

    year_trend = (
        train_df.groupby("YearGroup", dropna=True)[TARGET_COL]
        .agg(median="median", count="size")
        .reset_index()
        .query("count >= 100")
        .sort_values("YearGroup")
    )
    sns.lineplot(data=year_trend, x="YearGroup", y="median", ax=axes[1, 1], color=SUCCESS, linewidth=3)
    axes[1, 1].set_title("Median Sold_Amount by YearGroup")
    axes[1, 1].set_xlabel("YearGroup")
    axes[1, 1].set_ylabel("Median Sold_Amount")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "eda_dashboard.png", dpi=210)
    plt.close(fig)


def plot_missingness(train_df: pd.DataFrame, out_dir: Path) -> None:
    top_missing = (
        (train_df.isna().mean() * 100)
        .sort_values(ascending=False)
        .head(22)
        .reset_index()
        .rename(columns={"index": "column", 0: "missing_pct"})
    )

    fig, ax = plt.subplots(figsize=(13, 9))
    palette = sns.color_palette("rocket_r", n_colors=len(top_missing))
    sns.barplot(data=top_missing, x="missing_pct", y="column", hue="column", legend=False, palette=palette, ax=ax)
    for i, val in enumerate(top_missing["missing_pct"]):
        ax.text(val + 0.5, i, f"{val:.1f}%", va="center", fontsize=10, color=PRIMARY)
    ax.set_title("Top Missing Features in Training Data")
    ax.set_xlabel("Missing Values (%)")
    ax.set_ylabel("")
    ax.set_xlim(0, 105)
    fig.tight_layout()
    fig.savefig(out_dir / "missingness_profile.png", dpi=210)
    plt.close(fig)


def plot_segment_views(train_df: pd.DataFrame, out_dir: Path) -> None:
    top_makes = train_df["Make"].value_counts().head(12).index
    make_df = train_df[train_df["Make"].isin(top_makes)]

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    sns.boxenplot(
        data=make_df,
        x="Make",
        y=TARGET_COL,
        hue="Make",
        palette="Spectral",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Sold_Amount by Top 12 Makes")
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Sold_Amount")

    heat = (
        train_df.groupby(["BodyStyleDescription", "SaleCategory"], dropna=False)[TARGET_COL]
        .median()
        .reset_index()
        .pivot(index="BodyStyleDescription", columns="SaleCategory", values=TARGET_COL)
    )
    top_body = train_df["BodyStyleDescription"].value_counts().head(8).index
    heat = heat.loc[heat.index.intersection(top_body)]
    sns.heatmap(heat, cmap="YlGnBu", annot=True, fmt=".0f", linewidths=0.5, ax=axes[1], cbar_kws={"label": "Median"})
    axes[1].set_title("Median Price Heatmap: BodyStyle x SaleCategory")
    axes[1].set_xlabel("SaleCategory")
    axes[1].set_ylabel("BodyStyleDescription")

    fig.tight_layout()
    fig.savefig(out_dir / "segment_landscape.png", dpi=210)
    plt.close(fig)


def plot_train_test_shift(train_df: pd.DataFrame, test_df: pd.DataFrame, out_dir: Path) -> None:
    cols = ["SaleCategory", "FuelTypeDescription", "DriveCode"]
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    for ax, col in zip(axes, cols):
        train_top = train_df[col].astype(str).value_counts(normalize=True).head(6)
        test_top = test_df[col].astype(str).value_counts(normalize=True)
        labels = train_top.index.tolist()
        test_vals = test_top.reindex(labels, fill_value=0.0)

        x = np.arange(len(labels))
        width = 0.38
        ax.bar(x - width / 2, train_top.values * 100, width=width, color=PRIMARY, alpha=0.85, label="Train")
        ax.bar(x + width / 2, test_vals.values * 100, width=width, color=ACCENT, alpha=0.85, label="Test")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_title(f"{col} Distribution Shift")
        ax.set_ylabel("Share (%)")
        tvd = distribution_tvd(train_df[col], test_df[col])
        ax.text(0.02, 0.94, f"TVD={tvd:.3f}", transform=ax.transAxes, fontsize=11, color=NEUTRAL)
        ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_dir / "train_test_shift.png", dpi=210)
    plt.close(fig)


def plot_numeric_correlation(train_df: pd.DataFrame, out_dir: Path) -> None:
    numeric_cols = train_df.select_dtypes(include=["number"]).columns.tolist()
    if TARGET_COL not in numeric_cols:
        return

    numeric_cols = [c for c in numeric_cols if c not in FORBIDDEN_FEATURES]
    corr_target = (
        train_df[numeric_cols]
        .corr(numeric_only=True)[TARGET_COL]
        .drop(TARGET_COL)
        .abs()
        .sort_values(ascending=False)
        .head(12)
    )
    cols = corr_target.index.tolist() + [TARGET_COL]

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(train_df[cols].corr(numeric_only=True), cmap="coolwarm", center=0, annot=True, fmt=".2f", ax=ax)
    ax.set_title("Correlation Matrix (Top Numeric Features vs Sold_Amount)")
    fig.tight_layout()
    fig.savefig(out_dir / "correlation_focus.png", dpi=210)
    plt.close(fig)


def main() -> None:
    configure_style()
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    train_df = load_rpt(TRAIN_PATH)
    test_df = load_rpt(TEST_PATH)

    quality = build_data_quality_summary(train_df, test_df)
    (EDA_DIR / "data_quality_summary.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")

    plot_eda_dashboard(train_df, EDA_DIR)
    plot_missingness(train_df, EDA_DIR)
    plot_segment_views(train_df, EDA_DIR)
    plot_train_test_shift(train_df, test_df, EDA_DIR)
    plot_numeric_correlation(train_df, EDA_DIR)

    print(f"EDA artifacts saved under: {EDA_DIR}")


if __name__ == "__main__":
    main()

