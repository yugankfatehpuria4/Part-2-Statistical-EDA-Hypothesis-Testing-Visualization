"""
visualize.py
------------
Produce the four required, fully-labelled visualizations (Part 2 Task 10) and
save each as a .png via plt.savefig().

  1. Seaborn correlation heatmap (annot=True)
  2. Seaborn scatter plot with a hue splitting points by a categorical column
  3. Bar plot of an aggregated numeric value grouped by a categorical column
  4. Distribution plot (histogram) for a numeric column

Every chart gets a title and labelled axes. Matplotlib's non-interactive 'Agg'
backend is selected so the module runs headless (e.g. on a grader's server) with
no display attached.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless-safe; must precede pyplot import

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import (
    CHART_BARPLOT,
    CHART_DISTPLOT,
    CHART_HEATMAP,
    CHART_SCATTER,
    ensure_output_dir,
)

sns.set_theme(style="whitegrid")


def _save(figure: plt.Figure, path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)
    print(f"  saved {path.name}")


def plot_correlation_heatmap(corr: pd.DataFrame) -> None:
    figure, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, linewidths=0.5, cbar_kws={"label": "Pearson r"}, ax=ax)
    ax.set_title("Correlation Heatmap of Numeric Order Features", fontsize=13)
    ax.set_xlabel("Feature")
    ax.set_ylabel("Feature")
    _save(figure, CHART_HEATMAP)


def plot_scatter_with_hue(frame: pd.DataFrame) -> None:
    # Sample for legibility on a 16k-row scatter; seed keeps it reproducible.
    sample = frame.sample(n=min(3000, len(frame)), random_state=42)
    figure, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(data=sample, x="freight", y="order_total",
                    hue="value_bucket", alpha=0.6, ax=ax,
                    hue_order=["Low", "Medium", "High", "Premium"])
    ax.set_title("Order Total vs Freight, Split by Order-Value Bucket", fontsize=13)
    ax.set_xlabel("Freight cost")
    ax.set_ylabel("Order total")
    ax.legend(title="Value bucket")
    _save(figure, CHART_SCATTER)


def plot_bar_by_category(frame: pd.DataFrame) -> None:
    top = (frame.groupby("ship_country")["order_total"]
           .mean().sort_values(ascending=False).head(10).reset_index())
    figure, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=top, x="order_total", y="ship_country",
                hue="ship_country", palette="viridis", legend=False, ax=ax)
    ax.set_title("Mean Order Total by Shipping Country (Top 10)", fontsize=13)
    ax.set_xlabel("Mean order total")
    ax.set_ylabel("Shipping country")
    _save(figure, CHART_BARPLOT)


def plot_distribution(frame: pd.DataFrame) -> None:
    figure, ax = plt.subplots(figsize=(9, 6))
    sns.histplot(frame["order_total"], bins=40, kde=True, color="#4C72B0", ax=ax)
    ax.set_title("Distribution of Order Total", fontsize=13)
    ax.set_xlabel("Order total")
    ax.set_ylabel("Frequency")
    _save(figure, CHART_DISTPLOT)


def make_all_charts(frame: pd.DataFrame, corr: pd.DataFrame) -> None:
    ensure_output_dir()
    print("\n[Task 10] Generating visualizations:")
    plot_correlation_heatmap(corr)
    plot_scatter_with_hue(frame)
    plot_bar_by_category(frame)
    plot_distribution(frame)
    print("  All four charts written to output/.")
