"""
eda.py
------
Core exploratory data analysis (Part 2 Tasks 1-7).

Each task is a small, independently testable function. `run_eda` orchestrates
them and returns the engineered DataFrame plus a results dict that the
hypothesis-testing and visualization modules consume — so the dataset is loaded
and transformed exactly once.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import ORDER_VALUE_BUCKETS, PERCENTILE_OF_INTEREST


# --------------------------------------------------------------------------- #
# Task 1 — initial inspection
# --------------------------------------------------------------------------- #
def inspect(frame: pd.DataFrame) -> None:
    print("\n[Task 1] df.info():")
    frame.info()
    print("\n[Task 1] df.describe(include='all'):")
    # to_string avoids pandas truncating columns in the console.
    print(frame.describe(include="all").to_string())


# --------------------------------------------------------------------------- #
# Task 2 — NumPy fundamentals
# --------------------------------------------------------------------------- #
def numpy_fundamentals(frame: pd.DataFrame) -> None:
    print("\n[Task 2] NumPy fundamentals:")

    # Convert one numeric column to an ndarray.
    freight = frame["freight"].to_numpy()
    print(f"  freight -> ndarray, shape={freight.shape}, dtype={freight.dtype}")

    # Vectorized arithmetic: apply a 10% fuel surcharge to every value at once,
    # no Python loop.
    surcharged = freight * 1.10
    print(f"  Vectorized +10% surcharge (first 5): {np.round(surcharged[:5], 2)}")

    # Boolean-indexed filter combining two conditions with & (mid-range freight).
    mid_range = freight[(freight >= 50) & (freight <= 150)]
    print(f"  Boolean filter 50 <= freight <= 150: {mid_range.size:,} values "
          f"(mean = {mid_range.mean():.2f})")


# --------------------------------------------------------------------------- #
# Task 3 — descriptive statistics via NumPy
# --------------------------------------------------------------------------- #
def descriptive_statistics(frame: pd.DataFrame,
                           columns: tuple[str, ...] = ("freight", "order_total")
                           ) -> pd.DataFrame:
    print("\n[Task 3] Descriptive statistics (NumPy):")
    records = []
    for column in columns:
        values = frame[column].to_numpy()
        records.append({
            "column": column,
            "mean": np.mean(values),
            "median": np.median(values),
            "std": np.std(values, ddof=0),
            "variance": np.var(values, ddof=0),
            f"p{int(PERCENTILE_OF_INTEREST)}": np.percentile(values,
                                                             PERCENTILE_OF_INTEREST),
        })
    summary = pd.DataFrame(records).set_index("column")
    print(summary.round(2).to_string())
    return summary


# --------------------------------------------------------------------------- #
# Task 4 — feature engineering
# --------------------------------------------------------------------------- #
def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive new columns from formulas over existing ones."""
    enriched = frame.copy()

    # freight as a share of the order's total value — a margin-pressure signal.
    enriched["freight_ratio"] = (
        enriched["freight"] / enriched["order_total"].replace(0, np.nan)
    ).fillna(0.0)

    # revenue contributed per line item on the order.
    enriched["value_per_line"] = (
        enriched["order_total"] / enriched["line_items"].replace(0, np.nan)
    ).fillna(0.0)

    print("\n[Task 4] Feature engineering added: "
          "freight_ratio, value_per_line")
    print(enriched[["order_total", "freight", "freight_ratio",
                    "line_items", "value_per_line"]].head().round(4).to_string())
    return enriched


# --------------------------------------------------------------------------- #
# Task 5 — grouped analysis (pivot tables + multi-agg groupby)
# --------------------------------------------------------------------------- #
def grouped_analysis(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    print("\n[Task 5] Grouped analysis:")

    # Pivot 1: mean order_total by shipping country.
    pivot_country = frame.pivot_table(
        index="ship_country", values="order_total", aggfunc="mean"
    ).sort_values("order_total", ascending=False)
    print("\n  Pivot 1 — mean order_total by ship_country (top 5):")
    print(pivot_country.head().round(2).to_string())

    # Pivot 2: mean freight by contact_title.
    pivot_title = frame.pivot_table(
        index="contact_title", values="freight", aggfunc="mean"
    ).sort_values("freight", ascending=False)
    print("\n  Pivot 2 — mean freight by contact_title (top 5):")
    print(pivot_title.head().round(2).to_string())

    # Multi-aggregation groupby: two functions across two columns in one call.
    multi_agg = frame.groupby("ship_country").agg(
        {"order_total": ["mean", "max"], "freight": ["mean", "sum"]}
    )
    print("\n  Multi-agg groupby — order_total(mean,max) & freight(mean,sum) "
          "(top 5 by row):")
    print(multi_agg.head().round(2).to_string())

    return {
        "pivot_country": pivot_country,
        "pivot_title": pivot_title,
        "multi_agg": multi_agg,
    }


# --------------------------------------------------------------------------- #
# Task 6 — bucket segmentation via .apply()
# --------------------------------------------------------------------------- #
def _bucket_order_value(value: float) -> str:
    """Map a continuous order value into a labelled bucket.

    Uses the edges defined in config.ORDER_VALUE_BUCKETS so the thresholds live
    in one place. Left-inclusive, right-exclusive.
    """
    for label, lower, upper in ORDER_VALUE_BUCKETS:
        if lower <= value < upper:
            return label
    return "Unknown"  # defensive: negative values would fall through


def segment_by_value(frame: pd.DataFrame) -> pd.DataFrame:
    segmented = frame.copy()
    segmented["value_bucket"] = segmented["order_total"].apply(_bucket_order_value)
    print("\n[Task 6] Bucket segmentation (value_bucket) via .apply():")
    print(segmented[["order_total", "value_bucket"]].head().to_string())
    print("\n  Bucket distribution:")
    print(segmented["value_bucket"].value_counts().to_string())
    return segmented


# --------------------------------------------------------------------------- #
# Task 7 — correlation analysis
# --------------------------------------------------------------------------- #
def correlation_analysis(frame: pd.DataFrame) -> dict[str, object]:
    """Compute the Pearson correlation matrix and identify extreme pairs.

    Excludes the diagonal, handles NaN correlations (zero-variance columns), and
    documents tie-breaking by taking the first pair in a stable ordering.
    """
    numeric = frame.select_dtypes(include=[np.number])
    corr = numeric.corr(method="pearson")

    print("\n[Task 7] Pearson correlation matrix:")
    print(corr.round(3).to_string())

    # Flatten the upper triangle (excludes the diagonal and mirror duplicates).
    pairs = []
    columns = corr.columns.tolist()
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            value = corr.iloc[i, j]
            if pd.isna(value):
                # A zero-variance column yields NaN correlation; skip it and note.
                continue
            pairs.append((columns[i], columns[j], value))

    if not pairs:
        raise ValueError("No valid correlation pairs — all NaN?")

    # Highest / lowest by ABSOLUTE correlation. Sorting is stable, so a tie is
    # broken deterministically by original column order (documented in README).
    by_abs = sorted(pairs, key=lambda p: abs(p[2]))
    lowest = by_abs[0]
    highest = by_abs[-1]

    nan_columns = [c for c in numeric.columns if numeric[c].std(ddof=0) == 0]

    print(f"\n  Highest |correlation| pair: {highest[0]} & {highest[1]} "
          f"= {highest[2]:.3f}")
    print(f"  Lowest  |correlation| pair: {lowest[0]} & {lowest[1]} "
          f"= {lowest[2]:.3f}")
    if nan_columns:
        print(f"  NaN-correlation columns skipped (zero variance): {nan_columns}")
    else:
        print("  No NaN correlations encountered (no zero-variance columns).")

    return {
        "matrix": corr,
        "highest": highest,
        "lowest": lowest,
        "nan_columns": nan_columns,
    }


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_eda(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Run Tasks 1-7 in order and return (engineered_frame, results)."""
    inspect(frame)
    numpy_fundamentals(frame)
    descriptive = descriptive_statistics(frame)

    frame = engineer_features(frame)
    grouped = grouped_analysis(frame)
    frame = segment_by_value(frame)
    correlation = correlation_analysis(frame)

    results = {
        "descriptive": descriptive,
        "grouped": grouped,
        "correlation": correlation,
    }
    return frame, results
