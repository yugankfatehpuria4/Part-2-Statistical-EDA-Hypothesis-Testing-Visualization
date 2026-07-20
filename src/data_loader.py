"""
data_loader.py
--------------
Load the Part 2 dataset into a validated Pandas DataFrame.

Isolated as its own module (single responsibility) so every analysis stage loads
the data the same way — parsing the date column once, and failing loudly if the
expected columns are missing rather than producing silently wrong statistics.
"""

from __future__ import annotations

import pandas as pd

from config import SOURCE_CSV

# Columns the downstream analysis relies on. If any is missing we stop early
# with a clear message instead of raising a cryptic KeyError deep in a chart.
REQUIRED_COLUMNS: tuple[str, ...] = (
    "order_id",
    "order_date",
    "country",
    "ship_country",
    "freight",
    "order_total",
    "avg_unit_price",
    "line_items",
)


def load_dataset() -> pd.DataFrame:
    """Load the cleaned orders CSV, parse the date column, and validate schema."""
    if not SOURCE_CSV.exists():
        raise FileNotFoundError(
            f"Dataset not found at {SOURCE_CSV}. "
            "It is the cleaned CSV exported by Part 1 — copy it into part2/data/."
        )

    frame = pd.read_csv(SOURCE_CSV)

    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}. "
            f"Found columns: {list(frame.columns)}"
        )

    # Parse the date column so we can derive time-based features later.
    frame["order_date"] = pd.to_datetime(frame["order_date"], errors="coerce")

    return frame
