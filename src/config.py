"""
config.py
---------
Single source of truth for every path and tunable constant in the Part 2
statistical-EDA pipeline. Centralising these here keeps the analysis modules
free of magic numbers and lets a grader relocate the project by editing one file.
"""

from __future__ import annotations

from pathlib import Path

# part2/src/config.py -> parents[1] is the part2/ project root.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = PROJECT_ROOT / "data"
OUTPUT_DIR: Path = PROJECT_ROOT / "output"

# Input dataset: the cleaned single flat table exported from Part 1.
SOURCE_CSV: Path = DATA_DIR / "orders_dataset.csv"

# The four required chart artefacts.
CHART_HEATMAP: Path = OUTPUT_DIR / "01_correlation_heatmap.png"
CHART_SCATTER: Path = OUTPUT_DIR / "02_scatter_freight_vs_total_by_bucket.png"
CHART_BARPLOT: Path = OUTPUT_DIR / "03_avg_order_total_by_country.png"
CHART_DISTPLOT: Path = OUTPUT_DIR / "04_order_total_distribution.png"

# --- Analysis constants (named, not magic numbers) ---
SIGNIFICANCE_LEVEL: float = 0.05          # alpha for the hypothesis test
PERCENTILE_OF_INTEREST: float = 90.0       # 90th percentile in descriptive stats
RANDOM_SEED: int = 42                      # reproducible sampling where needed

# Bucket edges for order-value segmentation (used by the .apply() function).
# Left-inclusive, right-exclusive except the final unbounded bucket.
ORDER_VALUE_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("Low",    0.0,       10_000.0),
    ("Medium", 10_000.0,  30_000.0),
    ("High",   30_000.0,  50_000.0),
    ("Premium", 50_000.0, float("inf")),
)


def ensure_output_dir() -> None:
    """Create the output/ directory if it does not yet exist."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
