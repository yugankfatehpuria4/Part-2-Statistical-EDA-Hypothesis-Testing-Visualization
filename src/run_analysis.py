"""
run_analysis.py
---------------
One command that runs the full Part 2 pipeline end to end:

  1. load + validate the dataset
  2. EDA Tasks 1-7 (inspection, NumPy, descriptives, features, pivots, buckets,
     correlation)
  3. hypothesis test (Tasks 8-9)
  4. four visualizations (Task 10)

Run from the project root:  python src/run_analysis.py
"""

from __future__ import annotations

from data_loader import load_dataset
from eda import run_eda
from hypothesis_test import run_hypothesis_test
from visualize import make_all_charts


def main() -> None:
    banner = lambda title: print("\n" + "#" * 78 + f"\n# {title}\n" + "#" * 78)

    banner("LOAD DATASET")
    frame = load_dataset()
    print(f"Loaded {len(frame):,} rows x {frame.shape[1]} columns.")

    banner("EXPLORATORY DATA ANALYSIS (Tasks 1-7)")
    frame, results = run_eda(frame)

    banner("HYPOTHESIS TEST (Tasks 8-9)")
    run_hypothesis_test(frame)

    banner("VISUALIZATIONS (Task 10)")
    make_all_charts(frame, results["correlation"]["matrix"])

    banner("ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
