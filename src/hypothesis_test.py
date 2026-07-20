"""
hypothesis_test.py
------------------
Frame and run a hypothesis test on a specific business claim (Part 2 Tasks 8-9).

Business claim
--------------
"Orders shipped to Germany have a different mean order_total than orders shipped
to Brazil." These are the two highest-volume shipping destinations in the data,
so a difference (or its absence) is commercially meaningful for regional pricing.

  H0 (null)       : mean(order_total | Germany) == mean(order_total | Brazil)
  H1 (alternate)  : mean(order_total | Germany) != mean(order_total | Brazil)
  Significance    : alpha = 0.05  (two-sided)

Test choice: a two-sample (independent) t-test, because we compare the means of
two independent groups. We use Welch's t-test (equal_var=False) so the result is
valid even if the two groups have unequal variances.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import SIGNIFICANCE_LEVEL

GROUP_COLUMN = "ship_country"
VALUE_COLUMN = "order_total"
GROUP_A = "Germany"
GROUP_B = "Brazil"


def _check_assumptions(sample_a: np.ndarray, sample_b: np.ndarray) -> None:
    """Lightweight assumption checks (a one-line skew comment is sufficient)."""
    print("\n[Task 9] Assumption checks:")
    print(f"  Independence: the two groups are distinct shipping destinations "
          f"with no shared orders -> observations are independent.")
    for name, sample in ((GROUP_A, sample_a), (GROUP_B, sample_b)):
        skew = stats.skew(sample)
        note = "approximately symmetric" if abs(skew) < 0.5 else "some skew"
        print(f"  Normality (informal): {name} n={sample.size:,}, "
              f"skew={skew:.2f} ({note}); with n this large the CLT makes the "
              f"t-test robust to mild non-normality.")


def run_hypothesis_test(frame: pd.DataFrame) -> dict:
    print("\n" + "=" * 78)
    print("HYPOTHESIS TEST")
    print("=" * 78)
    print(f"  Claim : mean {VALUE_COLUMN} differs between {GROUP_A} and {GROUP_B}")
    print(f"  H0    : mean({GROUP_A}) == mean({GROUP_B})")
    print(f"  H1    : mean({GROUP_A}) != mean({GROUP_B})")
    print(f"  alpha : {SIGNIFICANCE_LEVEL}")

    sample_a = frame.loc[frame[GROUP_COLUMN] == GROUP_A, VALUE_COLUMN].to_numpy()
    sample_b = frame.loc[frame[GROUP_COLUMN] == GROUP_B, VALUE_COLUMN].to_numpy()

    if sample_a.size < 2 or sample_b.size < 2:
        raise ValueError(
            f"Not enough data: {GROUP_A} n={sample_a.size}, {GROUP_B} n={sample_b.size}"
        )

    _check_assumptions(sample_a, sample_b)

    # Welch's two-sample t-test (does not assume equal variances).
    t_stat, p_value = stats.ttest_ind(sample_a, sample_b, equal_var=False)

    reject = p_value < SIGNIFICANCE_LEVEL
    decision = "REJECT H0" if reject else "FAIL TO REJECT H0"

    print(f"\n  {GROUP_A}: mean={sample_a.mean():.2f}, n={sample_a.size:,}")
    print(f"  {GROUP_B}: mean={sample_b.mean():.2f}, n={sample_b.size:,}")
    print(f"  t-statistic = {t_stat:.4f}")
    print(f"  p-value     = {p_value:.4g}")
    print(f"  Decision    : {decision} at alpha={SIGNIFICANCE_LEVEL}")
    print(f"  Meaning     : the mean order totals for the two destinations "
          f"{'differ significantly' if reject else 'are not significantly different'}.")

    return {
        "group_a": GROUP_A,
        "group_b": GROUP_B,
        "mean_a": float(sample_a.mean()),
        "mean_b": float(sample_b.mean()),
        "n_a": int(sample_a.size),
        "n_b": int(sample_b.size),
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "reject": bool(reject),
        "decision": decision,
    }
