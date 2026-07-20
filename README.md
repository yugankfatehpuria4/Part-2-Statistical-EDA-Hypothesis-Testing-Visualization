# Part 2 — Statistical EDA, Hypothesis Testing & Visualization

A reproducible statistical-analysis pipeline over a cleaned orders dataset. It
performs exploratory data analysis with Pandas and NumPy, tests a specific
business claim with SciPy, and communicates the findings through four labelled
visualizations.

**Dataset:** the cleaned single flat table exported by **Part 1**
(`orders_customer_cleaned.csv`, renamed to `data/orders_dataset.csv` here).
It has **16,282 rows**, **11 columns**, a parsed date column (`order_date`), and
a mix of numeric and categorical fields — satisfying the Part 2 size
constraints. Part 2 is graded independently and works on this single flat table
(the Part 1 multi-table key relationship does not apply here).

Underlying source: Northwind SQLite build by `jpwhite3` (MIT License) —
<https://github.com/jpwhite3/northwind-SQLite3>.

---

## 1. What this code does

| Task | Module / function | Output |
|------|-------------------|--------|
| 1 Initial inspection | `eda.inspect` | `df.info()` + `df.describe(include='all')` |
| 2 NumPy fundamentals | `eda.numpy_fundamentals` | ndarray conversion, vectorized op, 2-condition Boolean filter |
| 3 Descriptive stats | `eda.descriptive_statistics` | mean/median/std/var/p90 via NumPy for 2 columns |
| 4 Feature engineering | `eda.engineer_features` | `freight_ratio`, `value_per_line` |
| 5 Grouped analysis | `eda.grouped_analysis` | 2 pivot tables + 1 multi-agg `groupby().agg()` |
| 6 Bucket segmentation | `eda.segment_by_value` | `value_bucket` column via `.apply()` |
| 7 Correlation | `eda.correlation_analysis` | Pearson matrix + highest/lowest pair |
| 8–9 Hypothesis test | `hypothesis_test.run_hypothesis_test` | two-sample t-test, decision |
| 10 Visualizations | `visualize.make_all_charts` | four `.png` charts |
| 11 Story | this README, §8 | 3 insight → recommendation pairs |

---

## 2. How to run it

From the project root (`part2/`):

```bash
pip install -r requirements.txt
python src/run_analysis.py          # macOS/Linux: use python3 if python is unset
```

This runs everything and writes the four charts to `output/`. Each stage is also
independently importable for debugging (`data_loader`, `eda`, `hypothesis_test`,
`visualize`).

---

## 3. Folder structure

```
part2/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── config.py              # paths + tunable constants (no magic numbers)
│   ├── data_loader.py         # load + validate + parse dates
│   ├── eda.py                 # Tasks 1-7
│   ├── hypothesis_test.py     # Tasks 8-9
│   ├── visualize.py           # Task 10 (four charts)
│   └── run_analysis.py        # one-command orchestrator
├── data/
│   └── orders_dataset.csv     # cleaned input from Part 1
└── output/
    ├── 01_correlation_heatmap.png
    ├── 02_scatter_freight_vs_total_by_bucket.png
    ├── 03_avg_order_total_by_country.png
    └── 04_order_total_distribution.png
```

---

## 4. Descriptive statistics (Task 3, from the actual run)

Computed with NumPy for two numeric columns:

| Column | Mean | Median | Std | Variance | 90th pct |
|--------|------|--------|-----|----------|----------|
| freight | 248.59 | 245.25 | 148.97 | 22,193.33 | 454.00 |
| order_total | 27,538.79 | 27,013.56 | 17,725.56 | 314,195,600 | 51,962.52 |

Also demonstrated in Task 2: freight converted to an ndarray, a vectorized +10%
surcharge across the whole array (no loop), and a Boolean-indexed filter
`(freight >= 50) & (freight <= 150)`.

---

## 5. Bucket segmentation (Task 6)

`value_bucket` is derived from `order_total` via `.apply()` using edges defined
once in `config.ORDER_VALUE_BUCKETS`:

| Bucket | Range | Count |
|--------|-------|-------|
| Low | 0 – 10k | 3,517 |
| Medium | 10k – 30k | 5,444 |
| High | 30k – 50k | 5,233 |
| Premium | 50k+ | 2,088 |

---

## 6. Correlation analysis (Task 7)

The Pearson matrix is computed across all numeric columns.

- **Highest |correlation| pair:** `freight` & `line_items` = **0.989**
- **Lowest |correlation| pair:** `freight` & `avg_unit_price` = **0.021**

**Diagonal handling:** the diagonal (a column with itself = 1.0) is excluded by
only scanning the strict upper triangle (`j > i`), so no self-pair can be
selected.

**Tie handling:** pairs are sorted by absolute correlation with Python's stable
sort, so any tie is broken deterministically by original column order. No tie
occurred at the extremes in this run.

**NaN handling:** a zero-variance column would yield an undefined (NaN)
correlation; such pairs are skipped and the offending columns reported. In this
run there were **no zero-variance columns**, so no NaN correlations arose.

> Note: the very high `freight`–`line_items`/`order_total` correlations are a
> real property of this Northwind build, where freight scales with order size.
> They are reported as computed, not adjusted.

---

## 7. Hypothesis test (Tasks 8–9)

**Business claim:** orders shipped to **Germany** have a different mean
`order_total` than orders shipped to **Brazil** (the two highest-volume
destinations).

- **H0:** mean(order_total | Germany) = mean(order_total | Brazil)
- **H1:** mean(order_total | Germany) ≠ mean(order_total | Brazil)
- **Significance level:** α = 0.05 (two-sided)
- **Test used:** two-sample independent t-test, **Welch's variant**
  (`equal_var=False`) so it stays valid under unequal variances.

**Assumptions checked (Task 9):**
- *Independence:* Germany and Brazil are distinct destinations with no shared
  orders → observations are independent.
- *Normality (informal):* Germany skew ≈ 0.18, Brazil skew ≈ 0.15 (both roughly
  symmetric); with n ≈ 2,193 and 1,683 the Central Limit Theorem makes the
  t-test robust to mild non-normality. A one-line skew check is sufficient here.

**Result (from the actual run):**

| | Germany | Brazil |
|--|---------|--------|
| mean order_total | 26,946.99 | 27,480.76 |
| n | 2,193 | 1,683 |

- **t-statistic = −0.9391**
- **p-value = 0.3477**
- **Decision: FAIL TO REJECT H0** at α = 0.05.

**Interpretation:** the mean order totals for the two destinations are **not
significantly different** — the ~534-unit gap is well within sampling noise.

---

## 8. Story: insight → recommendation (Task 11)

1. **Insight:** `freight` correlates almost perfectly with `line_items`
   (r = **0.989**) and with `order_total` (r = **0.971**) — freight is driven
   almost entirely by order size, not destination.
   **Recommendation:** move from flat per-order shipping fees to a
   **per-line-item / per-value freight model**, since size is the true cost
   driver; this aligns charged freight with actual cost.

2. **Insight:** the Germany-vs-Brazil t-test fails to reject H0 (p = **0.3477**);
   mean order values are statistically indistinguishable across the two biggest
   markets (26,947 vs 27,481).
   **Recommendation:** do **not** run separate regional pricing tiers for these
   markets — a single unified pricing/marketing strategy is justified, freeing
   budget that would otherwise fund unwarranted localization.

3. **Insight:** **45%** of orders (7,321 of 16,282) fall in the High/Premium
   buckets (order_total ≥ 30k), while only 3,517 are Low (< 10k).
   **Recommendation:** concentrate loyalty and account-management effort on the
   High/Premium segment, which represents the bulk of revenue, and design
   **up-sell nudges** to move Medium-bucket orders (5,444 of them) upward.

---

## 9. Acceptance-criteria checklist

- [x] Runs end-to-end without errors; prints `df.info()`, `df.describe(include='all')`, NumPy statistics, and the correlation matrix.
- [x] Vectorized NumPy operation and the two-condition Boolean-indexed filter are both present with printed output.
- [x] At least two pivot tables and one multi-aggregation `groupby().agg()` call present.
- [x] Bucket-segmentation function applied via `.apply()`; new column visible in a `head()` printout.
- [x] Highest/lowest correlation pair identified excluding the diagonal; tie and NaN handling documented.
- [x] Hypothesis (H0/H1), test used, assumptions checked, test statistic, p-value, and reject/fail-to-reject decision all stated.
- [x] All four `.png` visualizations exist, each with a title and labelled axes.
- [x] README contains three insight → recommendation pairs, each citing a specific computed number.

---

## 10. Design decisions & future improvements

**Design decisions**
- *Separation of concerns:* loading, EDA, testing, and plotting are separate
  modules; `run_analysis.py` wires them so the dataset is transformed once.
- *No magic numbers:* alpha, percentile, bucket edges, and the random seed live
  in `config.py`.
- *Headless plotting:* Matplotlib's `Agg` backend is selected so charts render
  on a server with no display.
- *Fail-fast validation:* `data_loader` checks required columns and raises a
  clear error rather than failing deep inside a chart.

**Future improvements**
- Add a formal normality test (Shapiro/Anderson) and a non-parametric fallback
  (Mann–Whitney U) when normality is doubtful.
- Add `pytest` unit tests for the bucket function and correlation-pair selection.
- Parameterise the hypothesis-test groups via CLI arguments.

---

*Dataset credit: Northwind SQLite build by jpwhite3 (MIT License).*
