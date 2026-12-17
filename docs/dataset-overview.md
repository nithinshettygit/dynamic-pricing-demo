# M5 Dataset Overview

The project uses only the M5 Forecasting Accuracy dataset. It contains Walmart
daily item sales, store and item metadata, the weekly selling calendar, and
sell prices.

## Source

- Dataset: M5 Forecasting Accuracy
- Storage: Zenodo
- Currency: USD
- Scope: store `CA_1`
- Categories: `FOODS`, `HOBBIES`, and `HOUSEHOLD`
- Minimum series length: 78 weeks

The raw ZIP is downloaded once and converted to a weekly store-item panel.
Weeks without a sell price are retained with `has_price=False` and are removed
from the cleaned training panel according to the cleaning rules.

## Generated fields

The M5 data does not contain
unit costs, inventory, competitor prices, or
product floors and ceilings. 
The project generates seeded synthetic business
context for those fields. These fields are clearly prefixed with `synthetic_`
and are not presented as real observations.



feature-dataset parquet:
The 23 model input features are defined in schema.py:

Recent demand: lag_1, lag_2, lag_3, lag_4, lag_8, lag_13, lag_52
Demand patterns: roll_mean_4, roll_mean_8, roll_mean_26, roll_std_8, zero_share_13
Calendar: wk_sin, wk_cos, month, n_event_days, n_snap_days
Product category codes: cat_code, dept_code
Price relative to history: log_price_ratio, log_price_vs_max, log_price_change, log_ref_price