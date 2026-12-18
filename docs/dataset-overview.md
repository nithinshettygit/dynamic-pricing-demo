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



# Model input features (23 total):

1. `dept_code`
2. `cat_code`
3. `lag_1`
4. `lag_2`
5. `lag_3`
6. `lag_4`
7. `lag_8`
8. `lag_13`
9. `lag_52`
10. `roll_mean_4`
11. `roll_mean_8`
12. `roll_mean_26`
13. `roll_std_8`
14. `zero_share_13`
15. `n_event_days`
16. `n_snap_days`
17. `wk_sin`
18. `wk_cos`
19. `month`
20. `log_price_ratio`
21. `log_price_vs_max`
22. `log_price_change`
23. `log_ref_price`

# Training target (1):
1 - units – Actual weekly units sold for a particular product/store combination.

Total:
- Model input features: 23
- Training target: 1 (units)