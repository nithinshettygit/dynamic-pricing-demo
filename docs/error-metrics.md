# Forecast Error Metrics

This note explains the demand-forecast scores reported by Notebook 4 and the active model bundle. The active snapshot is `v20261214122027_38d6ec5` (LightGBM, exported 2026-12-14), evaluated on weekly M5 product demand (`units`).

## What the scores mean

All three metrics compare the forecast, `prediction`, with observed weekly units, `actual`. **Lower is better.**

- **MAE — Mean Absolute Error**
  - Formula: `mean(abs(actual - prediction))`
  - Meaning: average absolute miss, in units per product-week. An MAE of 3.44 means forecasts differ from actual demand by about 3.44 units per row on average; it does not mean every product misses by that amount.
  - Large misses count linearly.

- **RMSE — Root Mean Squared Error**
  - Formula: `sqrt(mean((actual - prediction) ** 2))`
  - Meaning: error in the same units as demand, but squaring errors makes large misses count more heavily. RMSE is therefore usually at least as large as MAE.

- **WAPE — Weighted Absolute Percentage Error**
  - Formula: `sum(abs(actual - prediction)) / sum(abs(actual)) * 100`
  - Meaning: total absolute forecast error as a share of total actual units. A WAPE of 33.61% means the sum of absolute errors is 33.61% of total observed units in that evaluated set.
  - It is volume-weighted: high-volume products influence aggregate WAPE more than low-volume products. It is **not** “33.61% of products are wrong,” nor does it mean the forecast is “66.39% accurate.”
  - If total actual demand is zero, WAPE is undefined; the implementation returns `NaN`.

The implementations are in [`src/models/metrics.py`](../src/models/metrics.py).

## Active bundle scores

The active model was selected by **validation WAPE**. Test data was not used for model selection. These overall scores are from the active bundle's `metadata.json`:

| Split | MAE (units / product-week) | RMSE (units / product-week) | WAPE | Rows |
|---|---:|---:|---:|---:|
| Train | 3.802 | 8.107 | 31.15% | 405,267 |
| Validation | 3.588 | 8.354 | 35.08% | 124,306 |
| Test | 3.438 | 7.416 | 33.61% | 124,614 |

The data is split chronologically: training ends 2014-10-04; validation ends 2015-07-25; the test period follows and ends 2016-05-14. Validation WAPE is the model-selection score; the test score is a held-out evaluation. A lower test score than validation can happen because the periods have different demand and error distributions.

### Category test results

| Project category label | MAE (units / product-week) | WAPE | Rows |
|---|---:|---:|---:|
| FOODS | 3.434 | 33.10% | 41,118 |
| HOBBIES | 3.455 | 34.10% | 41,034 |
| HOUSEHOLD | 3.425 | 33.64% | 42,462 |

These are grouped by the project’s **simulated taxonomy labels**, not a verified external product taxonomy.

## Aggregate versus product-level error

The test aggregate WAPE is **33.61%**. The bundle also reports product-level WAPE, calculated separately for each product over the test period and then summarized:

- Median product WAPE: **46.14%**
- 90th-percentile product WAPE: **92.55%**
- Products with positive total test demand: **2,965 of 2,967**

The product-level median can be higher than aggregate WAPE because many products have low or intermittent demand. A few products with larger sales volumes can dominate the aggregate WAPE, while the median gives each product equal weight. Products with zero total actual demand are excluded from product-level WAPE because its denominator would be zero.

## What these scores do and do not show

These scores measure **demand forecasts at observed test-week prices**. They do not measure whether a price recommendation is profitable, whether estimated elasticity is causal, or whether the business will achieve a revenue/profit improvement.

Backtest revenue/profit changes are separate, model-based **counterfactual estimates** using synthetic cost, inventory, and competitor-price inputs. See the active bundle’s `backtest_summary.json` and [`docs/model-conclusions.md`](./model-conclusions.md); do not interpret those estimates as forecast error scores or observed business gains.
