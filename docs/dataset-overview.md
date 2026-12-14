# Dataset Overview

## M5 Walmart (primary)

The primary source is M5: daily Walmart item sales, weekly item/store prices, and calendar information. The configured scope is store `CA_1` and source categories `FOODS`, `HOBBIES`, and `HOUSEHOLD`; prices are USD.

### Source CSVs

- **`sales_train_evaluation.csv`** (or `sales_train_validation.csv` fallback): item/store identifiers (`item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`) and daily unit-sales columns (`d_1`, `d_2`, ...).
- **`sell_prices.csv`**: `store_id`, `item_id`, `wm_yr_wk`, `sell_price` — weekly selling price for each item/store.
- **`calendar.csv`**: maps day IDs to dates and weeks (`d`, `date`, `wm_yr_wk`); also supplies weekday/month/year, event fields, and state SNAP flags.

The source CSVs are read-only; the pipeline does not add columns to them.

### Columns added and outputs

[`build_weekly_panel`](../src/data/m5_ingestion.py) aggregates daily `d_*` sales into weekly `units`, adds `week_start` and `days_in_week` from the calendar, joins `sell_price`, and adds `has_price` to flag weeks with a price. It writes `data/processed/m5_weekly_panel.parquet`; validation results go to `artifacts/metrics/01_m5_validation_report.json`.

[`clean_m5_panel`](../src/data/m5_cleaning.py) filters by configured store/category and data-quality rules, then adds or derives:

- `product_id`: `item_id` plus `store_id`.
- `price`: renamed from `sell_price`; `units` remains the weekly target.
- `dept_code`: numeric mapping from `dept_id`.
- `cat_code`, `m5_category_code`, `m5_category`, `simulated_sku`: deterministic **simulated taxonomy** fields assigned to each item. These are project labels, not real SKUs.

The cleaned output is `data/processed/m5_clean.parquet`.

### Model features

[`build_state_features`](../src/features/builder.py) and [`compute_price_features`](../src/features/price_features.py) create the model inputs listed in [`schema.py`](../src/features/schema.py):

- **Demand history:** `lag_1`, `lag_2`, `lag_3`, `lag_4`, `lag_8`, `lag_13`, `lag_52`, `roll_mean_4`, `roll_mean_8`, `roll_mean_26`, `roll_std_8`, `zero_share_13`.
- **Calendar/product:** `wk_sin`, `wk_cos`, `month`, `n_event_days`, `n_snap_days`, `cat_code`, `dept_code`.
- **Price response:** `log_price_ratio`, `log_price_vs_max`, `log_price_change`, `log_ref_price`.

Supporting price-state columns `prev_price`, `ref_price` (previous 26-week median), and `max_price_52` (previous 52-week maximum) are also created. Historical features use prior weeks to avoid leakage. The complete feature table is written to `data/features/m5_features.parquet`.

M5 has no real cost, inventory, or competitor-price columns. [`generate_business_context`](../src/data/synthetic_context.py) adds clearly labelled fields such as `synthetic_unit_cost`, `synthetic_inventory_on_hand`, `synthetic_competitor_price`, `synthetic_price_floor`, and `synthetic_price_ceiling`; it writes `data/processed/synthetic_business_context.parquet`. The synthetic **FOODS taxonomy-label** cost-ratio assumption is 0.50–0.75; the offline demo uses a known FOODS elasticity of -1.5. Neither is an empirical estimate from M5. M5 price-response estimates are observational, not causal.

The context output also includes `reference_price`, `train_mean_weekly_units`, `context_basis`, `is_synthetic_business_context`, `is_simulated_mapping`, `synthetic_seed`, and `simulated_name`. All business-context values are generated, not measured from M5.

## UCI Online Retail II (optional validation)

The download is a ZIP containing a workbook with invoice-line records and canonical fields `Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, and `Country`. Ingestion normalizes legacy column aliases, combines workbook sheets, and adds `SourceSheet`. The data remains in GBP. This separate validation path does not feed the M5 training/pricing pipeline; Notebook 1's UCI section can be skipped for an M5-only run.

## Olist (not currently integrated)

Olist is listed as a possible manual secondary validation source, but this repository has no Olist ingestion, cleaning, or feature generation. No Olist-derived columns are added.

## Synthetic demo data

Tests and the offline demo can generate a product-week panel directly in [`make_synthetic_panel`](../src/utils/synthetic.py), without source CSVs. Its columns are `product_id`, `item_id`, `store_id`, `state_id`, `dept_id`, `cat_id`, `dept_code`, `cat_code`, `m5_category_code`, `m5_category`, `simulated_sku`, `wm_yr_wk`, `week_start`, `units`, and `price`. The business-context fields above are generated separately. This data is for software testing and demonstration—not observed retail evidence.

For source selection, see the [dataset settings](../configs/settings.yml) and [dataset strategy](./DATASET_STRATEGY.md). The active model's evaluation snapshot is in [model conclusions](./model-conclusions.md).
