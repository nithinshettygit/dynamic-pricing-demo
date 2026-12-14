# M5 Scope and Synthetic Business Context

## M5 data and current scope

M5 is the only dataset used by the current training and pricing pipeline. The source data provides sales, selling prices, calendar fields, and real M5 item/store/category identifiers. It does not provide unit cost, inventory on hand, or competitor prices.

The current configuration selects store `CA_1`, source categories `FOODS`, `HOBBIES`, and `HOUSEHOLD`, and products with at least 78 weeks. M5 rows are aggregated from daily sales to weekly `units`, joined with weekly `sell_price`, then cleaned into the product-week panel.

## Simulated taxonomy

The project adds a deterministic, seeded taxonomy for the proof of concept:

- `cat_code`: numeric index into the configured simulated taxonomy.
- `m5_category_code` and `m5_category`: simulated category code/name.
- `simulated_sku`: generated identifier, not a real external SKU.

These labels are assigned deterministically from the item ID and project seed. They are **not a faithful mapping from each real M5 product to a business taxonomy** and must not be interpreted as product ground truth. The original source `cat_id` and `dept_id` remain available separately.

## Synthetic business context

`src/data/synthetic_context.py` generates the per-product business values used in recommendation and backtesting. They are seeded assumptions, not M5 observations:

- `synthetic_unit_cost`: derived from reference price and the configured category cost-ratio range.
- `synthetic_inventory_on_hand`: derived from training-period mean weekly demand and a sampled cover period.
- `synthetic_competitor_price`: generated around the reference price.
- `synthetic_price_floor` and `synthetic_price_ceiling`: generated cost/reference-price guardrails.
- `reference_price`, `train_mean_weekly_units`, `context_basis`, synthetic seed and provenance flags, and a simulated display name.

The configured cost-ratio ranges by **simulated taxonomy label** are HOBBIES `[0.50, 0.70]`, HOUSEHOLD `[0.55, 0.75]`, and FOODS `[0.50, 0.75]`; other labels use the default `[0.50, 0.75]`. The price floor/ceiling multipliers and inventory/competitor assumptions are in `configs/settings.yml`.

The separate offline demo in `src/utils/synthetic.py` generates fully synthetic product-week sales and prices with known elasticities. It is for tests and demonstrations only; its FOODS elasticity assumption (`-1.5`) is not an estimate from real M5 data.

## Use and limitations

- Do not present synthetic cost, stock, competitor, taxonomy, floor, or ceiling values as observed business data.
- Elasticity estimated from M5 is an observational association, not causal evidence.
- Backtested price/revenue/profit changes are counterfactual estimates under the synthetic inputs and model assumptions.
- The project is decision support. Human review is required; it does not push prices to a live system.
