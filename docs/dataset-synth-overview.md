
This project uses the **M5 Walmart Forecasting dataset** from Zenodo.

Key data:

- Historical daily unit sales.
- 30,490 store-item combinations.
- 10 stores across 3 states.
- Product categories, departments, and item identifiers.
- Store calendars with holidays and SNAP events.
- Weekly selling prices.

The project initially uses:

- Store: `CA_1`
- Categories: `HOBBIES` and `HOUSEHOLD`
- United States dollars
- 78 weeks minimum per product

This is not original rehabilitation or retail-domain data. HOBBIES and HOUSEHOLD records receive simulated category labels for testing the workflow.

## Preprocessing Performed

### 1. Dataset Acquisition

- Downloaded the M5 ZIP archive.
- Verified it using the MD5 checksum.
- Extracted:
  - `sales_train_evaluation.csv`
  - `calendar.csv`
  - `sell_prices.csv`

### 2. Daily-to-Weekly Conversion

- Aggregated daily sales into 7-day sales units.
- Converted calendar `d_*` columns into `week_start`.
- Matched selling prices by store, item, and week.
- Marked weeks with no recorded price as `has_price=False`.

### 3. Product Scope Filtering

The project selected:

- Only store `CA_1`.
- Only `HOBBIES` and `HOUSEHOLD`.
- Products with at least 78 complete weeks.

Rows were removed only for:

- Missing prices.
- Partial calendar weeks.
- Negative sales.
- Non-positive prices.
- Series shorter than 78 weeks.

### 4. Leakage-Safe Feature Creation

All historical features use prior observations only.

Examples include:

- Lagged sales.
- Rolling sales averages.
- Previous week demand.
- Previous price.
- Maximum and average historical price.
- Calendar events.
- SNAP indicators.
- Seasonal values.

Price and sales values from the prediction target week were never used to calculate historical features.

### 5. Chronological Dataset Splits

Data was divided chronologically:

- 70% training.
- 15% validation.
- 15% testing.

The test period was never used for model selection.

### 6. Demand Modeling

Two models were trained:

- XGBoost
- LightGBM

Both use Poisson-style demand modeling. Higher predicted demand or lower price does not override monotonic price behavior: configured monotonic constraints prevent higher prices from raising predicted demand.

Validation WAPE selected the final model.

### 7. Elasticity Estimation

The project estimated:

- Product-level elasticity.
- Category pooled elasticity.
- Global fallback elasticity.
- Conservative default elasticity.

Elasticity is estimated from observational sales and price data. It is not treated as a causal effect.

Insufficient price variation produces a category, global, or default fallback.

### 8. Synthetic Business Context

M5 provides sales, prices, and calendar information but no actual:

- Cost
- Inventory
- Competitor price
- Profit margin

The project generated synthetic values using a fixed seed:

- Unit cost.
- Inventory on hand.
- Competitor price.
- Price floor.
- Price ceiling.

These values are clearly labeled `synthetic_*` and are not treated as real business data.

### 9. Model Export

The bundle contains:

- Trained demand model.
- Elasticity estimates.
- Product state.
- Synthetic product context.
- Feature schema.
- Metrics.
- Configuration snapshot.
- Optional backtest summary.

## Important Limitations

- M5 demand and prices are real public data.
- Costs and inventory are synthetic.
- Taxonomy labels are simulated.
- Elasticity measures association, not causality.
- Backtest profit is counterfactual rather than observed.
- The system should be used for analysis and decision support, not automatic real-price changes.