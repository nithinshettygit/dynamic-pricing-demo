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

The M5 data does not contain unit costs, inventory, competitor prices, or
product floors and ceilings. The project generates seeded synthetic business
context for those fields. These fields are clearly prefixed with `synthetic_`
and are not presented as real observations.
