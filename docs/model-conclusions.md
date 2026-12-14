# Model Conclusions — Active M5 Bundle

Snapshot source: `artifacts/models/latest.txt` -> `v20261214122027_38d6ec5`, exported 2026-12-14. The bundle records LightGBM as the selected model, with the current configured scope (`CA_1`, FOODS/HOBBIES/HOUSEHOLD), 2,967 products, and 277 weekly periods. The evaluation metrics below are from this bundle's metadata, not necessarily from older top-level report files in `artifacts/metrics/`.

## Forecast results

1. **Selected model:** LightGBM was selected using validation WAPE. Aggregate WAPE was **31.15% train**, **35.08% validation**, and **33.61% test**.

2. **Category test WAPE:** **33.10% FOODS**, **34.10% HOBBIES**, and **33.64% HOUSEHOLD**. Category results are similar, with HOBBIES somewhat higher error.

## Elasticity diagnostics

3. **Price variation:** **649 of 2,967 products** met the estimator's sufficient-variation diagnostic. The bundle contains **464 product-shrunk** and **2,503 category-pooled** final estimates.

4. **Observed association:** Median final elasticity was **-0.916 overall**; category medians were **-0.916 FOODS**, **-1.162 HOBBIES**, and **-0.775 HOUSEHOLD**. **2,733 estimates are low-confidence** and 234 are medium-confidence. These are observational associations, not causal effects.

## Pricing and deployment interpretation

5. In the bundled backtest, ML vs. static is **+13.46% revenue** (95% interval: +12.49% to +14.37%) and **+32.66% profit** (95% interval: +31.19% to +33.99%). These are **counterfactual estimates** based on synthetic costs, inventory, competitor prices, and modeled demand—not observed business gains.
6. This is a decision-support POC only. Replace synthetic context with validated business inputs and test pricing policies experimentally before commercial use. Recommendations still require human approval.

Notebook visualization cells added after this bundle was exported should be rerun in Colab to capture current plots and outputs. Older per-stage files in `artifacts/metrics/` may reflect an earlier scope; use the active bundle metadata and bundled backtest for the figures above.