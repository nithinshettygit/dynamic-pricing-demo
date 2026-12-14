# Architecture and Interfaces

## Two-plane design
**Training plane (Google Colab, Drive-backed):** notebooks 01-07 call reusable code in `src/`; outputs land in `data/` and `artifacts/` on Drive. M5 is the training source; the UCI section in notebook 01 is optional and not used by the M5 pipeline.
**Serving plane (local, no retraining, no Colab):** loads the exported active artifact bundle + `settings.yml` + product context -> FastAPI + Streamlit. It can run directly in a Python environment without Docker; recommendation history uses SQLite locally and PostgreSQL is optional.

## Artifact bundle (contract between planes)
```
artifacts/models/<version>/            e.g. v20260101120000_ab12cd3
  demand_model.(json|txt) + demand_model_meta.json   native XGBoost/LightGBM format (no pickles)
  product_state.parquet / product_context.parquet    inference state + (synthetic) business context
  feature_schema.json                  ordered feature names + dtypes (input validation)
  elasticity.parquet                   per product/category estimates + diagnostics flags
  metadata.json                        version, git sha, data hash, seed, train/val/test date ranges, library versions, metrics
  config_snapshot.yml
artifacts/metrics/*.json               validation, evaluation, backtest reports
```
Missing/invalid bundle -> API returns a structured 503 `MODEL_ARTIFACT_UNAVAILABLE` (not a crash); `/health` reports it.

## Module interfaces (fixed now, implemented in later phases)
- `src/data`: ingestion, validation, cleaning, synthetic business context (labelled).
- `src/features`: `build_features(df, cutoff) -> DataFrame`. Only information available before the forecast week (no leakage); time-based splits only.
- `src/models`: `DemandModel.predict(features: DataFrame) -> np.ndarray`; baselines + XGBoost + LightGBM; `ElasticityEstimator.fit/summary`.
- `src/optimization`: `PriceOptimizer.recommend(product_ctx, constraints) -> Recommendation` (candidate grid + SciPy refinement; margin floor, max change, floor/ceiling, competitor band, inventory cap; returns explanation + constraint-violation flags).
- `src/evaluation`: chronological backtest of static vs rule-based vs ML pricing; sensitivity analysis. All uplift labelled **counterfactual estimate**.
- `src/services`: service layer used by `api/` and `dashboard/`; repository for SQLite or PostgreSQL history; approval workflow (`pending -> approved|rejected`). Nothing pushes prices anywhere.

## Leakage and causality rules
1. Chronological train/val/test; lag/rolling features computed with shift; scalers fit on train only.
2. Candidate-price demand curves are *model predictions under observational data*. UI/API label them "model-estimated, not causal" and show elasticity diagnostics.
3. Any counterfactual revenue/profit statement carries its assumption set (synthetic cost, inventory, price-response).

## Implementation status
All phases are implemented (see README). Current configured M5 scope is store `CA_1`, categories `FOODS`, `HOBBIES`, and `HOUSEHOLD`, with a 78-week minimum. Notebook visualization cells provide review plots for cleaning retention, feature completeness, model accuracy, elasticity, backtest sensitivity, and an example recommendation.

## Phase plan
1 Ingestion + validation (this delivery) -> 2 cleaning/EDA + taxonomy -> 3 features + synthetic context -> 4 demand models -> 5 elasticity -> 6 optimizer + backtest -> 7 evaluation/export -> 8 API -> 9 dashboard + local SQLite (optional Docker/Postgres/MLflow) -> 10 optional bandit sim.
