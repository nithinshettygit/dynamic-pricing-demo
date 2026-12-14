# Dynamic Pricing Engine (POC)

ML-powered **decision support** for M5-based products: predicts demand at candidate prices, estimates elasticity, optimises profit/revenue under business constraints, explains every recommendation, backtests against static and rule-based pricing, and serves everything through a local FastAPI + Streamlit app. **It never changes real prices; every recommendation needs explicit human approval.**

## Read this first: what is real and what is not
| Item | Status |
|---|---|
| Sales, prices, calendar | **Real** public data: M5 (Walmart, USD) as primary, UCI Online Retail II (GBP) as secondary |
| Product taxonomy (M5 Hobbies and Household categories) | **Simulated** labels derived from M5 category information. Not external SKUs |
| Unit cost, inventory, competitor price, floors/ceilings | **Synthetic**, seeded, columns prefixed `synthetic_` |
| Elasticity | Observational **association**, not causal (price changes are mostly promotions) |
| Backtest revenue/profit changes | **Counterfactual model estimates**, not observed gains |

Details: `docs/DATASET_STRATEGY.md`, `docs/ARCHITECTURE.md`. Adapting to real domain data means replacing the cleaned panel + business context; the rest is reusable.

## Architecture in one picture
```
Colab (heavy)                                   Local (light, no retraining)
01 ingest/validate -> 02 clean/EDA -> 03 features -> 04 train -> 05 elasticity
   -> 06 optimise/backtest -> 07 export  ==>  artifacts/models/<version>/  ==>  FastAPI + Streamlit + PostgreSQL
```
Notebooks are thin wrappers over `src/` (`python -m src.pipeline`), so the same code is the optional CPU path.

## Repository layout
`src/data` ingestion, validation, cleaning, taxonomy, synthetic context · `src/features` leakage-safe features · `src/models` demand models, elasticity, artifact bundles · `src/optimization` constraints, optimiser, demand curves, rules, explanations · `src/evaluation` backtest, sensitivity, bandit simulation · `src/services` service layer + history/approval repository · `api/` FastAPI · `dashboard/` Streamlit · `notebooks/` Colab · `configs/settings.yml` · `tests/`

## 1. Train in Google Colab (primary)
1. Put the repo on GitHub (set `REPO_URL` in each notebook's setup cell) **or** copy `src/` and `configs/` into `MyDrive/dynamic-pricing/`.
2. Run notebooks **in order** 01 → 07 (Runtime: CPU is enough; XGBoost GPU is optional via `models.use_gpu`).
   - 01 downloads M5 from Zenodo (md5-verified) and builds the weekly panel; validates it (price-variation diagnostics).
   - 02 clean + EDA · 03 features + synthetic context · 04 models · 05 elasticity · 06 backtest + sensitivity (+ optional bandit sim) · 07 export.
3. Download the exported version folder (notebook 07 zips it) and place it in `artifacts/models/<version>/`, with `artifacts/models/latest.txt` containing the version name.

All outputs persist on Drive (`data/`, `artifacts/`). Seeds are fixed (`project.random_seed`).

**Optional lightweight CPU path** (no Colab): `python -m src.pipeline --stage all` (set `scope.max_items_per_category: 300` in settings for speed). Stage by stage: `clean|features|train|elasticity|backtest|export`.

## 2. Run locally
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# No Colab bundle yet? Build a SYNTHETIC demo bundle (offline, ~30 s) to try the app:
python -m src.pipeline --stage demo
uvicorn api.main:app --reload            # http://localhost:8000/docs
streamlit run dashboard/app.py           # http://localhost:8501
```
**Docker (PostgreSQL + API + dashboard):** `docker compose up --build` (API :8000, dashboard :8501, Postgres :5432). Add `--profile mlflow` for MLflow (:5000; set `RDP_MLFLOW_URI`). If PostgreSQL is unreachable the app falls back to SQLite (`artifacts/history.sqlite`) and says so in `/health`.
Missing/invalid model bundle => `/health` reports `degraded`; other endpoints return a structured `503 MODEL_ARTIFACT_UNAVAILABLE`.

## 3. API
| Endpoint | Purpose |
|---|---|
| `GET /health` | status, model version, DB backend |
| `GET /products`, `GET /products/{id}` | catalog (simulated taxonomy, synthetic context) |
| `POST /pricing/recommend` | constrained recommendation + explanation (saved as *pending*) |
| `POST /pricing/batch` | many products at once |
| `POST /pricing/simulate` | demand/revenue/profit curves, optional `evaluate_price` |
| `GET /pricing/history` | stored recommendations |
| `POST /pricing/history/{id}/decision` | approval workflow (records only; never changes prices) |
| `GET /model/metrics` | demand metrics, elasticity summary, backtest, caveats |

```bash
curl -X POST localhost:8000/pricing/recommend -H 'content-type: application/json' \
  -d '{"product_id":"<id from /products>","constraints":{"min_margin_pct":0.2,"max_price_change_pct":0.08},
       "overrides":{"unit_cost":12.5,"inventory":40},"include_curve":false}'
```
Errors are `{"error": {"code", "message", "details"}}`.

## Methodology (short)
- **Demand:** moving-average baseline vs XGBoost vs LightGBM, Poisson objective, chronological train/val/test, model chosen on validation WAPE; test never used for selection. Price features are **monotone-constrained** (higher price never raises predicted demand).
- **Leakage control:** all history features use `shift(1)`; reference/max/previous price are history-only; verified by tests that mutate future data.
- **Elasticity:** log-log, product fixed effects, event/SNAP/seasonality controls, cluster-robust SEs, empirical-Bayes shrinkage to category; products without enough price variation are flagged and fall back to category/global/default (labelled).
- **Optimisation:** feasible interval from min margin `(p-c)/p`, max change, floor/ceiling, competitor band, rounded inward to the price grid; candidate grid + SciPy bounded refinement; sales capped by inventory; ties go to the current price. Infeasible cases hold the price and are reported, not hidden. Demand modes: `ml`, `elasticity`, `hybrid` (ML curve, elasticity-anchored fallback when the ML curve is uninformative).
- **Backtest:** chronological; static vs rule-based vs ML under the same model "world"; revenue, profit, margin, inventory turnover, violations, bootstrap CIs; sensitivity grid over synthetic cost / inventory / price-response.

## Tests
`python -m pytest -q` covers constraints and optimiser (including an analytic isoelastic optimum), leakage, feature consistency, monotonicity, model round-trip, elasticity recovery on data with known elasticity, end-to-end pipeline, services, API and degraded mode.

## Troubleshooting
- *Zenodo md5 mismatch / URL error:* check the record page (DOI in settings), delete the partial zip, or set `datasets.m5.md5: null` after verifying manually.
- *Bundle loads but fails after moving machines:* models use native XGBoost/LightGBM formats; check `metadata.json -> libraries` for version drift. A schema change in `src/features/schema.py` requires re-export.
- *Few products have price variation:* see `01_m5_validation_report.json` and notebook 05; widen `scope` (more stores/categories) rather than relaxing thresholds.
