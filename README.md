# Dynamic Pricing Engine (POC)

ML-powered **decision support** for M5-based products: predicts demand at candidate prices, estimates elasticity, optimises profit/revenue under business constraints, explains every recommendation, backtests against static and rule-based pricing, and serves everything through a local FastAPI + Streamlit app. **It never changes real prices; every recommendation needs explicit human approval.**

## Read this first: what is real and what is not
| Item | Status |
|---|---|
| Sales, prices, calendar | **Real** public data: M5 (Walmart, USD) is the training source. UCI Online Retail II (GBP) is optional validation only and is not used by the M5 training pipeline |
| M5 product identifiers/categories | **Real M5 source fields** used to filter products |
| Simulated taxonomy labels | **Simulated** category labels derived from the configured M5 taxonomy. Not external SKUs |
| Unit cost, inventory, competitor price, floors/ceilings | **Synthetic**, seeded, columns prefixed `synthetic_` |
| Elasticity | Observational **association**, not causal (price changes are mostly promotions) |
| Backtest revenue/profit changes | **Counterfactual model estimates**, not observed gains |

The current scope is store `CA_1`, categories `FOODS`, `HOBBIES`, and `HOUSEHOLD`, with at least 78 weeks per product. Notebook 1's UCI section is optional and can be skipped for an M5-only run. See [`docs/dataset-overview.md`](docs/dataset-overview.md), [`docs/DATASET_STRATEGY.md`](docs/DATASET_STRATEGY.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), the [active bundle's measured results](docs/model-conclusions.md), and the [forecast error metric guide](docs/error-metrics.md). Adapting to real domain data means replacing the cleaned panel and synthetic business context; the rest is reusable.

## Architecture in one picture
```
Colab (heavy)                                   Local (light, no retraining)
01 ingest/validate -> 02 clean/EDA -> 03 features -> 04 train -> 05 elasticity
   -> 06 optimise/backtest -> 07 export  ==>  artifacts/models/<version>/  ==>  FastAPI + Streamlit + SQLite (PostgreSQL optional)
```
Notebooks are thin wrappers over `src/` (`python -m src.pipeline`), so the same code is the optional CPU path.

## Repository layout
`src/data` ingestion, validation, cleaning, taxonomy, synthetic context · `src/features` leakage-safe features · `src/models` demand models, elasticity, artifact bundles · `src/optimization` constraints, optimiser, demand curves, rules, explanations · `src/evaluation` backtest, sensitivity, bandit simulation · `src/services` service layer + history/approval repository · `api/` FastAPI · `dashboard/` Streamlit · `notebooks/` Colab · `configs/settings.yml` · `tests/`

## 1. Train in Google Colab (primary)
1. Put the repo on GitHub (set `REPO_URL` in each notebook's setup cell) **or** copy `src/` and `configs/` into `MyDrive/dynamic-pricing/`.
2. Run notebooks **in order** 01 → 07 (Runtime: CPU is enough; XGBoost GPU is optional via `models.use_gpu`). Notebook 1's UCI download/validation section is optional; skip it when using M5 only.
   - 01 downloads M5 from Zenodo (md5-verified) and builds the weekly panel; validates it (price-variation diagnostics).
   - 02 clean + EDA · 03 features + synthetic context · 04 models · 05 elasticity · 06 backtest + sensitivity (+ optional bandit sim) · 07 export. Notebooks 2–7 include visual comparisons for cleaning, features, forecasts, elasticity, sensitivities, and a sample recommendation.
3. Download the exported version folder (notebook 07 zips it) and place it in `artifacts/models/<version>/`, with `artifacts/models/latest.txt` containing the version name.

All outputs persist on Drive (`data/`, `artifacts/`). Seeds are fixed (`project.random_seed`).

**Optional lightweight CPU path** (no Colab): `python -m src.pipeline --stage all` (set `scope.max_items_per_category: 300` in settings for speed). Stage by stage: `clean|features|train|elasticity|backtest|export`.

## 2. Run locally without Docker
Copy the exported model version folder from Colab into `artifacts/models/<version>/` and set `artifacts/models/latest.txt` to that exact version name. Then, in PowerShell:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-serving.txt
```
Start the API and dashboard in **separate terminals**, with the environment activated in each:
```powershell
uvicorn api.main:app --reload
```
```powershell
streamlit run dashboard/app.py
```
Open `http://localhost:8501` for the dashboard, `http://localhost:8000/docs` for API docs, and `http://localhost:8000/health` to verify the active bundle. The local app can run without Docker/PostgreSQL and uses SQLite history when PostgreSQL is unavailable. **Do not run the synthetic demo command when you intend to use the exported M5 bundle.**

**Optional synthetic demo only:** if no Colab model bundle is available and you want to try the app offline, run `python -m src.pipeline --stage demo`; this creates a demo model and is not the M5-trained model.

**Optional Docker (PostgreSQL + API + dashboard):** `docker compose up --build` (API :8000, dashboard :8501, Postgres :5432). Add `--profile mlflow` for MLflow (:5000; set `RDP_MLFLOW_URI`). If PostgreSQL is unreachable the app falls back to SQLite (`artifacts/history.sqlite`) and says so in `/health`.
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
- **Optimisation:** feasible interval from min margin `(p-c)/p`, max change, product floor/ceiling, competitor band, rounded inward to the price grid; candidate grid + SciPy bounded refinement; sales capped by inventory; ties go to the current price. The current configuration has no MAP-specific rule or universal absolute price floor; its generated product floor is synthetic. Infeasible cases hold the price and are reported, not hidden. Demand modes: `ml`, `elasticity`, `hybrid` (ML curve, elasticity-anchored fallback when the ML curve is uninformative).
- **Backtest:** chronological; static vs rule-based vs ML under the same model "world"; revenue, profit, margin, inventory turnover, violations, bootstrap CIs; sensitivity grid over synthetic cost / inventory / price-response.

## Tests
`python -m pytest -q` covers constraints and optimiser (including an analytic isoelastic optimum), leakage, feature consistency, monotonicity, model round-trip, elasticity recovery on data with known elasticity, end-to-end pipeline, services, API and degraded mode.

## Troubleshooting
- *Zenodo md5 mismatch / URL error:* check the record page (DOI in settings), delete the partial zip, or set `datasets.m5.md5: null` after verifying manually.
- *Bundle loads but fails after moving machines:* models use native XGBoost/LightGBM formats; check `metadata.json -> libraries` for version drift. A schema change in `src/features/schema.py` requires re-export.
- *Few products have price variation:* see `01_m5_validation_report.json` and notebook 05; widen `scope` (more stores/categories) rather than relaxing thresholds. Elasticity remains an observational association, not a causal effect.
