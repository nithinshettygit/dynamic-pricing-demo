# Dynamic Pricing Engine (POC)

ML-powered **decision support** for M5-based products: predicts demand at candidate prices, estimates elasticity, optimises profit/revenue under business constraints, explains every recommendation, backtests against static and rule-based pricing, and serves everything through a local FastAPI + Streamlit app. **It never changes real prices; every recommendation needs explicit human approval.**

## Read this first: what is real and what is not
| Item | Status |
|---|---|
| Sales, prices, calendar | **Real** public data: M5 (Walmart, USD) |
| M5 product identifiers/categories | **Real M5 source fields** used to filter products |
| Simulated taxonomy labels | **Simulated** category labels derived from the configured M5 taxonomy. Not external SKUs |
| Unit cost, inventory, competitor price, floors/ceilings | **Synthetic**, seeded, columns prefixed `synthetic_` |
| Elasticity | Observational **association**, not causal (price changes are mostly promotions) |
| Backtest revenue/profit changes | **Counterfactual model estimates**, not observed gains |

The current scope is store `CA_1`, categories `FOODS`, `HOBBIES`, and `HOUSEHOLD`, with at least 78 weeks per product. See [`docs/dataset-overview.md`](docs/dataset-overview.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), the [active bundle's measured results](docs/model-conclusions.md), and the [forecast error metric guide](docs/error-metrics.md).

## Architecture in one picture
```
Colab (heavy)                                   Local (light, no retraining)
01 ingest/validate -> 02 clean/EDA -> 03 features -> 04 train -> 05 elasticity
   -> 06 optimise/backtest -> 07 export  ==>  artifacts/models/<version>/  ==>  FastAPI + Streamlit + SQLite (PostgreSQL optional)
```
Notebooks are thin wrappers over `src/` (`python -m src.pipeline`), so the same code is the optional CPU path.

## Repository layout
`src/data` ingestion, validation, cleaning, taxonomy, synthetic context · `src/features` leakage-safe features · `src/models` demand models, elasticity, artifact bundles · `src/optimization` constraints, optimiser, demand curves, rules, explanations · `src/evaluation` backtest, sensitivity, bandit simulation · `src/services` service layer + history/approval repository · `api/` FastAPI · `dashboard/` Streamlit · `notebooks/` Colab · `configs/settings.yml` · `tests/`

## End-to-end workflow

The recommended workflow is **train in Google Colab, then serve locally**.
You do not need to create a virtual environment on your computer to run the
Colab notebooks. Colab provides the Python runtime; the notebooks call reusable
functions from `src/` to do the actual data processing and model work.

### A. Train the M5 model in Google Colab

1. Open the notebooks in Colab and make the project code available using the
   setup cell (clone the repository by setting `REPO_URL`, or copy `src/` and
   `configs/` to the Drive project folder).
2. Mount Drive and set the project root when prompted. Keep the same Drive
   folder for all notebooks so they share `data/` and `artifacts/`.
3. Run notebooks **01 through 07 in order**. CPU is supported; GPU is optional.
   Each notebook is a step in the training workflow:

   | Notebook | What it does |
   |---|---|
   | 01 | Download and validate M5; build the weekly panel |
   | 02 | Clean the M5 panel and inspect the data |
   | 03 | Build demand features and synthetic business context |
   | 04 | Train and compare demand models |
   | 05 | Estimate price elasticity |
   | 06 | Optimise prices and backtest scenarios |
   | 07 | Evaluate, export, and smoke-test the versioned model bundle |

   The reusable implementations live in `src/` (for example
   `src/data/m5_ingestion.py` and `src/pipeline.py`); notebooks provide the
   ordered, visible workflow and plots.
4. In Notebook 07, confirm the bundle round-trip and recommendation smoke test
   succeed, then download its ZIP. This ZIP contains the **contents of one
   version folder**, not the whole `artifacts/models/` directory.

### B. Put the exported model on your computer

Extract the ZIP into a new version folder under this project's
`artifacts/models/`. The folder should look like this:

```text
artifacts/models/
  latest.txt
  v<version>/
    metadata.json
    feature_schema.json
    product_state.parquet
    product_context.parquet
    elasticity.parquet
    ...model files...
```

Create `artifacts/models/latest.txt` with the exact version folder name as its
only content (for example `v20261215123456_ab12cd3`). Notebook 07 prints the
version. The app reads this file to select the bundle. Keep the exported model
files together; do not copy only `metadata.json` or model weights.

### C. Create the local app environment and start the dashboard

Open PowerShell at the repository root. Create a virtual environment and
install the **serving** dependencies (training is already finished):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-serving.txt
```

Start the API and dashboard in **two separate PowerShell terminals**. Activate
the environment in both terminals:

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn api.main:app --reload
```

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run dashboard/app.py
```

Open `http://localhost:8501` for the dashboard. Check
`http://localhost:8000/health` to confirm the model is loaded, or
`http://localhost:8000/docs` for the API. The dashboard uses the API's same
service layer and does not retrain the model. If the bundle is missing or
invalid, health reports `degraded`; put the bundle in the expected location,
then restart or reload the model.

The local app works without Docker or PostgreSQL and uses SQLite history when
PostgreSQL is unavailable.


### Optional: run training locally instead of Colab

For local notebook execution or the CPU pipeline, use the full development
dependencies, not the serving-only set:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

To run the command-line pipeline, first download and convert M5, then run all
training stages:

```powershell
python -m src.data.m5_ingestion
python -m src.pipeline --stage all
```
[
   .\.venv\Scripts\python.exe -m src.data.m5_ingestion --config configs/settings.yml
.\.venv\Scripts\python.exe -m src.pipeline --stage all --config configs/settings.yml

]
This produces the versioned bundle under `artifacts/models/` on the same
machine; no Colab-to-local copy is needed in this option. For a smaller local
run, set `scope.max_items_per_category` in `configs/settings.yml` before
starting. Local training can require substantial memory and time.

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
