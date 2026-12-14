
## Main Folders

- `src/` — Core Python application and ML pipeline.
- `notebooks/` — Colab workflow for acquisition through model export.
- `api/` — FastAPI backend and request schemas.
- `dashboard/` — Streamlit user interface.
- `configs/` — Dataset, model, pricing, and application settings.
- `data/` — Raw M5 files and generated processed features.
- `artifacts/` — Trained models, metrics, and recommendation history.
- `tests/` — Automated pipeline, model, API, and optimizer tests.
- `docs/` — Architecture and dataset documentation.
- `.venv/` — Local Python virtual environment.

## Core Source Folders

- `src/data/`
  - `m5_ingestion.py`: Downloads M5 and builds the weekly panel.
  - `m5_validation.py`: Validates M5 data and price variation.
  - `m5_cleaning.py`: Filters and prepares M5 products.
  - `taxonomy.py`: Assigns simulated M5 category labels.
  - `synthetic_context.py`: Adds synthetic cost and inventory values.
  - `ingestion.py`, `validation.py`: Shared dataset loading and validation utilities.

- `src/features/`
  - `builder.py`: Builds chronological ML features.
  - `price_features.py`: Creates historical and current price features.
  - `schema.py`: Defines expected feature columns and types.

- `src/models/`
  - `demand.py`: Trains XGBoost and LightGBM demand models.
  - `elasticity.py`: Estimates price elasticity and confidence.
  - `metrics.py`: Calculates MAE, RMSE, WAPE, and category metrics.
  - `artifacts.py`: Saves and loads versioned model bundles.

- `src/optimization/`
  - `optimizer.py`: Finds the best allowed price.
  - `constraints.py`: Applies margin and price-change restrictions.
  - `demand_curve.py`: Generates demand, profit, and revenue curves.
  - `rules.py`: Implements baseline pricing rules.
  - `explain.py`: Produces human-readable recommendations.

- `src/evaluation/`
  - `backtest.py`: Compares pricing strategies over time.
  - `bandit_sim.py`: Simulates demand and bandit experiments.
  - `sensitivity.py`: Tests cost, inventory, and response sensitivity.

- `src/services/`
  - `pricing_service.py`: Creates recommendations and simulations.
  - `model_service.py`: Loads model artifacts and metrics.
  - `repository.py`: Stores approval history in SQLite/PostgreSQL.
  - `factory.py`: Creates configured application services.
  - `errors.py`: Defines application error types.

- `src/utils/`
  - `synthetic.py`: Generates offline demo data.
  - `tracking.py`: Optional MLflow integration.
  - `jsonutil.py`: Converts results into JSON-compatible values.
  - `logging_utils.py`: Configures logging.

- `src/pipeline.py` — Runs each stage or the complete demo pipeline.
- `src/config.py` — Loads and resolves settings.

## API and Interface

- `api/main.py`: FastAPI application and endpoints.
- `api/schemas.py`: Request and response structures.
- `dashboard/app.py`: Streamlit dashboard.

## Notebooks

- `01`: Acquire and validate M5 data.
- `02`: Clean data and explore patterns.
- `03`: Create demand features.
- `04`: Train and compare models.
- `05`: Estimate price elasticity.
- `06`: Optimize prices and backtest.
- `07`: Evaluate and export the model bundle.

## Configuration and Generated Files

- `configs/settings.yml`: Central project configuration.
- `README.md`: Setup, workflow, API, and methodology.
- `docker-compose.yml`: Runs API, dashboard, PostgreSQL, and optional MLflow.
- `requirements.txt`: Python dependencies.
- `artifacts/models/latest.txt`: Points to the active model version.
- `artifacts/history.sqlite`: Stores recommendation and approval history.

All `__pycache__` folders contain automatically generated Python cache files and do not require manual editing.