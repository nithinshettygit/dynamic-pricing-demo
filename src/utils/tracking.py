"""Optional MLflow tracking. No-op when disabled or mlflow is not installed."""
from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)


def log_run(cfg: dict[str, Any], run_name: str, params: dict[str, Any],
            metrics: dict[str, float], artifacts: list[str] | None = None) -> None:
    ml = cfg.get("mlflow", {})
    if not ml.get("enabled"):
        return
    try:
        import mlflow
    except ImportError:
        log.warning("mlflow enabled but not installed (pip install -r requirements-mlflow.txt)")
        return
    try:
        mlflow.set_tracking_uri(ml["tracking_uri"])
        mlflow.set_experiment(ml.get("experiment", "dynamic-pricing"))
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v == v})
            for a in artifacts or []:
                mlflow.log_artifact(a)
    except Exception as exc:  # tracking must never break the pipeline
        log.warning("MLflow logging failed: %s", exc)
