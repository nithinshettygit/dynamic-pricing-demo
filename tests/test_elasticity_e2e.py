"""Elasticity recovery and degraded-model behavior."""
import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.features.builder import build_training_features, weekly_calendar_features
from src.utils.synthetic import TRUE_ELASTICITY, make_synthetic_panel

sm = pytest.importorskip("statsmodels")
pytest.importorskip("xgboost"); pytest.importorskip("lightgbm")


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_elasticity_recovers_known_values(cfg):
    from src.models.elasticity import estimate_elasticities
    clean, cal = make_synthetic_panel(cfg, n_products=40, n_weeks=200, seed=3)
    feat = build_training_features(clean, weekly_calendar_features(cal))
    el = estimate_elasticities(feat, cfg)
    assert (el["identification"] == "observational_association_not_causal").all()
    for code, true in TRUE_ELASTICITY.items():
        est = el[el["m5_category_code"] == code]["elasticity_final"].median()
        assert abs(est - true) < 0.6, (code, est, true)


def test_insufficient_variation_flagged_and_falls_back(cfg):
    from src.models.elasticity import estimate_elasticities
    clean, cal = make_synthetic_panel(cfg, n_products=20, n_weeks=150, seed=5)
    pid = clean["product_id"].iloc[0]
    clean.loc[clean["product_id"] == pid, "price"] = 10.0           # constant price
    feat = build_training_features(clean, weekly_calendar_features(cal))
    el = estimate_elasticities(feat, cfg).set_index("product_id")
    assert not el.loc[pid, "sufficient_variation"]
    assert el.loc[pid, "elasticity_source"] in ("category_pooled", "global_pooled", "default_assumption")


def test_api_degrades_without_model(tmp_path):
    pytest.importorskip("fastapi"); pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from api.main import create_app
    from src.services.factory import build_services
    cfg = load_config()
    cfg["resolved_paths"]["models"] = str(tmp_path / "none")
    cfg["database"]["url"] = f"sqlite:///{tmp_path / 'h.sqlite'}"
    with TestClient(create_app(services=build_services(cfg))) as c:
        h = c.get("/health").json()
        assert h["status"] == "degraded" and h["model_loaded"] is False
        r = c.get("/products")
        assert r.status_code == 503 and r.json()["error"]["code"] == "MODEL_ARTIFACT_UNAVAILABLE"


def test_bandit_sim_runs():
    from src.evaluation.bandit_sim import simulate_bandit
    out = simulate_bandit(n_rounds=2000)
    assert out["final_regret_bandit"] < out["final_regret_random"]
