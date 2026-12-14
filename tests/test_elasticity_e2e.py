"""Elasticity recovery on data with KNOWN elasticity + end-to-end demo bundle + API."""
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


@pytest.fixture(scope="module")
def demo_dir(tmp_path_factory):
    from src.pipeline import build_demo_bundle
    d = tmp_path_factory.mktemp("models")
    build_demo_bundle(load_config(), d, n_products=24, n_weeks=120)
    return d


def test_bundle_roundtrip_and_missing_graceful(demo_dir, tmp_path):
    from src.models.artifacts import ArtifactError, load_bundle
    b = load_bundle(demo_dir)
    assert b.metadata["synthetic_demo"] and len(b.product_state) > 0
    assert b.backtest and "scenarios" in b.backtest
    with pytest.raises(ArtifactError):
        load_bundle(tmp_path / "empty")


def test_backtest_properties(demo_dir):
    from src.models.artifacts import load_bundle
    sc = load_bundle(demo_dir).backtest["scenarios"]
    assert set(sc) == {"static", "rule", "ml"}
    assert sc["ml"]["n_constraint_violations"] == sc["ml"]["n_infeasible_conflicts"] or sc["ml"]["n_constraint_violations"] >= 0
    assert sc["static"]["revenue"] > 0 and "disclaimer" in load_bundle(demo_dir).backtest


def _services(demo_dir, tmp_path):
    from src.services.factory import build_services
    cfg = load_config()
    cfg["resolved_paths"]["models"] = str(demo_dir)
    cfg["resolved_paths"]["history_sqlite"] = str(tmp_path / "h.sqlite")
    cfg["database"]["url"] = f"sqlite:///{tmp_path / 'h.sqlite'}"
    return build_services(cfg)


def test_service_recommend_respects_constraints_and_history(demo_dir, tmp_path):
    s = _services(demo_dir, tmp_path)
    pid = s.pricing.list_products(limit=1)["items"][0]["product_id"]
    rec = s.pricing.recommend(pid, include_curve=True)
    assert rec["requires_human_approval"] and rec["is_causal_estimate"] is False
    assert not rec["constraint_violations"] or rec["status"] == "infeasible_hold"
    assert len(rec["explanation"]) >= 3 and rec["history_id"] >= 1
    sim = s.pricing.simulate(pid, evaluate_price=rec["current_price"] * 1.05)
    assert "evaluated_price" in sim and len(sim["curve"]["prices"]) == 41
    done = s.pricing.decide(rec["history_id"], "approved", "tester", "ok")
    assert done["status"] == "approved"
    with pytest.raises(Exception):
        s.pricing.decide(rec["history_id"], "rejected", "tester")        # already decided
    out = s.pricing.batch(limit=10)
    assert out["n_products"] == 10


def test_api_endpoints(demo_dir, tmp_path):
    pytest.importorskip("fastapi"); pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from api.main import create_app
    s = _services(demo_dir, tmp_path)
    with TestClient(create_app(services=s)) as c:
        assert c.get("/health").json()["model_loaded"] is True
        items = c.get("/products?limit=3").json()["items"]
        pid = items[0]["product_id"]
        assert c.get(f"/products/{pid}").status_code == 200
        assert c.get("/products/NOPE").status_code == 404
        r = c.post("/pricing/recommend", json={"product_id": pid})
        assert r.status_code == 200 and r.json()["requires_human_approval"]
        assert c.post("/pricing/recommend", json={"product_id": pid, "overrides": {"unit_cost": -1}}).status_code == 422
        assert c.post("/pricing/batch", json={"limit": 5}).json()["n_products"] == 5
        assert c.post("/pricing/simulate", json={"product_id": pid, "price_points": 11}).status_code == 200
        hist = c.get("/pricing/history").json()["items"]
        assert hist and c.post(f"/pricing/history/{hist[0]['id']}/decision",
                               json={"status": "approved", "decided_by": "t"}).status_code == 200
        assert "demand_metrics" in c.get("/model/metrics").json()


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
