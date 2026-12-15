"""File-based stages (what the Colab notebooks call) on an M5-shaped SYNTHETIC panel."""
import copy

import pandas as pd
import pytest

pytest.importorskip("xgboost"); pytest.importorskip("lightgbm"); pytest.importorskip("statsmodels")

from src import pipeline as pl
from src.config import load_config
from src.models.artifacts import load_bundle
from src.utils.synthetic import make_synthetic_panel


def test_all_stages_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("RDP_PROJECT_ROOT", str(tmp_path))
    cfg = load_config()
    cfg["scope"].update(stores=["CA_1"], categories=["HOUSEHOLD"], min_weeks=78)
    for k in ("xgboost", "lightgbm"):
        cfg["models"][k].update(n_estimators=80, learning_rate=0.1)
    cfg["models"]["early_stopping_rounds"] = 10
    cfg["sensitivity"].update(max_products=10, cost_multipliers=[1.0], inventory_multipliers=[1.0],
                              price_response_multipliers=[0.5, 1.0])
    cfg["backtest"]["bootstrap_draws"] = 20

    clean, cal = make_synthetic_panel(cfg, n_products=30, n_weeks=120)
    panel = clean.rename(columns={"price": "sell_price"})[
        ["store_id", "item_id", "dept_id", "cat_id", "state_id", "wm_yr_wk", "week_start", "units", "sell_price"]]
    panel["days_in_week"], panel["has_price"] = 7, True
    proc = tmp_path / "data" / "processed"
    proc.mkdir(parents=True)
    panel.to_parquet(proc / "m5_weekly_panel.parquet", index=False)
    cal.to_parquet(proc / "m5_calendar.parquet", index=False)

    rep = pl.stage_clean(cfg)
    assert rep["n_products"] == 10
    frep = pl.stage_features(cfg)
    assert set(frep["rows_by_split"]) == {"train", "val", "test"}
    tr = pl.stage_train(cfg)
    assert tr["best_model"] in ("xgboost", "lightgbm")
    pl.stage_elasticity(cfg, "val")
    summary = pl.stage_backtest(cfg, with_sensitivity=True)
    assert (tmp_path / "artifacts" / "metrics" / "06_sensitivity.csv").exists()
    assert summary["scenarios"]["ml"]["n_recommendations"] > 0
    out = pl.stage_export(cfg)
    b = load_bundle(out.parent)
    assert b.version == out.name and b.backtest is not None and len(b.product_state) == 10
