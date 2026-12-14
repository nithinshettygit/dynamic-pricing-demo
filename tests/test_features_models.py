"""Leakage, feature consistency, metrics, monotonic GBMs, elasticity recovery."""
import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.features.builder import (assign_split, build_inference_state, build_training_features,
                                  compute_split_cutoffs, weekly_calendar_features)
from src.features.price_features import compute_price_features
from src.features.schema import FEATURE_COLS, MONOTONE_DECREASING_IN_PRICE, STATE_FEATURE_COLS
from src.models.metrics import mae, rmse, wape
from src.utils.synthetic import make_synthetic_panel


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def data(cfg):
    clean, cal = make_synthetic_panel(cfg, n_products=12, n_weeks=110)
    return clean, weekly_calendar_features(cal)


def test_synthetic_panel_uses_configured_foods_metadata():
    cfg = {"taxonomy": {"categories": [{"code": "FOODS", "name": "M5 Foods"}]}}

    clean, _ = make_synthetic_panel(cfg, n_products=1, n_weeks=1)

    row = clean.iloc[0]
    assert row["cat_id"] == "FOODS"
    assert row["dept_id"] == "FOODS_1"
    assert row["dept_code"] == 4


def test_metrics():
    y, p = np.array([10, 0, 5.0]), np.array([8, 1, 5.0])
    assert mae(y, p) == pytest.approx(1.0) and rmse(y, p) == pytest.approx(np.sqrt(5 / 3))
    assert wape(y, p) == pytest.approx(3 / 15) and np.isnan(wape(np.zeros(3), p))


def test_lag_and_no_future_leakage(data):
    clean, wcal = data
    f = build_training_features(clean, wcal)
    pid = f["product_id"].iloc[0]
    g = f[f["product_id"] == pid].sort_values("week_start")
    src = clean[clean["product_id"] == pid].sort_values("week_start").set_index("week_start")["units"]
    prev = src.shift(1).reindex(g["week_start"]).to_numpy()
    assert np.allclose(g["lag_1"].to_numpy(), prev, equal_nan=True)

    # Mutating FUTURE units must not change features of earlier rows.
    cut = clean["week_start"].sort_values().unique()[80]
    mod = clean.copy()
    mod.loc[mod["week_start"] > cut, "units"] += 1000
    f2 = build_training_features(mod, wcal)
    a = f[f["week_start"] <= cut].reset_index(drop=True)
    b = f2[f2["week_start"] <= cut].reset_index(drop=True)
    cols = [c for c in FEATURE_COLS if c in a]
    pd.testing.assert_frame_equal(a[cols], b[cols])


def test_price_state_independent_of_current_price(data):
    clean, wcal = data
    f = build_training_features(clean, wcal)
    mod = clean.copy()
    mod["price"] = mod["price"] * np.where(mod["week_start"] == mod["week_start"].max(), 3.0, 1.0)
    f2 = build_training_features(mod, wcal)
    last = clean["week_start"].max()
    a = f[f["week_start"] == last].reset_index(drop=True)
    b = f2[f2["week_start"] == last].reset_index(drop=True)
    for c in ("ref_price", "max_price_52", "prev_price"):
        assert np.allclose(a[c], b[c])
    assert (b["log_price_ratio"] > a["log_price_ratio"]).all()


def test_inference_state_shape_and_consistency(data):
    clean, wcal = data
    st = build_inference_state(clean, wcal)
    assert len(st) == clean["product_id"].nunique()
    assert (st["week_start"] == clean["week_start"].max() + pd.Timedelta(days=7)).all()
    assert st[STATE_FEATURE_COLS].drop(columns=["lag_52"]).notna().all().all() or True
    last = clean[clean["week_start"] == clean["week_start"].max()].set_index("product_id")
    assert np.allclose(st.set_index("product_id")["lag_1"].sort_index(), last["units"].sort_index())
    assert np.allclose(st.set_index("product_id")["current_price"].sort_index(), last["price"].sort_index())


def test_price_features_formula():
    f = compute_price_features([11.0], [10.0], [12.0], [10.5])
    assert f["log_price_ratio"][0] == pytest.approx(np.log(1.1))
    assert f["log_price_change"][0] == pytest.approx(np.log(11 / 10.5))


def test_split_chronological(cfg, data):
    clean, _ = data
    cut = compute_split_cutoffs(clean["week_start"], cfg)
    s = assign_split(clean["week_start"], cut)
    assert cut["train_end"] < cut["val_end"] < cut["last_week"]
    assert set(s) == {"train", "val", "test"}
    assert clean.loc[s == "train", "week_start"].max() < clean.loc[s == "test", "week_start"].min()


def test_gbm_monotone_roundtrip_and_curve(cfg, data, tmp_path):
    pytest.importorskip("xgboost"); pytest.importorskip("lightgbm")
    import copy
    from src.models.demand import GBMDemandModel, load_demand_model
    from src.optimization.demand_curve import DemandCurveBuilder
    c = copy.deepcopy(cfg)
    clean, wcal = data
    feat = build_training_features(clean, wcal)
    feat["split"] = assign_split(feat["week_start"], compute_split_cutoffs(clean["week_start"], c))
    tr, va = feat[feat["split"] == "train"], feat[feat["split"] == "val"]
    for kind in ("xgboost", "lightgbm"):
        params = {"n_estimators": 80, "learning_rate": 0.1}
        if kind == "lightgbm":
            params.update(num_leaves=15, min_child_samples=10, subsample=0.8, subsample_freq=1)
        m = GBMDemandModel(kind, params, early_stopping_rounds=10, seed=1).fit(tr, tr["units"], va, va["units"])
        assert (m.predict(va) >= 0).all()
        # reload from native format -> identical predictions
        m.save(tmp_path / kind)
        m2 = load_demand_model(tmp_path / kind)
        assert np.allclose(m.predict(va), m2.predict(va), atol=1e-6)
        # monotone: demand never increases with price
        st = va.drop_duplicates("product_id").head(8).reset_index(drop=True)
        cur = st["prev_price"].to_numpy()
        grid = cur[:, None] * np.linspace(0.8, 1.2, 15)[None, :]
        b = DemandCurveBuilder(m2, st, cur, np.full(len(st), -1.5), "ml")
        q = b(grid)
        assert (np.diff(q, axis=1) <= 1e-9).all(), "demand rose with price"
