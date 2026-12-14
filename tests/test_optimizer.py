"""Constraint + optimiser tests (no ML libs needed)."""
import numpy as np
import pandas as pd
import pytest

from src.optimization.constraints import PricingConstraints, check_constraints, compute_bounds, violation_count
from src.optimization.optimizer import PriceOptimizer
from src.optimization.rules import rule_based_price


def C(**kw):
    base = dict(min_margin_pct=0.15, max_price_change_pct=0.10, competitor_band_pct=0.15)
    base.update(kw)
    return PricingConstraints(**base)


def frame(cur=20.0, cost=10.0, inv=1e9, comp=np.nan, floor=np.nan, ceil=np.nan):
    return pd.DataFrame({"product_id": ["p"], "current_price": [cur], "unit_cost": [cost], "inventory": [inv],
                         "competitor_price": [comp], "price_floor": [floor], "price_ceiling": [ceil]})


def test_bounds_basic():
    b = compute_bounds([20.0], [10.0], [np.nan], [np.nan], [np.nan], C())
    assert b["lo"][0] == pytest.approx(18.0) and b["hi"][0] == pytest.approx(22.0) and b["feasible"][0]
    assert b["lo_binding"][0] == "max_decrease" and b["hi_binding"][0] == "max_increase"


def test_margin_floor_binds_and_can_make_infeasible():
    b = compute_bounds([20.0], [18.0], [np.nan], [np.nan], [np.nan], C())      # 18/.85 = 21.18
    assert b["lo"][0] == pytest.approx(21.18) and b["lo_binding"][0] == "min_margin" and b["feasible"][0]
    b2 = compute_bounds([20.0], [19.0], [np.nan], [np.nan], [np.nan], C())     # 22.36 > 22
    assert not b2["feasible"][0]


def test_competitor_floor_ceiling():
    b = compute_bounds([20.0], [10.0], [19.0], [19.5], [21.0], C(competitor_band_pct=0.10))
    assert b["hi"][0] == pytest.approx(20.9) and b["lo"][0] == pytest.approx(19.5)
    assert b["hi_binding"][0] == "competitor_band" and b["lo_binding"][0] == "price_floor"


def test_rounding_is_inward():
    b = compute_bounds([19.99], [10.0], [np.nan], [np.nan], [np.nan], C(max_price_change_pct=0.033))
    assert b["lo"][0] >= b["lo_raw"][0] - 1e-9 and b["hi"][0] <= b["hi_raw"][0] + 1e-9


def test_optimizer_isoelastic_matches_analytic_optimum():
    # q = 100 (p/20)^-3, cost 10 => p* = c*e/(1+e) = 15
    fn = lambda P: 100 * (P / 20.0) ** -3.0
    c = C(min_margin_pct=0.0, max_price_change_pct=0.5, competitor_band_pct=None)
    rec = PriceOptimizer(c, 41, True).recommend_many(frame(), fn)[0]
    assert abs(rec["recommended_price"] - 15.0) < 0.15
    assert rec["status"] == "optimized" and not rec["constraint_violations"]
    assert rec["profit_change_pct"] > 0


def test_inelastic_goes_to_upper_bound_elastic_revenue_to_lower():
    c = C(min_margin_pct=0.0, competitor_band_pct=None)
    up = PriceOptimizer(c, 21, False).recommend_many(frame(), lambda P: 50 * (P / 20) ** -0.5)[0]
    assert up["recommended_price"] == pytest.approx(22.0) and "max_increase" in up["binding_constraints"]
    cr = C(min_margin_pct=0.0, competitor_band_pct=None, objective="revenue")
    dn = PriceOptimizer(cr, 21, False).recommend_many(frame(), lambda P: 50 * (P / 20) ** -2.0)[0]
    assert dn["recommended_price"] == pytest.approx(18.0)


def test_inventory_cap_pushes_price_up():
    c = C(min_margin_pct=0.0, competitor_band_pct=None)
    rec = PriceOptimizer(c, 21, False).recommend_many(frame(inv=5.0), lambda P: 1000 * (P / 20) ** -2.0)[0]
    assert rec["recommended_price"] == pytest.approx(22.0)
    assert "inventory_limit" in rec["binding_constraints"]


def test_infeasible_holds_current_and_reports():
    rec = PriceOptimizer(C(), 21, False).recommend_many(frame(cost=19.0), lambda P: 10 + 0 * P)[0]
    assert rec["status"] == "infeasible_hold" and rec["recommended_price"] == 20.0
    assert rec["current_price_violations"]


def test_recommended_prices_never_violate_constraints():
    rng = np.random.default_rng(0)
    n = 200
    f = pd.DataFrame({"product_id": [f"p{i}" for i in range(n)], "current_price": rng.uniform(5, 50, n),
                      "unit_cost": rng.uniform(2, 30, n), "inventory": rng.uniform(1, 100, n),
                      "competitor_price": rng.uniform(5, 50, n), "price_floor": np.nan, "price_ceiling": np.nan})
    eps = rng.uniform(-4, -0.3, n)[:, None]
    fn = lambda P: 20 * (P / f["current_price"].to_numpy()[:, None]) ** eps
    c = C()
    recs = PriceOptimizer(c, 41, False).recommend_many(f, fn)
    b = compute_bounds(f["current_price"], f["unit_cost"], f["competitor_price"], f["price_floor"], f["price_ceiling"], c)
    feas = b["feasible"]
    price = np.array([r["recommended_price"] for r in recs])
    assert (violation_count(price, b)[feas] == 0).all()
    assert all(r["status"] == "infeasible_hold" for r, ok in zip(recs, feas) if not ok)


def test_check_constraints_single():
    assert check_constraints(21.0, 20.0, 10.0, None, None, None, C()) == []
    assert "above_max_increase" in check_constraints(25.0, 20.0, 10.0, None, None, None, C())
    assert "below_min_margin" in check_constraints(11.0, 11.5, 10.0, None, None, None, C(max_price_change_pct=0.5))


def test_rule_based_stays_feasible():
    c = C()
    cur = np.array([20.0, 20.0, 20.0])
    p = rule_based_price(cur, np.array([10.0, 10.0, 19.0]), np.array([500.0, 1.0, 10.0]),
                         np.array([10.0, 10.0, 10.0]), np.array([np.nan, np.nan, np.nan]),
                         np.nan, np.nan, c)
    b = compute_bounds(cur, [10.0, 10.0, 19.0], [np.nan] * 3, np.nan, np.nan, c)
    assert p[0] < 20 and p[1] > 20          # overstock -> discount, scarce -> raise
    assert p[2] == 20.0                      # infeasible -> hold
    assert (violation_count(p, b)[b["feasible"]] == 0).all()


def test_constraints_validation():
    with pytest.raises(ValueError):
        PricingConstraints(min_margin_pct=1.2)
    with pytest.raises(ValueError):
        PricingConstraints(objective="x")
