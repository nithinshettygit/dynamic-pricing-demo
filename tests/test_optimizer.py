import numpy as np
import pandas as pd
import pytest

from src.optimization.constraints import PricingConstraints, compute_bounds
from src.optimization.explain import build_explanation
from src.optimization.optimizer import PriceOptimizer, optimize_grid


def _recommend(
    demand_fn,
    *,
    current=10.0,
    cost=4.0,
    inventory=np.nan,
    competitor=np.nan,
    floor=np.nan,
    ceiling=np.nan,
    constraints=None,
    n_candidates=41,
    refine=False,
):
    frame = pd.DataFrame([{
        "product_id": "product-1",
        "current_price": current,
        "unit_cost": cost,
        "inventory": inventory,
        "competitor_price": competitor,
        "price_floor": floor,
        "price_ceiling": ceiling,
    }])
    pricing_constraints = constraints or PricingConstraints(
        min_margin_pct=0.15,
        max_price_change_pct=0.10,
        competitor_band_pct=None,
        price_increment=0.01,
    )
    return PriceOptimizer(
        pricing_constraints, n_candidates=n_candidates, refine=refine
    ).recommend_many(frame, demand_fn)[0]


def _assert_financials(rec, inventory=np.nan):
    current_units = min(
        rec["expected_demand_current"],
        inventory if not np.isnan(inventory) else np.inf,
    )
    recommended_units = min(
        rec["expected_demand_recommended"],
        inventory if not np.isnan(inventory) else np.inf,
    )
    assert rec["expected_units_current"] == pytest.approx(current_units)
    assert rec["expected_units_recommended"] == pytest.approx(recommended_units)
    assert rec["expected_revenue_current"] == pytest.approx(
        rec["current_price"] * current_units
    )
    assert rec["expected_revenue_recommended"] == pytest.approx(
        rec["recommended_price"] * recommended_units
    )
    assert rec["expected_profit_current"] == pytest.approx(
        (rec["current_price"] - rec["unit_cost"]) * current_units
    )
    assert rec["expected_profit_recommended"] == pytest.approx(
        (rec["recommended_price"] - rec["unit_cost"]) * recommended_units
    )
    assert rec["revenue_change_pct"] == pytest.approx(
        (rec["expected_revenue_recommended"] - rec["expected_revenue_current"])
        / abs(rec["expected_revenue_current"])
    )
    assert rec["profit_change_pct"] == pytest.approx(
        (rec["expected_profit_recommended"] - rec["expected_profit_current"])
        / abs(rec["expected_profit_current"])
    )
    expected_current_objective = (
        rec["expected_profit_current"]
        if rec["objective"] == "profit"
        else rec["expected_revenue_current"]
    )
    expected_recommended_objective = (
        rec["expected_profit_recommended"]
        if rec["objective"] == "profit"
        else rec["expected_revenue_recommended"]
    )
    assert rec["current_objective_value"] == pytest.approx(expected_current_objective)
    assert rec["recommended_objective_value"] == pytest.approx(expected_recommended_objective)
    assert rec["recommendation_reason"]
    explanation, _ = build_explanation(rec, {})
    assert rec["recommendation_reason"] in explanation[0]


def test_feasible_current_price_can_improve_profit_at_higher_price():
    rec = _recommend(lambda prices: 20.0 - 0.1 * (prices - 10.0))

    assert rec["recommended_price"] == pytest.approx(11.0)
    assert rec["status"] == "optimized"
    assert rec["objective_change_pct"] > 0
    _assert_financials(rec)


def test_feasible_current_price_can_improve_profit_at_lower_price():
    rec = _recommend(lambda prices: 10.0 - 3.0 * (prices - 10.0))

    assert rec["recommended_price"] == pytest.approx(9.0)
    assert rec["status"] == "optimized"
    assert rec["objective_change_pct"] > 0
    _assert_financials(rec)


def test_current_price_is_retained_when_it_is_strictly_profit_optimal():
    demand = lambda prices: 20.0 - (10.0 / 3.0) * (prices - 10.0)
    rec = _recommend(demand)
    bounds = compute_bounds(
        [10.0], [4.0], [np.nan], [np.nan], [np.nan],
        PricingConstraints(competitor_band_pct=None),
    )
    grid = optimize_grid(demand, [10.0], [4.0], [np.nan], bounds, "profit", 41, 0.01)

    assert 10.0 in grid["cands"][0]
    assert rec["recommended_price"] == pytest.approx(10.0)
    assert rec["status"] == "no_improvement"
    assert rec["objective_change_pct"] == pytest.approx(0.0)
    _assert_financials(rec)


def test_competitor_constraint_drives_negative_profit_recommendation():
    rec = _recommend(
        lambda prices: np.full_like(prices, 10.0),
        competitor=9.5,
        constraints=PricingConstraints(
            min_margin_pct=0.15,
            max_price_change_pct=0.10,
            competitor_band_pct=0.05,
        ),
    )

    assert rec["recommended_price"] == pytest.approx(9.97)
    assert rec["current_price_violations"] == ["above_competitor_band"]
    assert rec["constraint_violations"] == []
    assert rec["status"] == "constraint_driven"
    assert rec["profit_change_pct"] < 0
    assert "Expected profit decreases" in rec["recommendation_reason"]
    _assert_financials(rec)


def test_minimum_margin_violation_drives_a_feasible_price():
    rec = _recommend(
        lambda prices: 10.0 - 20.0 * (prices - 10.0),
        cost=8.7,
        constraints=PricingConstraints(
            min_margin_pct=0.15,
            max_price_change_pct=0.20,
            competitor_band_pct=None,
        ),
    )

    assert rec["recommended_price"] == pytest.approx(10.24)
    assert "below_min_margin" in rec["current_price_violations"]
    assert rec["constraint_violations"] == []
    assert rec["status"] == "constraint_driven"
    assert rec["profit_change_pct"] < 0
    assert "Expected profit decreases" in rec["recommendation_reason"]
    _assert_financials(rec)


def test_current_price_cannot_violate_its_own_maximum_change_constraint():
    rec = _recommend(lambda prices: np.full_like(prices, 10.0))

    assert not any(
        name.endswith("max_decrease") or name.endswith("max_increase")
        for name in rec["current_price_violations"]
    )
    assert rec["lower_bound"] == pytest.approx(9.0)
    assert rec["upper_bound"] == pytest.approx(11.0)
    _assert_financials(rec)


def test_no_feasible_price_holds_current_and_reports_violations():
    rec = _recommend(
        lambda prices: np.full_like(prices, 10.0),
        floor=12.0,
        ceiling=10.5,
        constraints=PricingConstraints(
            min_margin_pct=0.15,
            max_price_change_pct=0.10,
            competitor_band_pct=None,
        ),
    )

    assert rec["status"] == "infeasible_hold"
    assert rec["recommended_price"] == pytest.approx(10.0)
    assert rec["lower_bound"] is None
    assert rec["upper_bound"] is None
    assert "below_price_floor" in rec["constraint_violations"]
    assert "No feasible price" in rec["recommendation_reason"]
    _assert_financials(rec)


def test_inventory_caps_expected_units_revenue_and_profit():
    rec = _recommend(
        lambda prices: np.full_like(prices, 10.0),
        inventory=2.0,
    )

    assert rec["recommended_price"] == pytest.approx(11.0)
    assert rec["expected_units_recommended"] == pytest.approx(2.0)
    assert rec["expected_profit_recommended"] == pytest.approx(14.0)
    assert rec["expected_revenue_recommended"] == pytest.approx(22.0)
    _assert_financials(rec, inventory=2.0)


def test_scipy_refinement_does_not_reduce_grid_objective():
    def demand(prices):
        return (100.0 - (prices - 10.37) ** 2) / (prices - 4.0)

    grid_rec = _recommend(demand, n_candidates=5, refine=False)
    refined_rec = _recommend(demand, n_candidates=5, refine=True)

    assert refined_rec["refined_with_scipy"]
    assert refined_rec["recommended_price"] == pytest.approx(10.37)
    assert refined_rec["recommended_objective_value"] >= grid_rec["recommended_objective_value"]
    _assert_financials(refined_rec)


def test_revenue_and_profit_objectives_select_their_own_optima():
    demand = lambda prices: 20.0 - prices
    profit_rec = _recommend(demand)
    revenue_rec = _recommend(
        demand,
        constraints=PricingConstraints(
            min_margin_pct=0.15,
            max_price_change_pct=0.10,
            competitor_band_pct=None,
            objective="revenue",
        ),
    )

    assert profit_rec["objective"] == "profit"
    assert profit_rec["recommended_price"] == pytest.approx(11.0)
    assert profit_rec["status"] == "optimized"
    assert revenue_rec["objective"] == "revenue"
    assert revenue_rec["recommended_price"] == pytest.approx(10.0)
    assert revenue_rec["status"] == "no_improvement"
    _assert_financials(profit_rec)
    _assert_financials(revenue_rec)


def test_revenue_objective_discloses_constraint_driven_profit_reduction():
    rec = _recommend(
        lambda prices: 10.0 - 2.0 * (prices - 10.0),
        cost=8.0,
        competitor=9.5,
        constraints=PricingConstraints(
            min_margin_pct=0.15,
            max_price_change_pct=0.10,
            competitor_band_pct=0.05,
            objective="revenue",
        ),
    )

    assert rec["status"] == "constraint_driven"
    assert rec["objective_change_pct"] > 0
    assert rec["profit_change_pct"] < 0
    assert "Expected profit decreases" in rec["recommendation_reason"]
    _assert_financials(rec)


def test_tied_objective_retains_current_price_with_no_change_status():
    rec = _recommend(lambda prices: 12.0 / (prices - 4.0))

    assert rec["recommended_price"] == pytest.approx(10.0)
    assert rec["status"] == "no_change"
    assert rec["objective_change_pct"] == pytest.approx(0.0, abs=1e-9)
    _assert_financials(rec)
