"""Chronological backtest: static vs rule-based vs ML-optimised pricing.

COUNTERFACTUAL. Demand for every scenario is the SAME model's estimate at that
scenario's price ("world" curve), so differences reflect pricing policy under
the model's assumptions, not observed gains. Assumptions (documented in the
output): demand history features use observed sales (no carry-over of own price
effects), synthetic cost/inventory/competitor inputs, instant weekly restock
policy, static competitor price.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.features.schema import FEATURE_COLS
from src.models.metrics import evaluate_predictions
from src.optimization.constraints import PricingConstraints, compute_bounds, violation_count
from src.optimization.demand_curve import DemandCurveBuilder
from src.optimization.optimizer import optimize_grid
from src.optimization.rules import rule_based_price

log = logging.getLogger(__name__)
SCENARIOS = ("static", "rule", "ml")
ASSUMPTIONS = [
    "All scenario demand/revenue/profit are model-based counterfactual estimates, not observed outcomes.",
    "Unit cost, inventory and competitor price are SYNTHETIC; sensitivity analysis varies them.",
    "Demand-history features use observed sales (no carry-over from the simulated pricing path).",
    "Static baseline = last observed pre-test price held constant for the whole test period.",
    "Inventory: weekly replenishment toward a target cover, capped per week.",
]


def _pct(a: float, b: float) -> float | None:
    return float((a - b) / abs(b)) if abs(b) > 1e-9 else None


def run_backtest(test_df: pd.DataFrame, context: pd.DataFrame, model: Any, elasticity: pd.DataFrame,
                 cfg: dict[str, Any], constraints: PricingConstraints | None = None, *,
                 mode: str | None = None, cost_multiplier: float = 1.0, inventory_multiplier: float = 1.0,
                 response_multiplier: float = 1.0, products: list[str] | None = None,
                 return_weekly: bool = False) -> dict[str, Any] | tuple[dict[str, Any], pd.DataFrame]:
    """Run the week-by-week simulation over ``test_df`` (test-split feature rows).

    ``cost_multiplier`` scales the TRUE cost used for evaluation only (the
    optimiser keeps its believed cost). ``response_multiplier`` scales the true
    log-price response around the static price (1 = model world).
    """
    c = constraints or PricingConstraints.from_config(cfg)
    bt, pc = cfg["backtest"], cfg["pricing"]
    mode = mode or pc["demand_mode"]
    df = test_df if products is None else test_df[test_df["product_id"].isin(products)]
    if bt.get("max_products") and products is None:
        keep = sorted(df["product_id"].unique())[: int(bt["max_products"])]
        df = df[df["product_id"].isin(keep)]
    pids = np.array(sorted(df["product_id"].unique()))
    pos = {p: i for i, p in enumerate(pids)}
    ctx = context.set_index("product_id").loc[pids]
    cost_b = ctx["synthetic_unit_cost"].to_numpy(float)
    cost_t = cost_b * cost_multiplier
    comp = ctx["synthetic_competitor_price"].to_numpy(float)
    flo = ctx["synthetic_price_floor"].to_numpy(float)
    cei = ctx["synthetic_price_ceiling"].to_numpy(float)
    mean_d = np.maximum(ctx["train_mean_weekly_units"].to_numpy(float), 0.05)
    first = df.sort_values("week_start").groupby("product_id").head(1).set_index("product_id").loc[pids]
    p0 = first["prev_price"].to_numpy(float)
    fb = cfg["elasticity"]["fallback_elasticity"]
    eps_all = elasticity.set_index("product_id")["elasticity_final"].reindex(pids).fillna(fb).to_numpy(float)

    n = len(pids)
    price_prev = {s: p0.copy() for s in SCENARIOS}
    inv = {s: ctx["synthetic_inventory_on_hand"].to_numpy(float) * inventory_multiplier for s in SCENARIOS}
    acc = {s: {k: np.zeros(n) for k in ("rev", "profit", "units", "inv_sum", "weeks", "stockout")}
           for s in SCENARIOS}
    viol = {s: 0 for s in SCENARIOS}
    infeasible = 0
    rows_total = 0
    act_rev, act_profit = np.zeros(n), np.zeros(n)
    weekly: list[dict[str, Any]] = []
    target_cover, cap_mult = bt["restock_target_cover_weeks"], bt["restock_cap_mult"]

    for wk, wdf in df.groupby("week_start", sort=True):
        state = wdf.reset_index(drop=True)
        idx = state["product_id"].map(pos).to_numpy()
        eps = eps_all[idx]
        world = DemandCurveBuilder(model, state, p0[idx], eps, mode, pc["hybrid_min_ml_slope"], fb)
        q_ref = world.q0

        def world_fn(P: np.ndarray) -> np.ndarray:
            d = world(P)
            if response_multiplier == 1.0:
                return d
            safe = np.maximum(q_ref, 1e-9)[:, None]
            scaled = safe * (np.maximum(d, 1e-9) / safe) ** response_multiplier
            return np.where((q_ref > 1e-9)[:, None], scaled, d)

        belief = DemandCurveBuilder(model, state, price_prev["ml"][idx], eps, mode, pc["hybrid_min_ml_slope"], fb)
        b_ml = compute_bounds(price_prev["ml"][idx], cost_b[idx], comp[idx], flo[idx], cei[idx], c)
        infeasible += int((~b_ml["feasible"]).sum())
        ml_price = optimize_grid(belief, price_prev["ml"][idx], cost_b[idx], inv["ml"][idx], b_ml,
                                 c.objective, pc["n_candidates"], c.price_increment)["price"]
        rule_price = rule_based_price(price_prev["rule"][idx], cost_b[idx], inv["rule"][idx], mean_d[idx],
                                      comp[idx], flo[idx], cei[idx], c,
                                      high_cover=bt["rule_high_cover_weeks"], low_cover=bt["rule_low_cover_weeks"],
                                      step_pct=bt["rule_step_pct"])
        prices = {"static": p0[idx], "rule": rule_price, "ml": ml_price}
        rows_total += len(idx)

        for s in SCENARIOS:
            p = prices[s]
            d = world_fn(p[:, None])[:, 0]
            inv_s = inv[s][idx]
            sold = np.minimum(d, inv_s)
            rev, prof = p * sold, (p - cost_t[idx]) * sold
            a = acc[s]
            a["rev"][idx] += rev
            a["profit"][idx] += prof
            a["units"][idx] += sold
            a["inv_sum"][idx] += inv_s
            a["weeks"][idx] += 1
            a["stockout"][idx] += (d > inv_s + 1e-9)
            b_s = compute_bounds(price_prev[s][idx], cost_b[idx], comp[idx], flo[idx], cei[idx], c)
            viol[s] += int((violation_count(p, b_s) > 0).sum())
            rem = inv_s - sold
            restock = np.clip(target_cover * mean_d[idx] - rem, 0, cap_mult * mean_d[idx])
            inv[s][idx] = rem + restock
            price_prev[s][idx] = p
            weekly.append({"week_start": wk, "scenario": s, "revenue": float(rev.sum()),
                           "profit": float(prof.sum()), "units": float(sold.sum())})
        actual_u = state["units"].to_numpy(float)
        act_rev[idx] += state["price"].to_numpy(float) * actual_u
        act_profit[idx] += (state["price"].to_numpy(float) - cost_t[idx]) * actual_u

    def total(s: str, k: str) -> float:
        return float(acc[s][k].sum())

    scen: dict[str, Any] = {}
    for s in SCENARIOS:
        rev, prof = total(s, "rev"), total(s, "profit")
        avg_inv = float((acc[s]["inv_sum"] / np.maximum(acc[s]["weeks"], 1)).sum())
        scen[s] = {"revenue": rev, "profit": prof, "units_sold": total(s, "units"),
                   "average_margin": prof / rev if rev else None,
                   "inventory_turnover_period": total(s, "units") / avg_inv if avg_inv else None,
                   "stockout_share": float(acc[s]["stockout"].sum() / max(rows_total, 1)),
                   "n_recommendations": int(rows_total), "n_constraint_violations": int(viol[s])}
    scen["ml"]["n_infeasible_conflicts"] = int(infeasible)

    rng = np.random.default_rng(cfg["project"]["random_seed"])
    boot: dict[str, Any] = {}
    for s in ("rule", "ml"):
        for k, name in (("profit", "profit_change_pct"), ("rev", "revenue_change_pct")):
            draws = []
            for _ in range(int(bt["bootstrap_draws"])):
                ii = rng.integers(0, n, n)
                base = acc["static"][k][ii].sum()
                draws.append((acc[s][k][ii].sum() - base) / abs(base) if abs(base) > 1e-9 else np.nan)
            lo, hi = np.nanpercentile(draws, [2.5, 97.5]) if len(draws) else (np.nan, np.nan)
            boot[f"{s}_{name}_ci95"] = [float(lo), float(hi)]
    for s in ("rule", "ml"):
        scen[s]["revenue_change_pct_vs_static"] = _pct(scen[s]["revenue"], scen["static"]["revenue"])
        scen[s]["profit_change_pct_vs_static"] = _pct(scen[s]["profit"], scen["static"]["profit"])
        scen[s]["share_products_profit_up"] = float((acc[s]["profit"] > acc["static"]["profit"] + 1e-9).mean())

    try:
        pred = model.predict(df)
        demand_acc = evaluate_predictions(df.assign(_pred=pred), "_pred")
    except Exception as exc:  # baseline models without price features etc.
        log.warning("demand accuracy at actual prices unavailable: %s", exc)
        demand_acc = None

    summary = {
        "period": {"start": str(df["week_start"].min()), "end": str(df["week_start"].max()),
                   "n_weeks": int(df["week_start"].nunique()), "n_products": int(n)},
        "settings": {"mode": mode, "objective": c.objective, "min_margin_pct": c.min_margin_pct,
                     "max_price_change_pct": c.max_price_change_pct, "competitor_band_pct": c.competitor_band_pct,
                     "cost_multiplier": cost_multiplier, "inventory_multiplier": inventory_multiplier,
                     "response_multiplier": response_multiplier},
        "scenarios": scen, "bootstrap_ci": boot,
        "actual_observed_reference": {"revenue": float(act_rev.sum()), "profit_at_synthetic_cost": float(act_profit.sum()),
                                      "note": "Observed prices and sales; profit uses synthetic cost."},
        "demand_accuracy_at_actual_prices_test": demand_acc,
        "assumptions": ASSUMPTIONS,
        "disclaimer": "Optimised outcomes are counterfactual model estimates, NOT observed revenue improvements.",
    }
    if return_weekly:
        return summary, pd.DataFrame(weekly)
    return summary
