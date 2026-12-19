"""Price optimiser: constrained grid search + SciPy refinement.

The optimiser is demand-model agnostic: it takes any ``demand_fn`` mapping a
(n x k) price matrix to (n x k) expected demand. Expected units sold are
capped at available inventory; profit = (p - cost) * units, revenue = p * units.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from src.optimization.constraints import PricingConstraints, compute_bounds, violation_masks

DemandFn = Callable[[np.ndarray], np.ndarray]


def _pct(new: float, old: float) -> float | None:
    return float((new - old) / abs(old)) if abs(old) > 1e-9 else None


def _impact(label: str, current: float, recommended: float) -> str:
    change = _pct(recommended, current)
    if change is None:
        return (
            f"Expected {label} changes from {current:.2f} to {recommended:.2f}; "
            "percentage change is undefined for a zero current value."
        )
    direction = "increases" if change > 0 else "decreases" if change < 0 else "is unchanged"
    return f"Expected {label} {direction} by {abs(change):.1%} versus the actual current price."


def _objective(price, demand, inv, cost, objective):
    sold = np.minimum(np.maximum(demand, 0.0), inv)
    return (price - cost) * sold if objective == "profit" else price * sold


def optimize_grid(demand_fn: DemandFn, current, cost, inventory, bounds: dict[str, Any],
                  objective: str, n_candidates: int, increment: float) -> dict[str, np.ndarray]:
    """Evaluate a feasible candidate grid per product and pick the best price.

    Infeasible rows (no price satisfies all constraints) are held at the current
    price. A feasible current price is included exactly; ties favor it.
    """
    current = np.asarray(current, float)
    feas = bounds["feasible"]
    lo = np.where(feas, bounds["lo"], current)
    hi = np.where(feas, bounds["hi"], current)
    grid = np.linspace(0, 1, n_candidates)[None, :] * (hi - lo)[:, None] + lo[:, None]
    grid = np.round(np.clip(np.round(grid / increment) * increment, lo[:, None], hi[:, None]), 6)
    current_violations = violation_masks(current, bounds)
    current_feasible = feas & ~np.any(np.stack(list(current_violations.values())), axis=0)
    current_candidate = np.where(current_feasible, current, lo)
    cands = np.concatenate([grid, current_candidate[:, None]], axis=1)
    cands = np.where(feas[:, None], cands, current[:, None])
    demand = np.maximum(demand_fn(cands), 0.0)
    inv = np.where(np.isnan(inventory), np.inf, np.asarray(inventory, float))[:, None]
    cost_c = np.asarray(cost, float)[:, None]
    obj = _objective(cands, demand, inv, cost_c, objective)
    best = obj.max(axis=1, keepdims=True)
    near = obj >= best - 1e-9 * np.maximum(1.0, np.abs(best))
    idx = np.where(near, np.abs(cands - current[:, None]), np.inf).argmin(axis=1)
    rows = np.arange(len(current))
    return {"price": cands[rows, idx], "cands": cands, "demand": demand, "obj": obj, "idx": idx}


def _refine_row(demand_fn: DemandFn, i: int, price_vec: np.ndarray, lo: float, hi: float,
                cost: float, inv: float, objective: str, step: float, inc: float) -> float:
    """Bounded scalar refinement around the grid optimum for product ``i``."""
    from scipy.optimize import minimize_scalar
    p0 = float(price_vec[i])
    a, b = max(lo, p0 - step), min(hi, p0 + step)
    if b - a < inc:
        return p0

    def value(p: float) -> float:
        P = price_vec[:, None].copy()
        P[i, 0] = p
        d = max(float(demand_fn(P)[i, 0]), 0.0)
        return float(_objective(p, d, inv, cost, objective))

    res = minimize_scalar(lambda p: -value(p), bounds=(a, b), method="bounded",
                          options={"xatol": inc / 4})
    p1 = float(np.clip(round(res.x / inc) * inc, lo, hi))
    return p1 if value(p1) > value(p0) + 1e-12 else p0


class PriceOptimizer:
    """Constrained price recommender (see module docstring)."""

    def __init__(self, constraints: PricingConstraints, n_candidates: int = 41,
                 refine: bool = True, refine_max_products: int = 25) -> None:
        self.c = constraints
        self.n_candidates = n_candidates
        self.refine = refine
        self.refine_max = refine_max_products

    def recommend_many(self, frame: pd.DataFrame, demand_fn: DemandFn) -> list[dict[str, Any]]:
        """``frame`` columns: product_id, current_price, unit_cost, inventory,
        competitor_price, price_floor, price_ceiling (NaN = not set)."""
        c = self.c
        cur = frame["current_price"].to_numpy(float)
        cost = frame["unit_cost"].to_numpy(float)
        inv = frame["inventory"].to_numpy(float)
        comp = frame["competitor_price"].to_numpy(float)
        flo = frame["price_floor"].to_numpy(float)
        cei = frame["price_ceiling"].to_numpy(float)
        n = len(frame)

        b = compute_bounds(cur, cost, comp, flo, cei, c)
        res = optimize_grid(demand_fn, cur, cost, inv, b, c.objective, self.n_candidates, c.price_increment)
        price = res["price"].copy()
        refined = np.zeros(n, bool)
        if self.refine and n <= self.refine_max:
            step = (b["hi"] - b["lo"]) / max(self.n_candidates - 1, 1)
            for i in range(n):
                if b["feasible"][i]:
                    p = _refine_row(demand_fn, i, price, b["lo"][i], b["hi"][i], cost[i],
                                    np.inf if np.isnan(inv[i]) else inv[i], c.objective, step[i], c.price_increment)
                    refined[i] = p != price[i]
                    price[i] = p

        d_cur = np.maximum(demand_fn(cur[:, None])[:, 0], 0)
        d_rec = np.maximum(demand_fn(price[:, None])[:, 0], 0)
        inv_eff = np.where(np.isnan(inv), np.inf, inv)
        u_cur, u_rec = np.minimum(d_cur, inv_eff), np.minimum(d_rec, inv_eff)
        viol_rec = violation_masks(price, b)
        viol_cur = violation_masks(cur, b)

        out: list[dict[str, Any]] = []
        for i in range(n):
            feas = bool(b["feasible"][i])
            current_violations = [k for k, m in viol_cur.items() if bool(m[i])]
            current_feasible = feas and not current_violations
            revenue_current = cur[i] * u_cur[i]
            profit_current = (cur[i] - cost[i]) * u_cur[i]
            revenue_recommended = price[i] * u_rec[i]
            profit_recommended = (price[i] - cost[i]) * u_rec[i]
            current_objective = profit_current if c.objective == "profit" else revenue_current
            recommended_objective = profit_recommended if c.objective == "profit" else revenue_recommended
            improvement_tolerance = 1e-9 * max(1.0, abs(current_objective))

            if current_feasible and recommended_objective <= current_objective + improvement_tolerance:
                price[i] = cur[i]
                d_rec[i], u_rec[i] = d_cur[i], u_cur[i]
                revenue_recommended, profit_recommended = revenue_current, profit_current
                recommended_objective = current_objective
                refined[i] = False

            binding: list[str] = []
            if feas:
                if price[i] <= b["lo"][i] + c.price_increment / 2:
                    binding.append(str(b["lo_binding"][i]))
                if price[i] >= b["hi"][i] - c.price_increment / 2:
                    binding.append(str(b["hi_binding"][i]))
            if d_rec[i] > inv_eff[i] + 1e-9:
                binding.append("inventory_limit")
            if not feas:
                status = "infeasible_hold"
            elif current_violations:
                status = "constraint_driven"
            elif recommended_objective > current_objective + improvement_tolerance:
                status = "optimized"
            else:
                other_candidates = np.abs(res["cands"][i] - cur[i]) >= 1e-9
                tied_alternative = bool(np.any(
                    other_candidates
                    & (np.abs(res["obj"][i] - current_objective) <= improvement_tolerance)
                ))
                status = "no_change" if tied_alternative else "no_improvement"

            objective_change = _pct(recommended_objective, current_objective)
            if status == "infeasible_hold":
                reason = "No feasible price satisfies all active constraints; the current price is held."
            elif status == "constraint_driven":
                reason = (
                    "Constraint-driven recommendation: current price violates "
                    f"{', '.join(current_violations)}. The selected feasible price maximizes expected "
                    f"{c.objective} among feasible candidates."
                )
                reason += " " + _impact(c.objective, current_objective, recommended_objective)
                if c.objective != "profit" and profit_recommended < profit_current - improvement_tolerance:
                    reason += " " + _impact("profit", profit_current, profit_recommended)
            elif status == "optimized":
                reason = f"Current price is feasible; {_impact(c.objective, current_objective, recommended_objective)}"
            elif status == "no_change":
                reason = (
                    f"Current price is retained because it ties the best feasible expected {c.objective}; "
                    "ties favor avoiding an unnecessary price change."
                )
            else:
                reason = (
                    f"Current price is retained because no feasible alternative improves expected {c.objective}."
                )

            out.append({
                "product_id": str(frame["product_id"].iloc[i]),
                "objective": c.objective, "status": status,
                "current_price": float(cur[i]), "recommended_price": float(price[i]),
                "price_change_pct": _pct(price[i], cur[i]),
                "lower_bound": float(b["lo"][i]) if feas else None,
                "upper_bound": float(b["hi"][i]) if feas else None,
                "binding_constraints": sorted(set(binding)),
                "current_price_violations": current_violations,
                "constraint_violations": [k for k, m in viol_rec.items() if bool(m[i])],
                "unit_cost": float(cost[i]),
                "inventory": None if np.isnan(inv[i]) else float(inv[i]),
                "competitor_price": None if np.isnan(comp[i]) else float(comp[i]),
                "expected_demand_current": float(d_cur[i]), "expected_demand_recommended": float(d_rec[i]),
                "expected_units_current": float(u_cur[i]), "expected_units_recommended": float(u_rec[i]),
                "expected_revenue_current": float(revenue_current),
                "expected_revenue_recommended": float(revenue_recommended),
                "expected_profit_current": float(profit_current),
                "expected_profit_recommended": float(profit_recommended),
                "revenue_change_pct": _pct(revenue_recommended, revenue_current),
                "profit_change_pct": _pct(profit_recommended, profit_current),
                "current_objective_value": float(current_objective),
                "recommended_objective_value": float(recommended_objective),
                "objective_change_pct": objective_change,
                "recommendation_reason": reason,
                "margin_current": float((cur[i] - cost[i]) / cur[i]) if cur[i] > 0 else None,
                "margin_recommended": float((price[i] - cost[i]) / price[i]) if price[i] > 0 else None,
                "refined_with_scipy": bool(refined[i]),
            })
        return out
