"""Rule-based pricing baseline (transparent heuristics, constraint-clamped)."""
from __future__ import annotations

import numpy as np

from src.optimization.constraints import PricingConstraints, compute_bounds


def rule_based_price(current, cost, inventory, mean_weekly_demand, competitor, floor, ceiling,
                     c: PricingConstraints, *, high_cover: float = 12.0, low_cover: float = 3.0,
                     step_pct: float = 0.05) -> np.ndarray:
    """Heuristic: discount when overstocked, raise when scarce, drift toward a
    cheaper competitor; always clamped to the feasible interval (hold if infeasible)."""
    current = np.asarray(current, float)
    cover = np.asarray(inventory, float) / np.maximum(np.asarray(mean_weekly_demand, float), 1e-6)
    target = current.copy()
    target = np.where(cover > high_cover, current * (1 - step_pct), target)
    target = np.where(cover < low_cover, current * (1 + step_pct), target)
    comp = np.asarray(competitor, float)
    cheaper = ~np.isnan(comp) & (target > comp * 1.05)
    target = np.where(cheaper, (target + comp) / 2, target)
    b = compute_bounds(current, cost, comp, floor, ceiling, c)
    out = np.clip(target, b["lo"], b["hi"])
    out = np.round(np.round(out / c.price_increment) * c.price_increment, 6)
    out = np.clip(out, b["lo"], b["hi"])
    return np.where(b["feasible"], out, current)
