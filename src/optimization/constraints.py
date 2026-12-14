"""Pricing constraints and feasible price bounds (vectorised)."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Optional

import numpy as np

LOW_NAMES = ["min_margin", "max_decrease", "price_floor", "competitor_band"]
HIGH_NAMES = ["max_increase", "price_ceiling", "competitor_band"]
TOL = 1e-6


@dataclass(frozen=True)
class PricingConstraints:
    """Business constraints. Margin is on price: (p - cost) / p >= min_margin_pct."""
    min_margin_pct: float = 0.15
    max_price_change_pct: float = 0.10
    competitor_band_pct: Optional[float] = 0.15
    price_increment: float = 0.01
    objective: str = "profit"

    def __post_init__(self) -> None:
        if not 0 <= self.min_margin_pct < 0.95:
            raise ValueError("min_margin_pct must be in [0, 0.95)")
        if not 0 < self.max_price_change_pct <= 1:
            raise ValueError("max_price_change_pct must be in (0, 1]")
        if self.competitor_band_pct is not None and self.competitor_band_pct < 0:
            raise ValueError("competitor_band_pct must be >= 0")
        if self.price_increment <= 0:
            raise ValueError("price_increment must be > 0")
        if self.objective not in ("profit", "revenue"):
            raise ValueError("objective must be 'profit' or 'revenue'")

    @classmethod
    def from_config(cls, cfg: dict[str, Any], **overrides: Any) -> "PricingConstraints":
        p = cfg["pricing"]
        base = cls(min_margin_pct=p["min_margin_pct"], max_price_change_pct=p["max_price_change_pct"],
                   competitor_band_pct=p.get("competitor_band_pct"),
                   price_increment=p.get("price_increment", 0.01), objective=p.get("objective", "profit"))
        clean = {k: v for k, v in overrides.items() if v is not None and k in base.__dataclass_fields__}
        return replace(base, **clean)


def _nz(a: Any, fill: float, n: int) -> np.ndarray:
    arr = np.broadcast_to(np.asarray(a, dtype=float), (n,)).astype(float)
    return np.where(np.isnan(arr), fill, arr)


def compute_bounds(current, cost, competitor, floor, ceiling, c: PricingConstraints) -> dict[str, Any]:
    """Feasible price interval per product, rounded inward to the price grid.

    Returns arrays ``lo``/``hi`` (on the increment grid), ``feasible``, the
    unrounded ``lows``/``highs`` stacks (for violation checks) and which
    constraint is binding at each end.
    """
    current = np.atleast_1d(np.asarray(current, dtype=float))
    n = current.shape[0]
    cost = _nz(cost, np.nan, n)
    comp = np.broadcast_to(np.asarray(competitor, dtype=float), (n,)).astype(float)
    ninf, pinf = -np.inf, np.inf
    band = c.competitor_band_pct
    comp_lo = np.where(np.isnan(comp) | (band is None), ninf, comp * (1 - (band or 0)))
    comp_hi = np.where(np.isnan(comp) | (band is None), pinf, comp * (1 + (band or 0)))
    lows = np.stack([cost / (1 - c.min_margin_pct), current * (1 - c.max_price_change_pct),
                     _nz(floor, ninf, n), comp_lo])
    highs = np.stack([current * (1 + c.max_price_change_pct), _nz(ceiling, pinf, n), comp_hi])
    lo_raw, hi_raw = lows.max(axis=0), highs.min(axis=0)
    inc = c.price_increment
    lo = np.round(np.ceil(lo_raw / inc - 1e-9) * inc, 6)
    hi = np.round(np.floor(hi_raw / inc + 1e-9) * inc, 6)
    return {"lo": lo, "hi": hi, "lo_raw": lo_raw, "hi_raw": hi_raw, "feasible": lo <= hi,
            "lows": lows, "highs": highs,
            "lo_binding": np.array(LOW_NAMES)[lows.argmax(axis=0)],
            "hi_binding": np.array(HIGH_NAMES)[highs.argmin(axis=0)]}


def violation_masks(price, bounds: dict[str, Any]) -> dict[str, np.ndarray]:
    """Boolean mask per constraint: where ``price`` violates it (tolerance 1e-6)."""
    price = np.atleast_1d(np.asarray(price, dtype=float))
    out = {}
    for i, name in enumerate(LOW_NAMES):
        out[f"below_{name}"] = price < bounds["lows"][i] - TOL
    for i, name in enumerate(HIGH_NAMES):
        out[f"above_{name}"] = price > bounds["highs"][i] + TOL
    return out


def violation_count(price, bounds: dict[str, Any]) -> np.ndarray:
    """Number of violated constraints per row."""
    return np.sum(list(violation_masks(price, bounds).values()), axis=0)


def check_constraints(price: float, current: float, cost: float, competitor: float | None,
                      floor: float | None, ceiling: float | None, c: PricingConstraints) -> list[str]:
    """Names of constraints violated by a single price (empty list = feasible)."""
    b = compute_bounds([current], [cost], [np.nan if competitor is None else competitor],
                       [np.nan if floor is None else floor], [np.nan if ceiling is None else ceiling], c)
    return [k for k, m in violation_masks([price], b).items() if bool(m[0])]
