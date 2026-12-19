"""Human-readable explanations and caveats for recommendations."""
from __future__ import annotations

from typing import Any

DISCLAIMER = ("Decision support only. Expected demand/revenue/profit are model-based estimates "
              "from observational data (not causal) and use synthetic cost/inventory/competitor "
              "inputs. Prices are never changed automatically; human approval is required.")

_LABELS = {
    "min_margin": "the minimum-margin floor", "max_decrease": "the maximum price-decrease limit",
    "price_floor": "the product price floor", "competitor_band": "the competitor price band",
    "max_increase": "the maximum price-increase limit", "price_ceiling": "the product price ceiling",
    "inventory_limit": "available inventory (demand exceeds stock)",
    "below_min_margin": "the minimum-margin requirement",
    "below_max_decrease": "the maximum price-decrease limit",
    "below_price_floor": "the product price floor",
    "below_competitor_band": "the lower competitor price limit",
    "above_max_increase": "the maximum price-increase limit",
    "above_price_ceiling": "the product price ceiling",
    "above_competitor_band": "the upper competitor price limit",
}


def build_explanation(rec: dict[str, Any], extra: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return (explanation lines, warnings) for one recommendation."""
    ex: list[str] = [rec["recommendation_reason"]]
    warn: list[str] = []
    cur, new, chg = rec["current_price"], rec["recommended_price"], rec["price_change_pct"]
    obj = rec["objective"]

    if rec["status"] == "infeasible_hold":
        ex.append("No price satisfies all constraints at once, so the current price is kept.")
        if rec["current_price_violations"]:
            violations = [_LABELS.get(k, k) for k in rec["current_price_violations"]]
            ex.append("The current price itself violates: " + ", ".join(violations) + ".")
        ex.append("Relax a constraint (e.g. allow a larger price change) or review cost/competitor inputs.")
    elif rec["status"] in ("optimized", "constraint_driven"):
        direction = "Raise" if new > cur else "Lower"
        ex.append(f"{direction} price from {cur:.2f} to {new:.2f} ({chg:+.1%}) for expected {obj}.")
        pc, rc = rec["profit_change_pct"], rec["revenue_change_pct"]
        ex.append(f"Model-estimated change vs current price: profit {pc:+.1%}, revenue {rc:+.1%}."
                  if pc is not None and rc is not None else "Estimated change vs current price is not defined (zero baseline).")
    if rec["binding_constraints"]:
        ex.append("Limited by " + "; ".join(_LABELS.get(k, k) for k in rec["binding_constraints"]) + ".")
    ex.append(f"Feasible price range: {rec['lower_bound']:.2f}-{rec['upper_bound']:.2f}." if rec["lower_bound"] is not None
              else "No feasible price range under the active constraints.")

    el = extra.get("elasticity", {})
    if el.get("value") is not None:
        ex.append(f"Elasticity used: {el['value']:.2f} (source: {el.get('source')}, confidence: {el.get('confidence')}).")
    src = extra.get("curve_source")
    if src == "elasticity_anchored":
        ex.append("Demand curve: anchored at the model forecast and scaled by elasticity "
                  "(the ML curve was not informative for this product).")
    else:
        ex.append("Demand curve: ML model prediction at each candidate price (monotone in price).")

    if el.get("confidence") in ("low", "very_low"):
        warn.append("Low-confidence elasticity (limited price variation); treat the size of the change cautiously.")
    if el.get("source") == "default_assumption":
        warn.append("Elasticity is a default assumption, not estimated from data.")
    if "inventory_limit" in rec["binding_constraints"]:
        warn.append("Expected demand exceeds inventory; sales are capped by stock.")
    if rec["margin_recommended"] is not None and rec["margin_recommended"] < 0.10:
        warn.append("Recommended margin is below 10%.")
    return ex, warn
