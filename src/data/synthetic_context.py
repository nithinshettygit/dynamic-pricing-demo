"""SYNTHETIC business context (cost, inventory, competitor, floors/ceilings).

Nothing here is real. Values are generated per product from a seeded RNG and
only from information at or before the training cutoff. Column names are
prefixed ``synthetic_`` so they cannot be mistaken for observed data.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd

STATIC_COLS = ["item_id", "store_id", "state_id", "dept_id", "cat_id",
               "m5_category_code", "m5_category", "simulated_sku"]


def generate_business_context(clean: pd.DataFrame, cfg: dict[str, Any],
                              train_end: pd.Timestamp) -> pd.DataFrame:
    sc = cfg["synthetic_context"]
    seed = cfg["project"]["random_seed"] + sc["seed_offset"]
    static = clean.groupby("product_id").first()[STATIC_COLS]
    rows = []
    for pid, g in clean.groupby("product_id", sort=True):
        tr = g[g["week_start"] <= train_end]
        basis = "train_period"
        if len(tr) < 8:
            tr, basis = g.head(26), "first_26_weeks"
        ref = float(tr["price"].median())
        mean_u = float(tr["units"].mean())
        code = static.loc[pid, "m5_category_code"]
        rng = np.random.default_rng([seed, int(hashlib.md5(pid.encode()).hexdigest()[:8], 16)])
        lo, hi = sc["cost_ratio_by_category"].get(code, sc["default_cost_ratio"])
        cost = max(round(ref * rng.uniform(lo, hi), 2), 0.01)
        cover = rng.uniform(*sc["inventory_cover_weeks"])
        rows.append({
            "product_id": pid,
            "reference_price": round(ref, 2),
            "train_mean_weekly_units": mean_u,
            "synthetic_unit_cost": cost,
            "synthetic_inventory_on_hand": float(max(5, np.ceil(mean_u * cover))),
            "synthetic_competitor_price": round(ref * float(np.exp(rng.normal(0, sc["competitor_price_sigma"]))), 2),
            "synthetic_price_floor": round(cost * sc["price_floor_cost_mult"], 2),
            "synthetic_price_ceiling": round(ref * sc["price_ceiling_mult"], 2),
            "context_basis": basis,
        })
    ctx = pd.DataFrame(rows).merge(static.reset_index(), on="product_id", how="left")
    ctx["is_synthetic_business_context"] = True
    ctx["is_simulated_mapping"] = True
    ctx["synthetic_seed"] = seed
    ctx["simulated_name"] = "[SIMULATED] " + ctx["m5_category"] + " (" + ctx["simulated_sku"] + ")"
    return ctx
