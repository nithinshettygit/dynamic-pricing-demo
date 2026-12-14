"""SYNTHETIC product-week data with KNOWN elasticity (tests and offline demo).

This is not M5 and not real. It exists to (a) unit-test the pipeline,
(b) validate that the machinery recovers a known elasticity, and (c) let the
local app run end-to-end without Colab or downloads.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.features.schema import DEPT_CODES

TRUE_ELASTICITY = {"HOBBIES": -2.2, "HOUSEHOLD": -1.6, "FOODS": -1.5}


def make_synthetic_panel(cfg: dict[str, Any], n_products: int = 40, n_weeks: int = 130,
                         seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean_panel, daily_calendar) in the same schema as real cleaned M5."""
    rng = np.random.default_rng(seed)
    cats = cfg["taxonomy"]["categories"]
    start = pd.Timestamp("2013-01-05")
    weeks = pd.date_range(start, periods=n_weeks, freq="7D")
    rows = []
    for i in range(n_products):
        cat = cats[i % len(cats)]
        eps = TRUE_ELASTICITY.get(cat["code"], -1.5)
        base_p = float(rng.uniform(4, 40))
        lam = float(rng.lognormal(1.5, 0.6))
        promo_left, level = 0, 1.0
        for t, w in enumerate(weeks):
            if promo_left == 0 and rng.random() < 0.12:
                level, promo_left = float(rng.choice([0.8, 0.85, 0.9, 1.1, 1.15])), int(rng.integers(1, 4))
            elif promo_left > 0:
                promo_left -= 1
                if promo_left == 0:
                    level = 1.0
            price = round(base_p * level, 2)
            season = 1 + 0.25 * np.sin(2 * np.pi * (t % 52) / 52)
            units = int(rng.poisson(lam * season * (price / base_p) ** eps))
            dept_id = f"{cat['code']}_1"
            rows.append((f"ITEM_{i:03d}__CA_1", f"ITEM_{i:03d}", "CA_1", "CA", dept_id, cat["code"],
                         DEPT_CODES[dept_id], i % len(cats), cat["code"], cat["name"],
                         f"SIM-{cat['code']}-{i:05d}", 11100 + t, w, units, price))
    clean = pd.DataFrame(rows, columns=["product_id", "item_id", "store_id", "state_id", "dept_id", "cat_id",
                                        "dept_code", "cat_code", "m5_category_code", "m5_category",
                                        "simulated_sku", "wm_yr_wk", "week_start", "units", "price"])
    days = pd.date_range(start, periods=(n_weeks + 4) * 7, freq="D")
    cal = pd.DataFrame({"date": days.strftime("%Y-%m-%d"),
                        "wm_yr_wk": 11100 + (np.arange(len(days)) // 7),
                        "event_name_1": np.where(rng.random(len(days)) < 0.03, "Event", None),
                        "event_name_2": None,
                        "snap_CA": (rng.random(len(days)) < 0.33).astype(int),
                        "snap_TX": 0, "snap_WI": 0})
    return clean, cal
