"""SIMULATED M5 category taxonomy.

M5 items are labelled with simulated M5 category names by a deterministic hash.
This is a labelling exercise for the POC: the items are not real external SKUs
and retain the demand/price behaviour of the original M5 products.
"""
from __future__ import annotations

import hashlib
from typing import Any

import pandas as pd


def category_codes(cfg: dict[str, Any]) -> list[str]:
    return [c["code"] for c in cfg["taxonomy"]["categories"]]


def assign_m5_category(item_ids: pd.Series, cfg: dict[str, Any]) -> pd.DataFrame:
    """Return one row per unique item with its simulated M5 category."""
    cats = cfg["taxonomy"]["categories"]
    seed = cfg["project"]["random_seed"]
    uniq = pd.Series(pd.unique(item_ids.astype(str)), name="item_id")
    h = uniq.map(lambda s: int(hashlib.md5(f"{seed}:{s}".encode()).hexdigest()[:12], 16))
    idx = (h % len(cats)).astype(int)
    out = pd.DataFrame({
        "item_id": uniq,
        "cat_code": idx,
        "m5_category_code": [cats[i]["code"] for i in idx],
        "m5_category": [cats[i]["name"] for i in idx],
        "simulated_sku": [f"SIM-{cats[i]['code']}-{x % 100000:05d}" for i, x in zip(idx, h)],
    })
    out["is_simulated_mapping"] = True
    return out
