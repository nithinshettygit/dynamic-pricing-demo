"""Phase 2: scope, clean and label the M5 weekly panel."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.taxonomy import assign_m5_category
from src.features.schema import DEPT_CODES

CLEAN_COLUMNS = ["product_id", "item_id", "store_id", "state_id", "dept_id", "cat_id",
                 "dept_code", "cat_code", "m5_category_code", "m5_category",
                 "simulated_sku", "wm_yr_wk", "week_start", "units", "price"]


def clean_m5_panel(panel: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter to scope, drop pre-launch/partial weeks, add taxonomy.

    Dropped: rows without a price (item not yet sold: NOT zero demand), partial
    weeks, negative units, non-positive prices, and series shorter than
    ``scope.min_weeks``. Every step is counted in the returned report.
    """
    sc = cfg["scope"]
    rep: dict[str, Any] = {"rows_input": int(len(panel))}
    df = panel
    if sc.get("stores"):
        df = df[df["store_id"].isin(sc["stores"])]
    if sc.get("categories"):
        df = df[df["cat_id"].isin(sc["categories"])]
    rep["rows_after_scope"] = int(len(df))
    df = df.copy()
    for c in ("store_id", "item_id", "dept_id", "cat_id", "state_id"):
        df[c] = df[c].astype(str)

    df = df[df["has_price"]]
    rep["rows_after_dropping_prelaunch_no_price"] = int(len(df))
    if sc.get("drop_partial_weeks", True):
        df = df[df["days_in_week"] == 7]
    rep["rows_after_dropping_partial_weeks"] = int(len(df))
    df = df[(df["units"] >= 0) & (df["sell_price"] > 0)]
    rep["rows_after_value_checks"] = int(len(df))

    if sc.get("max_items_per_category"):
        rng = np.random.default_rng(cfg["project"]["random_seed"])
        keep: list[str] = []
        for _, g in df.groupby("cat_id"):
            items = np.array(sorted(g["item_id"].unique()))
            n = min(int(sc["max_items_per_category"]), len(items))
            keep += list(rng.choice(items, size=n, replace=False))
        df = df[df["item_id"].isin(keep)]
    df["product_id"] = df["item_id"] + "__" + df["store_id"]
    counts = df.groupby("product_id").size()
    df = df[df["product_id"].isin(counts[counts >= sc["min_weeks"]].index)]
    rep["rows_after_min_weeks"] = int(len(df))

    df = df.rename(columns={"sell_price": "price"})
    df["units"] = df["units"].astype("int32")
    df["price"] = df["price"].astype("float64")
    tax = assign_m5_category(df["item_id"], cfg)
    df = df.merge(tax.drop(columns=["is_simulated_mapping"]), on="item_id", how="left")
    df["dept_code"] = df["dept_id"].map(DEPT_CODES).fillna(-1).astype(int)
    df["week_start"] = pd.to_datetime(df["week_start"]).astype("datetime64[ns]")
    df = df.sort_values(["product_id", "week_start"]).reset_index(drop=True)
    df = df[CLEAN_COLUMNS]

    rep.update({
        "n_products": int(df["product_id"].nunique()),
        "n_weeks": int(df["week_start"].nunique()),
        "date_min": str(df["week_start"].min()), "date_max": str(df["week_start"].max()),
        "products_by_m5_category": df.drop_duplicates("product_id")["m5_category"].value_counts().to_dict(),
        "zero_sales_share": float((df["units"] == 0).mean()),
        "notes": ["Taxonomy is a SIMULATED mapping, not real external SKUs.",
                  "Prices remain in original M5 USD; only labels are simulated."],
    })
    return df, rep
