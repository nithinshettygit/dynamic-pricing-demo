"""Schema checks and read-only validation for the M5 (Walmart) dataset."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

CALENDAR_COLS = ["date", "wm_yr_wk", "weekday", "wday", "month", "year", "d",
                 "event_name_1", "event_type_1", "event_name_2", "event_type_2",
                 "snap_CA", "snap_TX", "snap_WI"]
PRICE_COLS = ["store_id", "item_id", "wm_yr_wk", "sell_price"]
SALES_ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
PANEL_COLS = ["store_id", "item_id", "dept_id", "cat_id", "state_id", "wm_yr_wk",
              "week_start", "units", "days_in_week", "sell_price", "has_price"]


class SchemaError(ValueError):
    """Raised when M5 source data does not match the required schema."""


def require_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SchemaError(f"{name}: missing required columns {missing}")


def validate_m5_schema(calendar: pd.DataFrame, prices: pd.DataFrame, sales: pd.DataFrame) -> None:
    require_columns(calendar, CALENDAR_COLS, "calendar.csv")
    require_columns(prices, PRICE_COLS, "sell_prices.csv")
    require_columns(sales, SALES_ID_COLS, "sales_train_*.csv")
    if not any(c.startswith("d_") for c in sales.columns):
        raise SchemaError("sales file has no d_<n> day columns")


def price_variation(prices: pd.DataFrame, weeks: set[int], thresholds: list[int]) -> dict[str, Any]:
    """Weekly price-change diagnostics per store-item series (read-only)."""
    p = prices.loc[prices["wm_yr_wk"].isin(weeks), PRICE_COLS].copy()
    p["sell_price"] = p["sell_price"].round(2)
    p = p.sort_values(["store_id", "item_id", "wm_yr_wk"])
    keys = ["store_id", "item_id"]
    prev = p.groupby(keys, observed=True)["sell_price"].shift()
    changed = prev.notna() & (p["sell_price"] != prev)
    p["_chg"] = changed
    rel = (p["sell_price"] / prev - 1).abs()
    per = p.groupby(keys, observed=True).agg(
        n_weeks=("sell_price", "size"), n_distinct=("sell_price", "nunique"),
        n_changes=("_chg", "sum"))
    per["cat_id"] = per.index.get_level_values("item_id").astype(str).str.split("_").str[0]
    n = len(per)
    out: dict[str, Any] = {
        "n_series_with_prices": int(n),
        "share_of_series_weeks_with_price_change": float(changed.sum() / max(len(p), 1)),
        "abs_pct_change_quantiles": {
            str(q): float(rel[changed].quantile(q)) if changed.any() else None
            for q in (0.5, 0.9, 0.99)},
    }
    for k in thresholds:
        ok = per["n_changes"] >= k
        out[f"share_series_ge_{k}_changes"] = float(ok.mean()) if n else 0.0
        out[f"n_series_ge_{k}_changes"] = int(ok.sum())
    out["by_category"] = {
        str(cat): {"n_series": int(len(g)),
                   "share_ge_3_changes": float((g["n_changes"] >= 3).mean()),
                   "median_changes": float(g["n_changes"].median())}
        for cat, g in per.groupby("cat_id")}
    return out


def build_m5_validation_report(calendar: pd.DataFrame, prices: pd.DataFrame,
                               sales: pd.DataFrame, panel: pd.DataFrame,
                               cfg: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-serialisable validation report. Never mutates inputs."""
    v = cfg["validation_m5"]
    errors: list[str] = []
    warnings: list[str] = []
    validate_m5_schema(calendar, prices, sales)
    require_columns(panel, PANEL_COLS, "weekly panel")

    n_series = int(panel[["store_id", "item_id"]].drop_duplicates().shape[0])
    if n_series < v["min_series"]:
        warnings.append(f"Only {n_series:,} series; the full dataset has 30,490.")
    if (panel["units"] < 0).any():
        errors.append("Negative weekly unit sales found.")
    if (prices["sell_price"] <= 0).any():
        errors.append("Non-positive sell_price values found.")
    if prices["sell_price"].isna().any():
        errors.append("Missing sell_price values in sell_prices.csv.")

    has_price = panel["has_price"]
    sold = panel.loc[has_price]
    zero_by_cat = (sold.assign(_z=sold["units"] == 0)
                   .groupby("cat_id", observed=True)["_z"].mean().to_dict())
    pv = price_variation(prices, set(panel["wm_yr_wk"].unique()), v["price_change_thresholds"])
    if pv.get("share_series_ge_3_changes", 0.0) < v["min_share_series_ge3_changes"]:
        warnings.append("Few series have >=3 weekly price changes: elasticity will be thin.")

    report = {
        "dataset": "m5",
        "n_panel_rows": int(len(panel)),
        "n_series": n_series,
        "n_weeks": int(panel["wm_yr_wk"].nunique()),
        "n_items": int(panel["item_id"].nunique()),
        "n_stores": int(panel["store_id"].nunique()),
        "date_min": str(panel["week_start"].min()),
        "date_max": str(panel["week_start"].max()),
        "n_partial_weeks": int((panel.drop_duplicates("wm_yr_wk")["days_in_week"] < 7).sum()),
        "n_prelaunch_rows_no_price": int((~has_price).sum()),
        "share_zero_sales_weeks_by_category": {str(k): float(x) for k, x in zero_by_cat.items()},
        "price_variation": pv,
        "errors": errors,
        "warnings": warnings,
        "notes": ["Rows without a price are pre-launch weeks (item not yet sold), "
                  "not true zero demand; cleaning must exclude them."],
    }
    report["status"] = "failed" if errors else ("passed_with_warnings" if warnings else "passed")
    return report
