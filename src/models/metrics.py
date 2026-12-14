"""Forecast accuracy metrics: MAE, RMSE, WAPE (aggregate, product, category)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def wape(y: np.ndarray, p: np.ndarray) -> float:
    """Weighted absolute percentage error = sum|y-p| / sum|y| (nan if no demand)."""
    y = np.asarray(y, float)
    denom = float(np.sum(np.abs(y)))
    return float(np.sum(np.abs(y - np.asarray(p, float))) / denom) if denom > 0 else float("nan")


def evaluate_predictions(df: pd.DataFrame, pred_col: str, y_col: str = "units") -> dict[str, Any]:
    """Aggregate + product-level + per-category accuracy for one prediction column."""
    y, p = df[y_col].to_numpy(float), df[pred_col].to_numpy(float)
    out: dict[str, Any] = {"aggregate": {"mae": mae(y, p), "rmse": rmse(y, p),
                                         "wape": wape(y, p), "n_rows": int(len(df))}}
    tmp = pd.DataFrame({"product_id": df["product_id"].to_numpy(),
                        "ae": np.abs(y - p), "y": y})
    grp = tmp.groupby("product_id").agg(ae=("ae", "sum"), ys=("y", "sum"), n=("y", "size"))
    ok = grp["ys"] > 0
    pw = grp.loc[ok, "ae"] / grp.loc[ok, "ys"]
    out["product_level"] = {
        "n_products": int(len(grp)), "n_products_with_sales": int(ok.sum()),
        "median_wape": float(pw.median()) if len(pw) else float("nan"),
        "p90_wape": float(pw.quantile(0.9)) if len(pw) else float("nan"),
        "mean_mae": float((grp["ae"] / grp["n"]).mean()),
    }
    if "m5_category_code" in df.columns:
        by = {}
        for code, g in df.groupby("m5_category_code"):
            gy, gp = g[y_col].to_numpy(float), g[pred_col].to_numpy(float)
            by[str(code)] = {"mae": mae(gy, gp), "wape": wape(gy, gp), "n_rows": int(len(g))}
        out["by_category"] = by
    return out
