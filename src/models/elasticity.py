"""Price elasticity via log-log regression (observational association).

IMPORTANT: these are NOT causal elasticities. Price changes in the data are
promotions/markdowns, correlated with seasonality, stock and marketing.
We control for events/SNAP/seasonality and product fixed effects, shrink noisy
product estimates toward category estimates, and flag products with too little
price variation instead of forcing an estimate.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
CONTROL_COLS = ["n_event_days", "n_snap_days", "wk_sin", "wk_cos"]


def price_variation_diagnostics(df: pd.DataFrame, ecfg: dict[str, Any]) -> pd.DataFrame:
    """Per-product identification diagnostics and a ``sufficient_variation`` flag."""
    d = df.sort_values(["product_id", "week_start"]).copy()
    d["_lp"] = np.log(d["price"].clip(lower=1e-6))
    d["_chg"] = d.groupby("product_id")["price"].diff().abs() > 0.0049
    g = d.groupby("product_id")
    out = pd.DataFrame({
        "n_obs": g.size(),
        "n_pos_obs": d[d["units"] > 0].groupby("product_id").size(),
        "n_distinct_prices": g["price"].apply(lambda s: s.round(2).nunique()),
        "n_price_changes": g["_chg"].sum(),
        "log_price_std": g["_lp"].std(),
    })
    out["n_pos_obs"] = out["n_pos_obs"].fillna(0).astype(int)
    out["n_price_changes"] = out["n_price_changes"].astype(int)
    reasons = []
    for _, r in out.iterrows():
        why = []
        if r["n_pos_obs"] < ecfg["min_pos_obs"]:
            why.append("few_positive_sales_weeks")
        if r["n_price_changes"] < ecfg["min_price_changes"]:
            why.append("few_price_changes")
        if not (r["log_price_std"] >= ecfg["min_log_price_std"]):
            why.append("low_price_dispersion")
        reasons.append(",".join(why))
    out["insufficient_reason"] = reasons
    out["sufficient_variation"] = out["insufficient_reason"] == ""
    return out


def _ols(y: np.ndarray, X: np.ndarray, cluster: np.ndarray | None = None) -> tuple[float, float]:
    """Return (coef, se) of column 0 of X (log price). NaN on failure."""
    import statsmodels.api as sm
    try:
        if np.linalg.matrix_rank(X) < X.shape[1]:
            return float("nan"), float("nan")
        if cluster is None:
            res = sm.OLS(y, X).fit(cov_type="HC1")
        else:
            res = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": cluster})
        return float(res.params[0]), float(res.bse[0])
    except Exception as exc:  # singular / degenerate data
        log.debug("OLS failed: %s", exc)
        return float("nan"), float("nan")


def _product_slope(g: pd.DataFrame) -> tuple[float, float]:
    y = np.log(g["units"].to_numpy(float))
    X = np.column_stack([np.log(g["price"].to_numpy(float)), np.ones(len(g)),
                         g[CONTROL_COLS].to_numpy(float)])
    b, se = _ols(y, X)
    if np.isnan(b):                       # retry without controls
        b, se = _ols(y, X[:, :2])
    return b, se


def _category_fe(reg: pd.DataFrame) -> tuple[float, float, int]:
    """Within-product (fixed effects) pooled slope with cluster-robust SE."""
    if reg["product_id"].nunique() < 2:
        return float("nan"), float("nan"), int(reg["product_id"].nunique())
    cols = ["y", "x"] + CONTROL_COLS + ["t"]
    d = reg[["product_id"] + cols].copy()
    d[cols] = d[cols] - d.groupby("product_id")[cols].transform("mean")
    cluster = pd.factorize(d["product_id"])[0]
    b, se = _ols(d["y"].to_numpy(float), d[["x"] + CONTROL_COLS + ["t"]].to_numpy(float), cluster)
    return b, se, int(reg["product_id"].nunique())


def estimate_elasticities(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Estimate per-product elasticities with shrinkage and fallbacks.

    ``df`` needs: product_id, m5_category_code, units, price, week_start and
    the control columns. Returns one row per product (see ``elasticity_source``).
    """
    ecfg = cfg["elasticity"]
    lo_clip, hi_clip = ecfg["clip"]
    diag = price_variation_diagnostics(df, ecfg)
    cat_of = df.drop_duplicates("product_id").set_index("product_id")["m5_category_code"]

    reg = df[(df["units"] > 0) & (df["price"] > 0)].copy()
    reg["y"], reg["x"] = np.log(reg["units"].astype(float)), np.log(reg["price"])
    reg["t"] = (reg["week_start"] - reg["week_start"].min()).dt.days / 365.25
    reg = reg[reg["product_id"].isin(diag.index[diag["n_pos_obs"] >= ecfg["min_pos_obs"]])]

    rows = []
    for pid, g in reg.groupby("product_id"):
        if diag.loc[pid, "sufficient_variation"]:
            b, se = _product_slope(g)
            rows.append((pid, b, se))
    prod = pd.DataFrame(rows, columns=["product_id", "beta_raw", "se_raw"]).set_index("product_id")

    cat_est: dict[str, tuple[float, float, int]] = {}
    for code, g in reg.groupby("m5_category_code"):
        cat_est[str(code)] = _category_fe(g)
    glob = _category_fe(reg) if len(reg) else (float("nan"), float("nan"), 0)

    out = diag.join(prod, how="left")
    out["m5_category_code"] = cat_of.reindex(out.index).astype(str)
    out["beta_category"] = out["m5_category_code"].map(lambda c: cat_est.get(c, (np.nan,))[0])
    out["se_category"] = out["m5_category_code"].map(lambda c: cat_est.get(c, (np.nan, np.nan))[1])

    # Empirical-Bayes shrinkage of product estimates toward their category estimate.
    out["beta_shrunk"] = np.nan
    for code, idx in out.groupby("m5_category_code").groups.items():
        sub = out.loc[idx]
        ok = sub["beta_raw"].notna() & sub["se_raw"].notna() & sub["beta_category"].notna()
        if ok.sum() == 0:
            continue
        s = sub[ok]
        tau2 = max(float(np.var(s["beta_raw"], ddof=1) - np.mean(s["se_raw"] ** 2)) if len(s) > 1 else 0.0, 0.0)
        w = tau2 / (tau2 + s["se_raw"] ** 2) if tau2 > 0 else pd.Series(0.0, index=s.index)
        out.loc[s.index, "beta_shrunk"] = w * s["beta_raw"] + (1 - w) * s["beta_category"]

    fallback = float(ecfg["fallback_elasticity"])
    final, source, conf = [], [], []
    for pid, r in out.iterrows():
        bs, bc = r["beta_shrunk"], r["beta_category"]
        if pd.notna(bs) and bs <= hi_clip:
            final.append(float(np.clip(bs, lo_clip, hi_clip)))
            source.append("product_shrunk")
            conf.append("medium" if r["se_raw"] <= ecfg["max_se_for_medium_confidence"] else "low")
        elif pd.notna(bc) and bc <= hi_clip:
            final.append(float(np.clip(bc, lo_clip, hi_clip)))
            source.append("category_pooled")
            conf.append("low")
        elif pd.notna(glob[0]) and glob[0] <= hi_clip:
            final.append(float(np.clip(glob[0], lo_clip, hi_clip)))
            source.append("global_pooled")
            conf.append("low")
        else:
            final.append(fallback)
            source.append("default_assumption")
            conf.append("very_low")
    out["elasticity_final"] = final
    out["elasticity_source"] = source
    out["confidence"] = conf
    out["identification"] = "observational_association_not_causal"
    return out.reset_index()


def summarize_elasticity(el: pd.DataFrame) -> dict[str, Any]:
    return {
        "n_products": int(len(el)),
        "n_sufficient_variation": int(el["sufficient_variation"].sum()),
        "by_source": el["elasticity_source"].value_counts().to_dict(),
        "by_confidence": el["confidence"].value_counts().to_dict(),
        "median_elasticity_final": float(el["elasticity_final"].median()),
        "median_by_category": el.groupby("m5_category_code")["elasticity_final"].median().to_dict(),
        "note": "Observational association; not a causal estimate.",
    }
