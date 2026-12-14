"""Sensitivity of backtest conclusions to synthetic costs, inventory and price response."""
from __future__ import annotations

import itertools
import logging
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.backtest import run_backtest
from src.optimization.constraints import PricingConstraints

log = logging.getLogger(__name__)


def run_sensitivity(test_df: pd.DataFrame, context: pd.DataFrame, model: Any, elasticity: pd.DataFrame,
                    cfg: dict[str, Any], constraints: PricingConstraints | None = None) -> pd.DataFrame:
    """Full-factorial grid over cost / inventory / price-response multipliers."""
    s = cfg["sensitivity"]
    all_p = sorted(test_df["product_id"].unique())
    k = min(int(s["max_products"]), len(all_p))
    rng = np.random.default_rng(cfg["project"]["random_seed"])
    sample = list(rng.choice(all_p, size=k, replace=False))
    rows = []
    for cm, im, rm in itertools.product(s["cost_multipliers"], s["inventory_multipliers"],
                                        s["price_response_multipliers"]):
        res = run_backtest(test_df, context, model, elasticity, cfg, constraints, products=sample,
                           cost_multiplier=cm, inventory_multiplier=im, response_multiplier=rm)
        sc = res["scenarios"]
        rows.append({"cost_multiplier": cm, "inventory_multiplier": im, "response_multiplier": rm,
                     "ml_profit_change_pct": sc["ml"]["profit_change_pct_vs_static"],
                     "ml_revenue_change_pct": sc["ml"]["revenue_change_pct_vs_static"],
                     "rule_profit_change_pct": sc["rule"]["profit_change_pct_vs_static"],
                     "ml_avg_margin": sc["ml"]["average_margin"],
                     "ml_violations": sc["ml"]["n_constraint_violations"]})
        log.info("sensitivity cm=%s im=%s rm=%s -> ml profit %s", cm, im, rm, rows[-1]["ml_profit_change_pct"])
    return pd.DataFrame(rows)
