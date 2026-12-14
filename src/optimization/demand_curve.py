"""Demand curves used by the optimiser and backtest.

A curve maps a (n_products x k) matrix of candidate prices to expected weekly
demand. Modes:
  ml          GBM prediction at each candidate price (monotone in price).
  elasticity  q(p) = q_ml(current) * (p / current) ** elasticity.
  hybrid      ml, except products whose ML curve is not informative (flat or
              upward over +/-10%) fall back to the elasticity-anchored curve.
All curves are model-based estimates under observational data, not causal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.price_features import compute_price_features
from src.features.schema import PRICE_STATE_COLS, STATE_FEATURE_COLS

PROBE = np.array([0.90, 0.95, 1.00, 1.05, 1.10])


class DemandCurveBuilder:
    """Vectorised demand curve for a batch of products at one forecast week."""

    def __init__(self, model, state: pd.DataFrame, current_price, elasticity,
                 mode: str = "hybrid", min_ml_slope: float = -0.05, fallback_elasticity: float = -1.2) -> None:
        if mode not in ("ml", "elasticity", "hybrid"):
            raise ValueError("mode must be ml | elasticity | hybrid")
        if not hasattr(model, "feature_cols") or "log_price_ratio" not in model.feature_cols:
            raise ValueError("A price-aware GBM model is required for demand curves.")
        self.model, self.mode = model, mode
        st = state.reset_index(drop=True)
        self.n = len(st)
        self.current = np.asarray(current_price, dtype=float)
        eps = np.asarray(elasticity, dtype=float)
        self.elasticity = np.where(np.isnan(eps), fallback_elasticity, eps)
        self._vals = {c: st[c].to_numpy(float) for c in STATE_FEATURE_COLS}
        self._ps = {c: st[c].to_numpy(float) for c in PRICE_STATE_COLS}
        self.q0 = self._ml(self.current[:, None])[:, 0]
        self.ml_slope = self._probe()
        if mode == "elasticity":
            self.use_elasticity = np.ones(self.n, bool)
        elif mode == "ml":
            self.use_elasticity = np.zeros(self.n, bool)
        else:
            self.use_elasticity = np.isnan(self.ml_slope) | (self.ml_slope > min_ml_slope)
        self.curve_source = np.where(self.use_elasticity, "elasticity_anchored", "ml")

    def _ml(self, P: np.ndarray) -> np.ndarray:
        n, k = P.shape
        rep = np.repeat(np.arange(n), k)
        cols = {c: v[rep] for c, v in self._vals.items()}
        cols.update(compute_price_features(P.ravel(), self._ps["ref_price"][rep],
                                           self._ps["max_price_52"][rep], self._ps["prev_price"][rep]))
        X = pd.DataFrame(cols)[self.model.feature_cols]
        return self.model.predict(X).reshape(n, k)

    def _probe(self) -> np.ndarray:
        q = self._ml(self.current[:, None] * PROBE[None, :])
        lo, hi = q[:, 0], q[:, -1]
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = (np.log(hi + 1e-6) - np.log(lo + 1e-6)) / np.log(PROBE[-1] / PROBE[0])
        slope[(lo < 1e-4) & (hi < 1e-4)] = np.nan   # essentially no demand: uninformative
        return slope

    def __call__(self, P) -> np.ndarray:
        P = np.asarray(P, dtype=float)
        if P.ndim != 2 or P.shape[0] != self.n:
            raise ValueError(f"price matrix must have shape ({self.n}, k)")
        if self.use_elasticity.all():
            ml = np.zeros_like(P)
        else:
            ml = self._ml(P)
        el = self.q0[:, None] * (P / self.current[:, None]) ** self.elasticity[:, None]
        return np.maximum(np.where(self.use_elasticity[:, None], el, ml), 0.0)
