"""Price-derived features, shared by training and inference (no drift)."""
from __future__ import annotations

import numpy as np


def compute_price_features(price, ref_price, max_price, prev_price) -> dict[str, np.ndarray]:
    """Features of a (candidate) price relative to history-only price state.

    ``ref_price``, ``max_price`` and ``prev_price`` are built with a one-week
    shift, so they never depend on the price being evaluated.
    """
    price = np.asarray(price, dtype=float)
    ref = np.asarray(ref_price, dtype=float)
    mx = np.asarray(max_price, dtype=float)
    prev = np.asarray(prev_price, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.log(np.clip(price, 1e-6, None))
        return {
            "log_price_ratio": lp - np.log(np.clip(ref, 1e-6, None)),
            "log_price_vs_max": lp - np.log(np.clip(mx, 1e-6, None)),
            "log_price_change": lp - np.log(np.clip(prev, 1e-6, None)),
            "log_ref_price": np.log(np.clip(ref, 1e-6, None)),
        }
