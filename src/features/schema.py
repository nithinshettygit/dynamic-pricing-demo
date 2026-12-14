"""Single source of truth for feature names and monotonic constraints."""
from __future__ import annotations

LAGS = [1, 2, 3, 4, 8, 13, 52]
REF_WINDOW = 26          # weeks for reference (median) price
MAX_WINDOW = 52          # weeks for max price
MIN_REF_PERIODS = 8

LAG_COLS = [f"lag_{k}" for k in LAGS]
ROLL_COLS = ["roll_mean_4", "roll_mean_8", "roll_mean_26", "roll_std_8", "zero_share_13"]
CALENDAR_COLS = ["wk_sin", "wk_cos", "month", "n_event_days", "n_snap_days"]
STATIC_COLS = ["cat_code", "dept_code"]
PRICE_STATE_COLS = ["ref_price", "max_price_52", "prev_price"]   # independent of current price
PRICE_FEATURE_COLS = ["log_price_ratio", "log_price_vs_max", "log_price_change", "log_ref_price"]

STATE_FEATURE_COLS = LAG_COLS + ROLL_COLS + CALENDAR_COLS + STATIC_COLS
FEATURE_COLS = STATE_FEATURE_COLS + PRICE_FEATURE_COLS

# Higher candidate price must never raise predicted demand through these.
MONOTONE_DECREASING_IN_PRICE = ["log_price_ratio", "log_price_vs_max", "log_price_change"]

DEPT_CODES = {"HOBBIES_1": 0, "HOBBIES_2": 1, "HOUSEHOLD_1": 2, "HOUSEHOLD_2": 3,
              "FOODS_1": 4, "FOODS_2": 5, "FOODS_3": 6}


def monotone_vector(feature_cols: list[str]) -> list[int]:
    return [-1 if c in MONOTONE_DECREASING_IN_PRICE else 0 for c in feature_cols]
