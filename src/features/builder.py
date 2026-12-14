"""Leakage-safe feature construction for weekly product demand.

Rule: every demand/price-history feature for week t uses data from weeks < t
only (``shift(1)`` before any rolling op). The only same-week information is
the price being evaluated (a decision variable) and the calendar.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.features.price_features import compute_price_features
from src.features.schema import (LAGS, MAX_WINDOW, MIN_REF_PERIODS, REF_WINDOW)

REQUIRED_COLS = ["product_id", "week_start", "units", "price", "state_id", "cat_code", "dept_code"]


def weekly_calendar_features(calendar: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the daily M5 calendar to one row per week."""
    cal = calendar.copy()
    cal["date"] = pd.to_datetime(cal["date"])
    cal["_ev"] = (cal["event_name_1"].notna() | cal["event_name_2"].notna()).astype(int)
    wk = cal.groupby("wm_yr_wk").agg(
        week_start=("date", "min"), n_event_days=("_ev", "sum"),
        snap_CA=("snap_CA", "sum"), snap_TX=("snap_TX", "sum"), snap_WI=("snap_WI", "sum"),
    ).reset_index()
    wk["week_start"] = pd.to_datetime(wk["week_start"]).astype("datetime64[ns]")
    return wk


def _grp_roll(df: pd.DataFrame, col: str, window: int, how: str, min_periods: int) -> pd.Series:
    r = df.groupby("product_id", sort=False)[col].rolling(window, min_periods=min_periods)
    return getattr(r, how)().reset_index(level=0, drop=True)


def build_state_features(panel: pd.DataFrame, weekly_cal: pd.DataFrame) -> pd.DataFrame:
    """Add demand-history, price-state and calendar features.

    ``panel`` may contain future rows with NaN ``units``/``price`` (used for
    inference); their features are computed from history only.
    """
    missing = [c for c in REQUIRED_COLS if c not in panel.columns]
    if missing:
        raise ValueError(f"panel missing columns: {missing}")
    df = panel.copy()
    df["week_start"] = pd.to_datetime(df["week_start"]).astype("datetime64[ns]")
    df = df.sort_values(["product_id", "week_start"], kind="mergesort").reset_index(drop=True)

    for k in LAGS:
        df[f"lag_{k}"] = df.groupby("product_id", sort=False)["units"].shift(k)
    df["_u1"] = df.groupby("product_id", sort=False)["units"].shift(1)
    df["roll_mean_4"] = _grp_roll(df, "_u1", 4, "mean", 2)
    df["roll_mean_8"] = _grp_roll(df, "_u1", 8, "mean", 3)
    df["roll_mean_26"] = _grp_roll(df, "_u1", 26, "mean", 4)
    df["roll_std_8"] = _grp_roll(df, "_u1", 8, "std", 3)
    df["_z"] = np.where(df["_u1"].isna(), np.nan, (df["_u1"] == 0).astype(float))
    df["zero_share_13"] = _grp_roll(df, "_z", 13, "mean", 4)

    df["prev_price"] = df.groupby("product_id", sort=False)["price"].shift(1)
    df["ref_price"] = _grp_roll(df, "prev_price", REF_WINDOW, "median", MIN_REF_PERIODS)
    df["max_price_52"] = _grp_roll(df, "prev_price", MAX_WINDOW, "max", MIN_REF_PERIODS)

    cal = weekly_cal[["week_start", "n_event_days", "snap_CA", "snap_TX", "snap_WI"]].copy()
    cal["week_start"] = pd.to_datetime(cal["week_start"]).astype("datetime64[ns]")
    df = df.merge(cal, on="week_start", how="left")
    for c in ("n_event_days", "snap_CA", "snap_TX", "snap_WI"):
        df[c] = df[c].fillna(0)
    st = df["state_id"].astype(str)
    df["n_snap_days"] = np.select([st == "CA", st == "TX", st == "WI"],
                                  [df["snap_CA"], df["snap_TX"], df["snap_WI"]], default=0)
    week = df["week_start"].dt.isocalendar().week.astype(float)
    df["wk_sin"] = np.sin(2 * np.pi * week / 52.18)
    df["wk_cos"] = np.cos(2 * np.pi * week / 52.18)
    df["month"] = df["week_start"].dt.month.astype(float)
    return df.drop(columns=[c for c in df.columns if c.startswith("_") or c.startswith("snap_")])


def build_training_features(clean: pd.DataFrame, weekly_cal: pd.DataFrame) -> pd.DataFrame:
    """State features + price features for every observed product-week."""
    st = build_state_features(clean, weekly_cal)
    pf = compute_price_features(st["price"].to_numpy(), st["ref_price"].to_numpy(),
                                st["max_price_52"].to_numpy(), st["prev_price"].to_numpy())
    for k, v in pf.items():
        st[k] = v
    ok = st[["ref_price", "max_price_52", "prev_price", "price"]].notna().all(axis=1)
    return st.loc[ok].reset_index(drop=True)


def build_inference_state(clean: pd.DataFrame, weekly_cal: pd.DataFrame) -> pd.DataFrame:
    """State features for the week *after* the last observed week.

    One row per product that is active in the last observed week. Price
    features are intentionally absent: they are filled per candidate price.
    Events/SNAP for the future week come from the calendar when available.
    """
    clean = clean.copy()
    clean["week_start"] = pd.to_datetime(clean["week_start"]).astype("datetime64[ns]")
    last_week = clean["week_start"].max()
    active = clean[clean["week_start"] == last_week].copy()
    fut = active.copy()
    fut["week_start"] = last_week + pd.Timedelta(days=7)
    fut["units"] = np.nan
    fut["price"] = np.nan
    combined = pd.concat([clean, fut], ignore_index=True)
    st = build_state_features(combined, weekly_cal)
    st = st[st["week_start"] == last_week + pd.Timedelta(days=7)].copy()
    st["current_price"] = st["prev_price"]
    ok = st[["ref_price", "max_price_52", "prev_price"]].notna().all(axis=1)
    return st.loc[ok].reset_index(drop=True)


def compute_split_cutoffs(weeks: Any, cfg: dict[str, Any]) -> dict[str, Any]:
    w = pd.Series(pd.to_datetime(pd.unique(np.asarray(weeks)))).sort_values().reset_index(drop=True)
    n = len(w)
    tf, vf = cfg["splits"]["train_frac"], cfg["splits"]["val_frac"]
    i_tr = max(int(n * tf) - 1, 0)
    i_va = max(min(int(n * (tf + vf)) - 1, n - 2), i_tr)
    return {"train_end": w[i_tr], "val_end": w[i_va], "n_weeks": n,
            "first_week": w[0], "last_week": w[n - 1]}


def assign_split(week_start: pd.Series, cutoffs: dict[str, Any]) -> np.ndarray:
    ws = pd.to_datetime(week_start)
    return np.select([ws <= cutoffs["train_end"], ws <= cutoffs["val_end"]],
                     ["train", "val"], default="test")
