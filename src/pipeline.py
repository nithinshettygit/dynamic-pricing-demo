"""End-to-end training pipeline (Phases 2-7) as reusable functions + CLI.

Colab notebooks 02-07 call these building blocks; the same code is the optional
lightweight CPU path:  python -m src.pipeline --stage all
Offline demo (synthetic data, no downloads):  python -m src.pipeline --stage demo
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config
from src.data.m5_cleaning import clean_m5_panel
from src.data.synthetic_context import generate_business_context
from src.evaluation.backtest import run_backtest
from src.evaluation.sensitivity import run_sensitivity
from src.features.builder import (assign_split, build_inference_state, build_training_features,
                                  compute_split_cutoffs, weekly_calendar_features)
from src.features.schema import FEATURE_COLS, PRICE_STATE_COLS, STATE_FEATURE_COLS
from src.models.artifacts import save_bundle
from src.models.demand import load_demand_model, train_all_models
from src.models.elasticity import estimate_elasticities, summarize_elasticity
from src.utils.jsonutil import to_jsonable
from src.utils.logging_utils import setup_logging
from src.utils.tracking import log_run

log = logging.getLogger(__name__)


# ----------------------------------------------------------------- building blocks
def make_features(clean: pd.DataFrame, calendar: pd.DataFrame, cfg: dict[str, Any]):
    """Return (features_with_split, synthetic_context, split_cutoffs, weekly_calendar)."""
    wcal = weekly_calendar_features(calendar)
    cut = compute_split_cutoffs(clean["week_start"], cfg)
    context = generate_business_context(clean, cfg, cut["train_end"])
    feat = build_training_features(clean, wcal)
    feat["split"] = assign_split(feat["week_start"], cut)
    return feat, context, cut, wcal


def fit_elasticity(feat: pd.DataFrame, cfg: dict[str, Any], upto: str = "val") -> pd.DataFrame:
    """``upto='val'`` uses train+val only (for honest backtesting); ``'all'`` for export."""
    d = feat[feat["split"].isin(["train", "val"])] if upto == "val" else feat
    return estimate_elasticities(d, cfg)


def run_backtests(feat: pd.DataFrame, context: pd.DataFrame, model: Any, elasticity: pd.DataFrame,
                  cfg: dict[str, Any], with_sensitivity: bool = True):
    test = feat[feat["split"] == "test"]
    summary, weekly = run_backtest(test, context, model, elasticity, cfg, return_weekly=True)
    sens = run_sensitivity(test, context, model, elasticity, cfg) if with_sensitivity else None
    if sens is not None:
        summary["sensitivity_grid_rows"] = int(len(sens))
    return summary, weekly, sens


def _data_hash(clean: pd.DataFrame) -> str:
    h = pd.util.hash_pandas_object(clean[["product_id", "week_start", "units", "price"]], index=False)
    return hashlib.sha1(h.to_numpy().tobytes()).hexdigest()[:12]


def export_bundle(clean: pd.DataFrame, wcal: pd.DataFrame, context: pd.DataFrame, model: Any,
                  elasticity_all: pd.DataFrame, demand_metrics: dict[str, Any], best_name: str,
                  backtest: dict[str, Any] | None, cut: dict[str, Any], cfg: dict[str, Any],
                  models_dir: Path, extra_meta: dict[str, Any] | None = None) -> Path:
    state = build_inference_state(clean, wcal)
    cols = ["product_id", "week_start"] + STATE_FEATURE_COLS + PRICE_STATE_COLS + ["current_price"]
    state = state[cols]
    ctx = context[context["product_id"].isin(state["product_id"])].reset_index(drop=True)
    meta = {
        "model_name": best_name,
        "selection_rule": "lowest validation WAPE among GBMs; test metrics never used for selection",
        "metrics": demand_metrics, "random_seed": cfg["project"]["random_seed"],
        "splits": cut, "data_hash": _data_hash(clean), "n_products": int(len(state)),
        "forecast_week_start": str(state["week_start"].iloc[0]) if len(state) else None,
        "elasticity_summary": summarize_elasticity(elasticity_all),
        "currency": cfg["project"]["currency"],
        "caveats": ["Taxonomy is a SIMULATED mapping, not real external SKUs.",
                    "Cost, inventory and competitor data are SYNTHETIC.",
                    "Elasticities are observational associations, not causal.",
                    "Backtest results are counterfactual estimates."],
        **(extra_meta or {}),
    }
    return save_bundle(models_dir, model, elasticity_all, state, ctx, to_jsonable(meta), backtest, cfg)


# ----------------------------------------------------------------- IO stages
def _p(cfg: dict[str, Any]) -> dict[str, Path]:
    return {k: Path(v) for k, v in cfg["resolved_paths"].items()}


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(obj), indent=2))


def stage_clean(cfg: dict[str, Any]) -> dict[str, Any]:
    P = _p(cfg)
    panel = pd.read_parquet(P["processed"] / "m5_weekly_panel.parquet")
    clean, rep = clean_m5_panel(panel, cfg)
    clean.to_parquet(P["processed"] / "m5_clean.parquet", index=False)
    _write_json(P["metrics"] / "02_cleaning_report.json", rep)
    return rep


def stage_features(cfg: dict[str, Any]) -> dict[str, Any]:
    P = _p(cfg)
    clean = pd.read_parquet(P["processed"] / "m5_clean.parquet")
    cal = pd.read_parquet(P["processed"] / "m5_calendar.parquet")
    feat, context, cut, _ = make_features(clean, cal, cfg)
    P["features"].mkdir(parents=True, exist_ok=True)
    feat.to_parquet(P["features"] / "m5_features.parquet", index=False)
    context.to_parquet(P["processed"] / "synthetic_business_context.parquet", index=False)
    rep = {"n_rows": int(len(feat)), "n_products": int(feat["product_id"].nunique()),
           "rows_by_split": feat["split"].value_counts().to_dict(), "split_cutoffs": cut,
           "feature_cols": FEATURE_COLS,
           "feature_nan_share": feat[FEATURE_COLS].isna().mean().round(4).to_dict(),
           "synthetic_columns": [c for c in context.columns if c.startswith("synthetic_")],
           "notes": ["History features use shift(1); price features use history-only price state.",
                     "Business context is SYNTHETIC and derived from training-period data only."]}
    _write_json(P["metrics"] / "03_features_report.json", rep)
    return rep


def stage_train(cfg: dict[str, Any]) -> dict[str, Any]:
    P = _p(cfg)
    feat = pd.read_parquet(P["features"] / "m5_features.parquet")
    models, metrics, best = train_all_models(feat, cfg)
    stage_dir = P["models"] / "_staging"
    for name, m in models.items():
        m.save(stage_dir / name)
    test = feat[feat["split"] == "test"][["product_id", "week_start", "units"]].copy()
    full_test = feat[feat["split"] == "test"]
    for name, m in models.items():
        test[f"pred_{name}"] = m.predict(full_test)
    test.to_parquet(P["processed"] / "m5_test_predictions.parquet", index=False)
    out = {"best_model": best, "metrics": metrics}
    _write_json(P["metrics"] / "04_demand_metrics.json", out)
    log_run(cfg, "demand_models", {"best": best},
            {f"{n}_val_wape": metrics[n]["val"]["aggregate"]["wape"] for n in metrics})
    return out


def stage_elasticity(cfg: dict[str, Any], upto: str = "val") -> dict[str, Any]:
    P = _p(cfg)
    feat = pd.read_parquet(P["features"] / "m5_features.parquet")
    el = fit_elasticity(feat, cfg, upto)
    name = "elasticity_backtest.parquet" if upto == "val" else "elasticity_all.parquet"
    P["metrics"].mkdir(parents=True, exist_ok=True)
    el.to_parquet(P["metrics"] / name, index=False)
    rep = summarize_elasticity(el)
    _write_json(P["metrics"] / f"05_elasticity_report_{upto}.json", rep)
    return rep


def _load_best(cfg: dict[str, Any]):
    P = _p(cfg)
    mj = json.loads((P["metrics"] / "04_demand_metrics.json").read_text())
    return load_demand_model(P["models"] / "_staging" / mj["best_model"]), mj


def stage_backtest(cfg: dict[str, Any], with_sensitivity: bool = True) -> dict[str, Any]:
    P = _p(cfg)
    feat = pd.read_parquet(P["features"] / "m5_features.parquet")
    context = pd.read_parquet(P["processed"] / "synthetic_business_context.parquet")
    el = pd.read_parquet(P["metrics"] / "elasticity_backtest.parquet")
    model, _ = _load_best(cfg)
    summary, weekly, sens = run_backtests(feat, context, model, el, cfg, with_sensitivity)
    _write_json(P["metrics"] / "06_backtest_summary.json", summary)
    weekly.to_parquet(P["metrics"] / "06_backtest_weekly.parquet", index=False)
    if sens is not None:
        sens.to_csv(P["metrics"] / "06_sensitivity.csv", index=False)
    log_run(cfg, "backtest", {"mode": summary["settings"]["mode"]},
            {"ml_profit_change": summary["scenarios"]["ml"]["profit_change_pct_vs_static"] or 0.0})
    return summary


def stage_export(cfg: dict[str, Any]) -> Path:
    P = _p(cfg)
    clean = pd.read_parquet(P["processed"] / "m5_clean.parquet")
    cal = pd.read_parquet(P["processed"] / "m5_calendar.parquet")
    feat = pd.read_parquet(P["features"] / "m5_features.parquet")
    context = pd.read_parquet(P["processed"] / "synthetic_business_context.parquet")
    model, mj = _load_best(cfg)
    el_all = fit_elasticity(feat, cfg, "all")
    el_all.to_parquet(P["metrics"] / "elasticity_all.parquet", index=False)
    bt_path = P["metrics"] / "06_backtest_summary.json"
    bt = json.loads(bt_path.read_text()) if bt_path.exists() else None
    cut = compute_split_cutoffs(clean["week_start"], cfg)
    return export_bundle(clean, weekly_calendar_features(cal), context, model, el_all, mj["metrics"][mj["best_model"]],
                         mj["best_model"], bt, cut, cfg, P["models"], {"data_source": "M5 (Walmart) via Zenodo"})


# ----------------------------------------------------------------- offline demo
def build_demo_bundle(cfg: dict[str, Any] | None = None, models_dir: Path | None = None,
                      n_products: int = 40, n_weeks: int = 130, with_sensitivity: bool = False) -> Path:
    """Full pipeline on SYNTHETIC data (known elasticity). Fast; for demos/tests."""
    from src.utils.synthetic import make_synthetic_panel
    cfg = copy.deepcopy(cfg or load_config())
    for kind in ("xgboost", "lightgbm"):
        cfg["models"][kind].update(n_estimators=120, learning_rate=0.1)
    cfg["models"]["early_stopping_rounds"] = 15
    cfg["sensitivity"].update(max_products=15, cost_multipliers=[1.0], inventory_multipliers=[1.0],
                              price_response_multipliers=[1.0])
    cfg["backtest"]["bootstrap_draws"] = 50
    clean, cal = make_synthetic_panel(cfg, n_products, n_weeks)
    feat, context, cut, wcal = make_features(clean, cal, cfg)
    models, metrics, best = train_all_models(feat, cfg)
    el_bt = fit_elasticity(feat, cfg, "val")
    summary, _, _ = run_backtests(feat, context, models[best], el_bt, cfg, with_sensitivity)
    el_all = fit_elasticity(feat, cfg, "all")
    out_dir = Path(models_dir) if models_dir else Path(cfg["resolved_paths"]["models"])
    return export_bundle(clean, wcal, context, models[best], el_all, metrics[best], best, summary, cut, cfg,
                         out_dir, {"synthetic_demo": True, "data_source": "SYNTHETIC demo data (known elasticity)"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True,
                    choices=["clean", "features", "train", "elasticity", "backtest", "export", "all", "demo"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-sensitivity", action="store_true")
    a = ap.parse_args()
    setup_logging()
    cfg = load_config(a.config)
    s = a.stage
    if s == "demo":
        print(build_demo_bundle(cfg))
        return
    if s in ("clean", "all"):
        stage_clean(cfg)
    if s in ("features", "all"):
        stage_features(cfg)
    if s in ("train", "all"):
        stage_train(cfg)
    if s in ("elasticity", "all"):
        stage_elasticity(cfg, "val")
    if s in ("backtest", "all"):
        stage_backtest(cfg, not a.no_sensitivity)
    if s in ("export", "all"):
        print(stage_export(cfg))


if __name__ == "__main__":
    main()
