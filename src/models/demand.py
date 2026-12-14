"""Demand models: moving-average baseline, XGBoost, LightGBM.

GBMs use a Poisson objective (non-negative, intermittent counts) and monotone
constraints so predicted demand never increases with price features.
Models are persisted in NATIVE formats (xgboost JSON / lightgbm text) plus a
small meta file, so they load across library versions better than pickles.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.schema import FEATURE_COLS, monotone_vector

log = logging.getLogger(__name__)
META_NAME = "demand_model_meta.json"


class MovingAverageBaseline:
    """Predict the trailing 4-week mean demand (price-blind benchmark)."""
    kind = "moving_average"
    name = "moving_average"
    feature_cols = ["roll_mean_4"]
    best_iteration = None

    def fit(self, *args: Any, **kwargs: Any) -> "MovingAverageBaseline":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(X["roll_mean_4"].fillna(0).to_numpy(float), 0, None)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / META_NAME).write_text(json.dumps({"kind": self.kind, "feature_cols": self.feature_cols}))


class GBMDemandModel:
    """XGBoost or LightGBM Poisson regressor with price monotonicity."""

    def __init__(self, kind: str, params: dict[str, Any] | None = None,
                 feature_cols: list[str] | None = None, monotone: bool = True,
                 early_stopping_rounds: int = 50, seed: int = 42, use_gpu: bool = False) -> None:
        if kind not in ("xgboost", "lightgbm"):
            raise ValueError("kind must be 'xgboost' or 'lightgbm'")
        self.kind = kind
        self.name = kind
        self.params = dict(params or {})
        self.feature_cols = list(feature_cols or FEATURE_COLS)
        self.monotone = monotone
        self.early_stopping_rounds = early_stopping_rounds
        self.seed = seed
        self.use_gpu = use_gpu
        self.best_iteration: int | None = None
        self._booster: Any = None

    def _constraints(self) -> list[int]:
        return monotone_vector(self.feature_cols) if self.monotone else [0] * len(self.feature_cols)

    def fit(self, X: pd.DataFrame, y: pd.Series, X_val: pd.DataFrame, y_val: pd.Series) -> "GBMDemandModel":
        X, X_val = X[self.feature_cols], X_val[self.feature_cols]
        mc = self._constraints()
        if self.kind == "xgboost":
            import xgboost as xgb
            est = xgb.XGBRegressor(
                objective="count:poisson", tree_method="hist",
                device="cuda" if self.use_gpu else "cpu",
                monotone_constraints="(" + ",".join(map(str, mc)) + ")",
                early_stopping_rounds=self.early_stopping_rounds,
                eval_metric="poisson-nloglik", random_state=self.seed, n_jobs=-1, **self.params)
            est.fit(X, y, eval_set=[(X_val, y_val)], verbose=False)
            self._booster = est.get_booster()
            bi = getattr(est, "best_iteration", None)
            self.best_iteration = int(bi) if bi is not None else None
        else:
            import lightgbm as lgb
            est = lgb.LGBMRegressor(
                objective="poisson", monotone_constraints=mc, random_state=self.seed,
                n_jobs=-1, verbose=-1, **self.params)
            est.fit(X, y, eval_set=[(X_val, y_val)],
                    callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)])
            self._booster = est.booster_
            bi = getattr(est, "best_iteration_", None)
            self.best_iteration = int(bi) if bi else None
        log.info("%s trained; best_iteration=%s", self.kind, self.best_iteration)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._booster is None:
            raise RuntimeError("Model is not fitted/loaded.")
        Xf = X[self.feature_cols]
        if self.kind == "xgboost":
            import xgboost as xgb
            rng = (0, self.best_iteration + 1) if self.best_iteration is not None else (0, 0)
            pred = self._booster.predict(xgb.DMatrix(Xf), iteration_range=rng)
        else:
            pred = self._booster.predict(Xf, num_iteration=self.best_iteration)
        return np.clip(np.nan_to_num(np.asarray(pred, float), nan=0.0), 0, None)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        if self.kind == "xgboost":
            self._booster.save_model(str(directory / "demand_model.json"))
        else:
            self._booster.save_model(str(directory / "demand_model.txt"), num_iteration=self.best_iteration)
        meta = {"kind": self.kind, "feature_cols": self.feature_cols, "monotone": self.monotone,
                "best_iteration": self.best_iteration, "seed": self.seed, "params": self.params}
        (directory / META_NAME).write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, directory: Path) -> "GBMDemandModel":
        meta = json.loads((directory / META_NAME).read_text())
        m = cls(meta["kind"], meta.get("params"), meta["feature_cols"], meta.get("monotone", True),
                seed=meta.get("seed", 42))
        if m.kind == "xgboost":
            import xgboost as xgb
            m._booster = xgb.Booster()
            m._booster.load_model(str(directory / "demand_model.json"))
            m.best_iteration = meta.get("best_iteration")
        else:
            import lightgbm as lgb
            m._booster = lgb.Booster(model_file=str(directory / "demand_model.txt"))
            m.best_iteration = None   # saved file already truncated at best iteration
        return m


def load_demand_model(directory: Path) -> GBMDemandModel | MovingAverageBaseline:
    meta = json.loads((Path(directory) / META_NAME).read_text())
    if meta["kind"] == "moving_average":
        return MovingAverageBaseline()
    return GBMDemandModel.load(Path(directory))


def train_all_models(feat: pd.DataFrame, cfg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Train baseline + XGBoost + LightGBM on chronological splits.

    Returns (models, metrics, best_model_name). Best = lowest validation WAPE
    among the GBMs. Test metrics are reported but never used for selection.
    """
    from src.models.metrics import evaluate_predictions
    mcfg = cfg["models"]
    seed = cfg["project"]["random_seed"]
    tr, va, te = (feat[feat["split"] == s] for s in ("train", "val", "test"))
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError("train/val/test split is empty; check data span and splits config.")

    models: dict[str, Any] = {"moving_average": MovingAverageBaseline()}
    for kind in ("xgboost", "lightgbm"):
        try:
            m = GBMDemandModel(kind, mcfg[kind], monotone=mcfg.get("monotone_price_constraints", True),
                               early_stopping_rounds=mcfg["early_stopping_rounds"], seed=seed,
                               use_gpu=bool(mcfg.get("use_gpu")) and kind == "xgboost")
            models[kind] = m.fit(tr, tr["units"], va, va["units"])
        except ImportError:
            log.warning("%s not installed; skipping", kind)
    if len(models) < 2:
        raise RuntimeError("Neither xgboost nor lightgbm is available.")

    metrics: dict[str, Any] = {}
    for name, m in models.items():
        metrics[name] = {}
        for sname, d in (("train", tr), ("val", va), ("test", te)):
            metrics[name][sname] = evaluate_predictions(d.assign(_pred=m.predict(d)), "_pred")
        if getattr(m, "best_iteration", None) is not None:
            metrics[name]["best_iteration"] = m.best_iteration
    gbms = [n for n in models if n != "moving_average"]
    best = min(gbms, key=lambda n: metrics[n]["val"]["aggregate"]["wape"])
    return models, metrics, best
