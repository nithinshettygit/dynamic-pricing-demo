"""Versioned artifact bundles: the contract between Colab training and local serving."""
from __future__ import annotations

import hashlib
import json
import logging
import platform
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.features.schema import FEATURE_COLS, MONOTONE_DECREASING_IN_PRICE
from src.models.demand import load_demand_model
from src.utils.jsonutil import to_jsonable

log = logging.getLogger(__name__)
REQUIRED_FILES = ["demand_model_meta.json", "elasticity.parquet", "product_state.parquet",
                  "product_context.parquet", "metadata.json", "feature_schema.json"]


class ArtifactError(RuntimeError):
    """Model bundle missing, incomplete or incompatible."""


@dataclass
class Bundle:
    version: str
    path: Path
    model: Any
    elasticity: pd.DataFrame
    product_state: pd.DataFrame
    product_context: pd.DataFrame
    metadata: dict[str, Any]
    backtest: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _lib_versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for mod in ("numpy", "pandas", "xgboost", "lightgbm", "sklearn", "scipy", "statsmodels"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = "not-installed"
    return out


def make_version(metadata: dict[str, Any]) -> str:
    stamp = datetime.now(timezone.utc).strftime("v%Y%m%d%H%M%S")
    h = hashlib.sha1(json.dumps(to_jsonable(metadata), sort_keys=True).encode()).hexdigest()[:7]
    return f"{stamp}_{h}"


def save_bundle(models_dir: Path, model: Any, elasticity: pd.DataFrame, product_state: pd.DataFrame,
                product_context: pd.DataFrame, metadata: dict[str, Any],
                backtest: dict[str, Any] | None = None, cfg: dict[str, Any] | None = None,
                version: str | None = None) -> Path:
    """Write a complete, versioned bundle and update ``latest.txt``."""
    models_dir = Path(models_dir)
    metadata = dict(metadata)
    metadata.update(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
                    libraries=_lib_versions(), feature_cols=model.feature_cols
                    if hasattr(model, "feature_cols") else FEATURE_COLS,
                    monotone_decreasing_in_price=MONOTONE_DECREASING_IN_PRICE)
    version = version or make_version(metadata)
    metadata["version"] = version
    d = models_dir / version
    d.mkdir(parents=True, exist_ok=True)
    model.save(d)
    elasticity.to_parquet(d / "elasticity.parquet", index=False)
    product_state.to_parquet(d / "product_state.parquet", index=False)
    product_context.to_parquet(d / "product_context.parquet", index=False)
    (d / "feature_schema.json").write_text(json.dumps(
        {"feature_cols": FEATURE_COLS, "model_feature_cols": metadata["feature_cols"]}, indent=2))
    (d / "metadata.json").write_text(json.dumps(to_jsonable(metadata), indent=2))
    if backtest is not None:
        (d / "backtest_summary.json").write_text(json.dumps(to_jsonable(backtest), indent=2))
    if cfg is not None:
        snap = {k: v for k, v in cfg.items() if k not in ("resolved_paths", "project_root")}
        (d / "config_snapshot.yml").write_text(yaml.safe_dump(to_jsonable(snap), sort_keys=False))
    (models_dir / "latest.txt").write_text(version)
    log.info("Saved artifact bundle %s", d)
    return d


def list_versions(models_dir: Path) -> list[str]:
    p = Path(models_dir)
    if not p.exists():
        return []
    return sorted(x.name for x in p.iterdir() if x.is_dir() and x.name.startswith("v"))


def resolve_version(models_dir: Path, version: str | None = None) -> str:
    models_dir = Path(models_dir)
    if version:
        return version
    latest = models_dir / "latest.txt"
    if latest.exists():
        return latest.read_text().strip()
    versions = list_versions(models_dir)
    if not versions:
        raise ArtifactError(
            f"No model artifacts found in '{models_dir}'. Run notebook 07 in Colab (or "
            "`python -m src.pipeline --stage demo` for a synthetic demo), then copy the "
            "exported version folder into artifacts/models/.")
    return versions[-1]


def load_bundle(models_dir: Path, version: str | None = None) -> Bundle:
    """Load a bundle; raise :class:`ArtifactError` with a helpful message on any problem."""
    version = resolve_version(models_dir, version)
    d = Path(models_dir) / version
    if not d.is_dir():
        raise ArtifactError(f"Artifact version '{version}' not found under {models_dir}.")
    missing = [f for f in REQUIRED_FILES if not (d / f).exists()]
    if missing:
        raise ArtifactError(f"Bundle {version} is incomplete; missing: {missing}")
    try:
        metadata = json.loads((d / "metadata.json").read_text())
        model = load_demand_model(d)
        schema = json.loads((d / "feature_schema.json").read_text())
        if schema.get("feature_cols") != FEATURE_COLS:
            raise ArtifactError("Bundle feature schema does not match this code version "
                                "(src/features/schema.py changed). Re-export the model.")
        bt_path = d / "backtest_summary.json"
        backtest = json.loads(bt_path.read_text()) if bt_path.exists() else None
        return Bundle(version=version, path=d, model=model,
                      elasticity=pd.read_parquet(d / "elasticity.parquet"),
                      product_state=pd.read_parquet(d / "product_state.parquet"),
                      product_context=pd.read_parquet(d / "product_context.parquet"),
                      metadata=metadata, backtest=backtest)
    except ArtifactError:
        raise
    except Exception as exc:
        raise ArtifactError(f"Failed to load bundle {version}: {exc}") from exc
