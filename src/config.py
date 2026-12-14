"""Configuration loading for settings.yml (with a few env overrides)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "settings.yml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load settings.yml, resolve ``paths`` against the project root.

    Env overrides: RDP_PROJECT_ROOT, RDP_DATABASE_URL, RDP_MLFLOW_URI,
    RDP_MODEL_VERSION.
    """
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    root = Path(os.environ.get("RDP_PROJECT_ROOT", cfg_path.resolve().parents[1]))
    cfg["project_root"] = str(root)
    cfg["resolved_paths"] = {k: str(root / v) for k, v in cfg["paths"].items()}
    if os.environ.get("RDP_DATABASE_URL"):
        cfg.setdefault("database", {})["url"] = os.environ["RDP_DATABASE_URL"]
    if os.environ.get("RDP_MLFLOW_URI"):
        cfg.setdefault("mlflow", {}).update(tracking_uri=os.environ["RDP_MLFLOW_URI"], enabled=True)
    if os.environ.get("RDP_MODEL_VERSION"):
        cfg.setdefault("serving", {})["model_version"] = os.environ["RDP_MODEL_VERSION"]
    return cfg
