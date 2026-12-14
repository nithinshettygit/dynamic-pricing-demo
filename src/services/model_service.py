"""Loads the exported model bundle; degrades gracefully if it is missing."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.models.artifacts import ArtifactError, Bundle, load_bundle
from src.services.errors import ArtifactUnavailableError

log = logging.getLogger(__name__)


class ModelService:
    def __init__(self, cfg: dict[str, Any], bundle: Bundle | None = None) -> None:
        self.cfg = cfg
        self._bundle = bundle
        self._error: str | None = None
        if bundle is None:
            self.reload()

    def reload(self) -> None:
        try:
            self._bundle = load_bundle(Path(self.cfg["resolved_paths"]["models"]),
                                       self.cfg.get("serving", {}).get("model_version"))
            self._error = None
            log.info("Loaded model bundle %s", self._bundle.version)
        except ArtifactError as exc:
            self._bundle, self._error = None, str(exc)
            log.warning("Model bundle unavailable: %s", exc)

    def is_ready(self) -> bool:
        return self._bundle is not None

    @property
    def bundle(self) -> Bundle:
        if self._bundle is None:
            raise ArtifactUnavailableError(self._error or "Model bundle not loaded.")
        return self._bundle

    def status(self) -> dict[str, Any]:
        if self._bundle is None:
            return {"model_loaded": False, "error": self._error}
        md = self._bundle.metadata
        return {"model_loaded": True, "model_version": self._bundle.version, "model_name": md.get("model_name"),
                "n_products": md.get("n_products"), "synthetic_demo": bool(md.get("synthetic_demo", False)),
                "data_source": md.get("data_source")}
