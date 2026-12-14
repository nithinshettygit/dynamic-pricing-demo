"""Application errors mapped to structured API responses."""
from __future__ import annotations

from typing import Any


class AppError(Exception):
    status_code = 500
    code = "INTERNAL_ERROR"

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class NotFoundError(AppError):
    status_code, code = 404, "NOT_FOUND"


class InvalidRequestError(AppError):
    status_code, code = 422, "INVALID_REQUEST"


class ArtifactUnavailableError(AppError):
    status_code, code = 503, "MODEL_ARTIFACT_UNAVAILABLE"
