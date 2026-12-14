"""Wires services together (used by API and dashboard)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.config import load_config
from src.services.model_service import ModelService
from src.services.pricing_service import PricingService
from src.services.repository import RecommendationRepository


@dataclass
class Services:
    cfg: dict[str, Any]
    models: ModelService
    repo: RecommendationRepository
    pricing: PricingService


def build_services(cfg: dict[str, Any] | None = None) -> Services:
    cfg = cfg or load_config()
    models = ModelService(cfg)
    repo = RecommendationRepository(cfg)
    return Services(cfg, models, repo, PricingService(cfg, models, repo))
