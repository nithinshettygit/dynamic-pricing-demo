"""Pydantic request/response schemas."""
from typing import Literal, Optional

from pydantic import BaseModel, Field


class ConstraintsIn(BaseModel):
    min_margin_pct: Optional[float] = Field(None, ge=0, lt=0.95, description="(price-cost)/price floor")
    max_price_change_pct: Optional[float] = Field(None, gt=0, le=1)
    competitor_band_pct: Optional[float] = Field(None, ge=0, le=1)
    price_floor: Optional[float] = Field(None, gt=0)
    price_ceiling: Optional[float] = Field(None, gt=0)
    objective: Optional[Literal["profit", "revenue"]] = None


class OverridesIn(BaseModel):
    current_price: Optional[float] = Field(None, gt=0)
    unit_cost: Optional[float] = Field(None, gt=0)
    inventory: Optional[float] = Field(None, ge=0)
    competitor_price: Optional[float] = Field(None, gt=0)


class RecommendRequest(BaseModel):
    product_id: str = Field(min_length=1)
    overrides: OverridesIn = OverridesIn()
    constraints: ConstraintsIn = ConstraintsIn()
    demand_mode: Optional[Literal["ml", "elasticity", "hybrid"]] = None
    include_curve: bool = False
    save: bool = True


class BatchRequest(BaseModel):
    product_ids: Optional[list[str]] = None
    category: Optional[str] = None
    limit: int = Field(200, ge=1, le=2000)
    constraints: ConstraintsIn = ConstraintsIn()
    demand_mode: Optional[Literal["ml", "elasticity", "hybrid"]] = None
    save: bool = False


class SimulateRequest(BaseModel):
    product_id: str = Field(min_length=1)
    overrides: OverridesIn = OverridesIn()
    constraints: ConstraintsIn = ConstraintsIn()
    demand_mode: Optional[Literal["ml", "elasticity", "hybrid"]] = None
    price_points: int = Field(41, ge=5, le=201)
    evaluate_price: Optional[float] = Field(None, gt=0)


class DecisionRequest(BaseModel):
    status: Literal["approved", "rejected"]
    decided_by: str = Field(min_length=1, max_length=120)
    note: Optional[str] = Field(None, max_length=2000)
