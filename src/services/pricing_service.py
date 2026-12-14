"""Service layer: product lookup, recommendations, simulation, history, metrics."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.optimization.constraints import PricingConstraints, compute_bounds, violation_masks
from src.optimization.demand_curve import DemandCurveBuilder
from src.optimization.explain import DISCLAIMER, build_explanation
from src.optimization.optimizer import PriceOptimizer
from src.services.errors import InvalidRequestError, NotFoundError
from src.services.model_service import ModelService
from src.services.repository import RecommendationRepository
from src.utils.jsonutil import to_jsonable

log = logging.getLogger(__name__)


class PricingService:
    def __init__(self, cfg: dict[str, Any], models: ModelService, repo: RecommendationRepository) -> None:
        self.cfg, self.models, self.repo = cfg, models, repo

    # ------------------------------------------------------------- products
    def _catalog(self) -> pd.DataFrame:
        b = self.models.bundle
        ctx = b.product_context
        st = b.product_state[["product_id", "current_price", "week_start"]]
        el = b.elasticity[["product_id", "elasticity_final", "elasticity_source", "confidence",
                           "sufficient_variation"]]
        return ctx.merge(st, on="product_id").merge(el, on="product_id", how="left")

    def list_products(self, category: str | None = None, search: str | None = None,
                      limit: int = 100, offset: int = 0) -> dict[str, Any]:
        df = self._catalog()
        if category:
            df = df[(df["m5_category_code"] == category) | (df["m5_category"] == category)]
        if search:
            s = search.lower()
            df = df[df["product_id"].str.lower().str.contains(s) | df["simulated_name"].str.lower().str.contains(s)]
        total = len(df)
        df = df.sort_values("product_id").iloc[offset: offset + limit]
        cols = ["product_id", "simulated_name", "m5_category_code", "m5_category", "current_price",
                "synthetic_unit_cost", "synthetic_inventory_on_hand", "synthetic_competitor_price",
                "elasticity_final", "elasticity_source", "confidence"]
        return to_jsonable({"total": total, "limit": limit, "offset": offset,
                            "items": df[cols].to_dict("records")})

    def get_product(self, product_id: str) -> dict[str, Any]:
        df = self._catalog()
        row = df[df["product_id"] == product_id]
        if row.empty:
            raise NotFoundError(f"Unknown product_id '{product_id}'.")
        d = row.iloc[0].to_dict()
        d["notes"] = ["Taxonomy is a simulated mapping; cost/inventory/competitor values are synthetic."]
        return to_jsonable(d)

    # ------------------------------------------------------------- core
    def _constraints(self, overrides: dict[str, Any] | None) -> tuple[PricingConstraints, dict[str, Any]]:
        ov = dict(overrides or {})
        extra = {"price_floor": ov.pop("price_floor", None), "price_ceiling": ov.pop("price_ceiling", None)}
        try:
            return PricingConstraints.from_config(self.cfg, **ov), extra
        except ValueError as exc:
            raise InvalidRequestError(str(exc)) from exc

    def _prepare(self, ids: list[str], overrides: dict[str, Any] | None, price_bounds: dict[str, Any],
                 demand_mode: str | None):
        b = self.models.bundle
        ids = list(dict.fromkeys(ids))
        ps = b.product_state.set_index("product_id", drop=False)
        missing = [p for p in ids if p not in ps.index]
        if missing:
            raise NotFoundError(f"Unknown product_id(s): {missing[:5]}")
        state = ps.loc[ids].reset_index(drop=True)
        ctx = b.product_context.set_index("product_id").loc[ids].reset_index()
        el = b.elasticity.set_index("product_id").reindex(ids).reset_index()
        ov = {k: v for k, v in (overrides or {}).items() if v is not None}
        n = len(ids)
        for k in ("current_price", "unit_cost"):
            if k in ov and ov[k] <= 0:
                raise InvalidRequestError(f"{k} must be > 0")
        if "inventory" in ov and ov["inventory"] < 0:
            raise InvalidRequestError("inventory must be >= 0")
        cur = state["current_price"].to_numpy(float)
        if "current_price" in ov:
            cur = np.full(n, float(ov["current_price"]))
        frame = pd.DataFrame({
            "product_id": ids, "current_price": cur,
            "unit_cost": np.full(n, float(ov["unit_cost"])) if "unit_cost" in ov else ctx["synthetic_unit_cost"].to_numpy(float),
            "inventory": np.full(n, float(ov["inventory"])) if "inventory" in ov else ctx["synthetic_inventory_on_hand"].to_numpy(float),
            "competitor_price": np.full(n, float(ov["competitor_price"])) if "competitor_price" in ov else ctx["synthetic_competitor_price"].to_numpy(float),
            "price_floor": np.full(n, float(price_bounds["price_floor"])) if price_bounds.get("price_floor") is not None else ctx["synthetic_price_floor"].to_numpy(float),
            "price_ceiling": np.full(n, float(price_bounds["price_ceiling"])) if price_bounds.get("price_ceiling") is not None else ctx["synthetic_price_ceiling"].to_numpy(float),
        })
        mode = demand_mode or self.cfg["pricing"]["demand_mode"]
        fb = self.cfg["elasticity"]["fallback_elasticity"]
        builder = DemandCurveBuilder(b.model, state, cur, el["elasticity_final"].to_numpy(float), mode,
                                     self.cfg["pricing"]["hybrid_min_ml_slope"], fb)
        return ids, frame, builder, ctx, el, mode

    def _curves(self, frame: pd.DataFrame, builder: DemandCurveBuilder, c: PricingConstraints,
                points: int, width: float | None = None) -> list[dict[str, Any]]:
        cur = frame["current_price"].to_numpy(float)
        w = width if width is not None else max(c.max_price_change_pct, 0.20)
        grid = np.linspace(1 - w, 1 + w, points)[None, :] * cur[:, None]
        demand = builder(grid)
        inv = np.where(frame["inventory"].isna(), np.inf, frame["inventory"]).astype(float)[:, None]
        units = np.minimum(demand, inv)
        cost = frame["unit_cost"].to_numpy(float)[:, None]
        return [{"prices": grid[i].round(4).tolist(), "demand": demand[i].tolist(), "units": units[i].tolist(),
                 "revenue": (grid[i] * units[i]).tolist(), "profit": ((grid[i] - cost[i]) * units[i]).tolist()}
                for i in range(len(cur))]

    def _run(self, ids: list[str], overrides: dict[str, Any] | None, constraints: dict[str, Any] | None,
             demand_mode: str | None, include_curve: bool = False, curve_points: int = 41) -> list[dict[str, Any]]:
        cons, pb = self._constraints(constraints)
        ids, frame, builder, ctx, el, mode = self._prepare(ids, overrides, pb, demand_mode)
        pc = self.cfg["pricing"]
        opt = PriceOptimizer(cons, pc["n_candidates"], bool(pc.get("refine", True)), pc.get("refine_max_products", 25))
        recs = opt.recommend_many(frame, builder)
        curves = self._curves(frame, builder, cons, curve_points) if include_curve else None
        version = self.models.bundle.version
        now = datetime.now(timezone.utc).isoformat()
        for i, rec in enumerate(recs):
            e = el.iloc[i]
            extra = {"elasticity": {"value": e["elasticity_final"], "source": e["elasticity_source"],
                                    "confidence": e["confidence"]},
                     "curve_source": str(builder.curve_source[i])}
            explanation, warnings = build_explanation(rec, extra)
            rec.update(extra)
            rec.update(demand_mode=mode, ml_implied_elasticity=None if np.isnan(builder.ml_slope[i]) else float(builder.ml_slope[i]),
                       explanation=explanation, warnings=warnings, disclaimer=DISCLAIMER, is_causal_estimate=False,
                       model_version=version, created_utc=now, product_name=ctx.iloc[i]["simulated_name"],
                       category=ctx.iloc[i]["m5_category"], requires_human_approval=True)
            if curves is not None:
                rec["curve"] = curves[i]
        return to_jsonable(recs)

    # ------------------------------------------------------------- public API
    def recommend(self, product_id: str, overrides: dict[str, Any] | None = None,
                  constraints: dict[str, Any] | None = None, demand_mode: str | None = None,
                  include_curve: bool = False, save: bool = True) -> dict[str, Any]:
        rec = self._run([product_id], overrides, constraints, demand_mode, include_curve)[0]
        if save:
            rec["history_id"] = self.repo.save(rec, "recommend")
        return rec

    def batch(self, product_ids: list[str] | None = None, category: str | None = None, limit: int = 200,
              constraints: dict[str, Any] | None = None, demand_mode: str | None = None,
              save: bool = False) -> dict[str, Any]:
        if product_ids is None:
            ids = self.list_products(category=category, limit=limit)["items"]
            product_ids = [x["product_id"] for x in ids]
        if not product_ids:
            raise InvalidRequestError("No products selected.")
        recs = self._run(product_ids, None, constraints, demand_mode)
        if save:
            for r in recs:
                r["history_id"] = self.repo.save(r, "batch")
        changed = [r for r in recs if r["status"] == "optimized"]
        return {"n_products": len(recs), "n_changed": len(changed),
                "n_infeasible": sum(r["status"] == "infeasible_hold" for r in recs),
                "n_constraint_violations": sum(bool(r["constraint_violations"]) for r in recs),
                "disclaimer": DISCLAIMER, "results": recs}

    def simulate(self, product_id: str, overrides: dict[str, Any] | None = None,
                 constraints: dict[str, Any] | None = None, demand_mode: str | None = None,
                 price_points: int = 41, evaluate_price: float | None = None) -> dict[str, Any]:
        rec = self._run([product_id], overrides, constraints, demand_mode, include_curve=True,
                        curve_points=price_points)[0]
        out: dict[str, Any] = {"recommendation": rec, "curve": rec["curve"], "disclaimer": DISCLAIMER}
        if evaluate_price is not None:
            if evaluate_price <= 0:
                raise InvalidRequestError("evaluate_price must be > 0")
            cons, pb = self._constraints(constraints)
            _, frame, builder, _, _, _ = self._prepare([product_id], overrides, pb, demand_mode)
            d = float(builder(np.array([[evaluate_price]]))[0, 0])
            inv = frame["inventory"].iloc[0]
            u = min(d, inv) if not np.isnan(inv) else d
            cost = frame["unit_cost"].iloc[0]
            bnd = compute_bounds(frame["current_price"].to_numpy(float), frame["unit_cost"].to_numpy(float),
                                 frame["competitor_price"].to_numpy(float), frame["price_floor"].to_numpy(float),
                                 frame["price_ceiling"].to_numpy(float), cons)
            out["evaluated_price"] = to_jsonable({
                "price": evaluate_price, "expected_demand": d, "expected_units": u,
                "expected_revenue": evaluate_price * u, "expected_profit": (evaluate_price - cost) * u,
                "margin": (evaluate_price - cost) / evaluate_price,
                "constraint_violations": [k for k, m in violation_masks([evaluate_price], bnd).items() if bool(m[0])]})
        return to_jsonable(out)

    def history(self, product_id: str | None = None, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        return self.repo.list(product_id, status, limit)

    def decide(self, rec_id: int, status: str, decided_by: str, note: str | None = None) -> dict[str, Any]:
        return self.repo.decide(rec_id, status, decided_by, note)

    def metrics(self) -> dict[str, Any]:
        b = self.models.bundle
        el = b.elasticity
        return to_jsonable({
            "model_version": b.version, "model_name": b.metadata.get("model_name"),
            "demand_metrics": b.metadata.get("metrics"), "splits": b.metadata.get("splits"),
            "elasticity_summary": b.metadata.get("elasticity_summary"),
            "elasticity_source_counts": el["elasticity_source"].value_counts().to_dict(),
            "backtest": b.backtest, "caveats": b.metadata.get("caveats"),
            "libraries": b.metadata.get("libraries"), "synthetic_demo": b.metadata.get("synthetic_demo", False)})
