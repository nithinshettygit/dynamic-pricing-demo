"""FastAPI application: decision-support pricing API (never changes real prices)."""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.schemas import BatchRequest, DecisionRequest, RecommendRequest, SimulateRequest
from src.config import load_config
from src.services.errors import AppError
from src.services.factory import Services, build_services
from src.utils.logging_utils import setup_logging

log = logging.getLogger("rdp.api")


def _err(status: int, code: str, message: str, details: Any = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message, "details": details}})


def create_app(cfg: dict[str, Any] | None = None, services: Services | None = None) -> FastAPI:
    setup_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services or build_services(cfg or load_config())
        yield

    app = FastAPI(title="Dynamic Pricing API", version="0.2.0", lifespan=lifespan,
                  description="Decision support only. Recommendations require human approval.")

    def svc(request: Request) -> Services:
        return request.app.state.services

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        t = time.perf_counter()
        response = await call_next(request)
        log.info("%s %s -> %s (%.0f ms)", request.method, request.url.path, response.status_code,
                 (time.perf_counter() - t) * 1000)
        return response

    @app.exception_handler(AppError)
    async def app_error_handler(_: Request, exc: AppError):
        return _err(exc.status_code, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_: Request, exc: RequestValidationError):
        details = [{"loc": [str(x) for x in e["loc"]], "msg": e["msg"]} for e in exc.errors()]
        return _err(422, "VALIDATION_ERROR", "Request validation failed.", details)

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception):
        log.exception("Unhandled error")
        return _err(500, "INTERNAL_ERROR", "Unexpected server error.")

    @app.get("/health")
    def health(request: Request):
        s = svc(request)
        return {"status": "ok" if s.models.is_ready() else "degraded", **s.models.status(),
                "database_backend": s.repo.backend}

    @app.get("/products")
    def products(request: Request, category: str | None = None, search: str | None = None,
                 limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)):
        return svc(request).pricing.list_products(category, search, limit, offset)

    @app.get("/products/{product_id}")
    def product(product_id: str, request: Request):
        return svc(request).pricing.get_product(product_id)

    @app.post("/pricing/recommend")
    def recommend(body: RecommendRequest, request: Request):
        return svc(request).pricing.recommend(
            body.product_id, body.overrides.model_dump(exclude_none=True),
            body.constraints.model_dump(exclude_none=True), body.demand_mode, body.include_curve, body.save)

    @app.post("/pricing/batch")
    def batch(body: BatchRequest, request: Request):
        return svc(request).pricing.batch(body.product_ids, body.category, body.limit,
                                          body.constraints.model_dump(exclude_none=True), body.demand_mode, body.save)

    @app.post("/pricing/simulate")
    def simulate(body: SimulateRequest, request: Request):
        return svc(request).pricing.simulate(
            body.product_id, body.overrides.model_dump(exclude_none=True),
            body.constraints.model_dump(exclude_none=True), body.demand_mode, body.price_points, body.evaluate_price)

    @app.get("/pricing/history")
    def history(request: Request, product_id: str | None = None, status: str | None = None,
                limit: int = Query(100, ge=1, le=1000)):
        return {"items": svc(request).pricing.history(product_id, status, limit)}

    @app.post("/pricing/history/{rec_id}/decision")
    def decision(rec_id: int, body: DecisionRequest, request: Request):
        """Approval workflow: records a human decision. Does NOT change any real price."""
        return svc(request).pricing.decide(rec_id, body.status, body.decided_by, body.note)

    @app.get("/model/metrics")
    def model_metrics(request: Request):
        return svc(request).pricing.metrics()

    return app


app = create_app()
