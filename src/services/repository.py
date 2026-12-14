"""Recommendation history + approval workflow (PostgreSQL, SQLite fallback)."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import (Column, DateTime, Float, Integer, MetaData, String, Table, Text, create_engine,
                        insert, select, text, update)

from src.services.errors import InvalidRequestError, NotFoundError
from src.utils.jsonutil import to_jsonable

log = logging.getLogger(__name__)
STATUSES = ("pending", "approved", "rejected")


class RecommendationRepository:
    """Stores recommendations. Nothing here ever changes real prices."""

    def __init__(self, cfg: dict[str, Any], url: str | None = None) -> None:
        self.cfg = cfg
        self.engine, self.backend = self._connect(url or cfg["database"]["url"])
        md = MetaData()
        self.table = Table(
            "recommendations", md,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("created_at", DateTime(timezone=True), nullable=False),
            Column("product_id", String(160), index=True, nullable=False),
            Column("status", String(16), nullable=False),
            Column("objective", String(16)), Column("current_price", Float), Column("recommended_price", Float),
            Column("payload", Text, nullable=False), Column("source", String(32)),
            Column("decided_by", String(120)), Column("decided_at", DateTime(timezone=True)),
            Column("note", Text))
        md.create_all(self.engine)

    def _connect(self, url: str):
        timeout = int(self.cfg["database"].get("connect_timeout", 3))
        try:
            if url.startswith("sqlite"):
                eng = create_engine(url, connect_args={"check_same_thread": False})
            else:
                eng = create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": timeout})
            with eng.connect() as conn:
                conn.execute(text("SELECT 1"))
            return eng, eng.dialect.name
        except Exception as exc:
            path = Path(self.cfg["resolved_paths"]["history_sqlite"])
            path.parent.mkdir(parents=True, exist_ok=True)
            log.warning("Database unreachable (%s); falling back to SQLite at %s", type(exc).__name__, path)
            eng = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})
            return eng, "sqlite"

    @staticmethod
    def _row(r: Any) -> dict[str, Any]:
        d = dict(r._mapping)
        d["payload"] = json.loads(d["payload"])
        for k in ("created_at", "decided_at"):
            d[k] = d[k].isoformat() if d.get(k) else None
        return d

    def save(self, rec: dict[str, Any], source: str = "api") -> int:
        slim = {k: v for k, v in rec.items() if k != "curve"}
        with self.engine.begin() as conn:
            res = conn.execute(insert(self.table).values(
                created_at=datetime.now(timezone.utc), product_id=rec["product_id"], status="pending",
                objective=rec.get("objective"), current_price=rec.get("current_price"),
                recommended_price=rec.get("recommended_price"),
                payload=json.dumps(to_jsonable(slim)), source=source))
            return int(res.inserted_primary_key[0])

    def list(self, product_id: str | None = None, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        q = select(self.table).order_by(self.table.c.id.desc()).limit(limit)
        if product_id:
            q = q.where(self.table.c.product_id == product_id)
        if status:
            q = q.where(self.table.c.status == status)
        with self.engine.connect() as conn:
            return [self._row(r) for r in conn.execute(q)]

    def get(self, rec_id: int) -> dict[str, Any]:
        with self.engine.connect() as conn:
            r = conn.execute(select(self.table).where(self.table.c.id == rec_id)).first()
        if r is None:
            raise NotFoundError(f"Recommendation {rec_id} not found.")
        return self._row(r)

    def decide(self, rec_id: int, status: str, decided_by: str, note: str | None = None) -> dict[str, Any]:
        if status not in ("approved", "rejected"):
            raise InvalidRequestError("status must be 'approved' or 'rejected'.")
        cur = self.get(rec_id)
        if cur["status"] != "pending":
            raise InvalidRequestError(f"Recommendation {rec_id} is already {cur['status']}.")
        with self.engine.begin() as conn:
            conn.execute(update(self.table).where(self.table.c.id == rec_id).values(
                status=status, decided_by=decided_by, note=note, decided_at=datetime.now(timezone.utc)))
        return self.get(rec_id)
