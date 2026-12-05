"""Health check for the ``/user`` surface."""

from __future__ import annotations

from fastapi import APIRouter

# Module-level ``router`` with the full ``/user`` prefix so Évariste's static scanner.
router = APIRouter(prefix="/user", tags=["user"])


@router.get("/health")
def user_health() -> dict:
    return {"ok": True, "surface": "user", "openapi": "/docs"}
