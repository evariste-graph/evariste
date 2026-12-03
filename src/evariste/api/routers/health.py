"""Health check for the ``/user`` surface.

Unauthenticated by design — load balancers and uptime monitors
need a cheap probe that doesn't require a key. Returns a tiny
JSON blob rather than a plain string so clients can distinguish
"server up" from "proxy returning HTML error page" without parsing.
"""

from __future__ import annotations

from fastapi import APIRouter

# Module-level ``router`` with the full ``/user`` prefix so
# Évariste's static scanner (``src/evariste/scanner/engine.py``) can
# resolve ``@router.get("/health")`` to the fully-qualified route
# ``GET /user/health`` without any cross-file reasoning. Every
# other slice under :mod:`.routers` follows the same convention.
router = APIRouter(prefix="/user", tags=["user"])


@router.get("/health")
def user_health() -> dict:
    return {"ok": True, "surface": "user", "openapi": "/docs"}
