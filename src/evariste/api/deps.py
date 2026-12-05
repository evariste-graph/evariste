"""Request-scoped FastAPI dependencies for the local workspace gateway."""

from __future__ import annotations

import hmac
from typing import Optional

from fastapi import HTTPException, Request

from evariste.repositories import Store


def parse_bearer(header: Optional[str]) -> Optional[str]:
    """Extract the token from an ``Authorization: Bearer <token>`` header."""
    if not header:
        return None
    parts = header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    tok = parts[1].strip()
    return tok or None


def check_auth_token(presented: Optional[str], required: Optional[str]) -> bool:
    """True when no token is required, or when ``presented`` matches ``required``."""
    if not required:
        return True
    return bool(presented) and hmac.compare_digest(presented, required)


def _get_store(request: Request) -> Store:
    """Pull the mounted :class:`Store` off ``app.state``."""
    store = getattr(request.app.state, "store", None)
    if store is None:
        raise HTTPException(status_code=503, detail="store not initialized")
    return store
