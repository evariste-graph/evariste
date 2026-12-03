"""Bearer authentication for HTTP routes."""

from __future__ import annotations

import logging
from typing import Optional, Tuple

from fastapi import Header, HTTPException

from evariste.auth.tenancy import (
    Tenant,
    TenantNotFound,
    TenantSuspended,
    parse_bearer,
    resolve_bearer,
    resolve_bearer_any,
)

_log = logging.getLogger(__name__)


def authenticate_key(authorization: Optional[str], store) -> Tenant:
    """Resolve an ``Authorization`` header carrying an API key."""
    token = parse_bearer(authorization)
    try:
        return resolve_bearer(token, store=store)
    except TenantNotFound:
        raise HTTPException(status_code=401, detail="invalid_api_key")
    except TenantSuspended:
        raise HTTPException(status_code=402, detail="subscription_inactive")


def authenticate_user(authorization: Optional[str], store) -> Tuple[Tenant, Optional[str]]:
    """Resolve an ``Authorization`` header carrying an API key or a session JWT."""
    token = parse_bearer(authorization)
    try:
        return resolve_bearer_any(token, store=store)
    except TenantNotFound as e:
        _log.warning("user auth rejected: %s", e)
        raise HTTPException(status_code=401, detail="invalid_credentials")
    except TenantSuspended:
        raise HTTPException(status_code=402, detail="subscription_inactive")


def make_bearer_dep(store):
    """``Depends``-able API-key gate bound to ``store``."""

    async def bearer_dep(authorization: Optional[str] = Header(default=None)) -> Tenant:
        return authenticate_key(authorization, store)

    return bearer_dep
