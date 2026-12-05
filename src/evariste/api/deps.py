"""Request-scoped FastAPI dependencies for the ``/user`` BFF."""

from __future__ import annotations

import logging
from typing import Optional, Tuple

from fastapi import Depends, Header, HTTPException, Request
from starlette.requests import HTTPConnection

from evariste.auth.deps import authenticate_key, authenticate_user
from evariste.auth.tenancy import Tenant
from evariste.repositories import Store

_log = logging.getLogger(__name__)


def _get_store(request: Request) -> Store:
    """Pull the mounted :class:`Store` off ``app.state``."""
    store = getattr(request.app.state, "store", None)
    if store is None:
        raise HTTPException(
            status_code=503,
            detail="store not initialized",
        )
    return store


async def _bearer_dep(
    authorization: Optional[str] = Header(default=None),
    store: Store = Depends(_get_store),
) -> Tenant:
    """API-key-only gate."""
    return authenticate_key(authorization, store)


async def _user_dep(
    authorization: Optional[str] = Header(default=None),
    store: Store = Depends(_get_store),
) -> Tuple[Tenant, Optional[str]]:
    """User-aware gate: API key OR HS256 JWT."""
    return authenticate_user(authorization, store)


async def _project_gate(conn: HTTPConnection) -> None:
    """Every ``/projects/{project_id}/…`` route: a team member reaches only the projects a team of theirs was granted (404."""
    project_id = conn.path_params.get("project_id")
    header = conn.headers.get("authorization")
    if not project_id or not header or conn.scope.get("type") != "http":
        return
    store = getattr(conn.app.state, "store", None)
    if store is None:
        return
    from evariste.services.errors import ServiceError
    from evariste.services.teams import require_project_access
    tenant, user_id = authenticate_user(header, store)
    try:
        require_project_access(store, tenant.id, user_id, project_id, "read")
    except ServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from None
