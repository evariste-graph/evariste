"""Request-scoped FastAPI dependencies for the ``/user`` BFF.

Why this file exists (Oct 2026 reorg):
--------------------------------------
Before the split, each ``_register_*`` registrar took a curried
``store`` + ``user_dep`` + ``bearer_dep`` from
``make_user_router(store)`` so endpoints could close over them.
That shape made every endpoint invisible to Évariste's static
scanner's prefix-propagation (which only tracks
``router = APIRouter(prefix=...)`` assignments inside the same
module).

Fix: each slice declares its OWN module-level
``router = APIRouter(prefix="/user")``, and the auth / store
dependencies resolve at request time out of
``request.app.state.store`` via standard FastAPI ``Depends``. This
is also the idiomatic FastAPI shape for larger apps, and it means
tests can swap stores in parallel without stepping on a global.

The auth decisions (401 / 402) live in :mod:`evariste.auth.deps`; the
dependencies here only inject the store.

Public names:

* :func:`_get_store`   — lift ``store`` off ``request.app.state``.
* :func:`_bearer_dep`  — ``sk_live_...`` API-key gate. Returns a
                        :class:`..auth.tenancy.Tenant`.
* :func:`_user_dep`    — API-key or JWT gate. Returns
                        ``(Tenant, Optional[user_id])``.
"""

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
    """Pull the mounted :class:`Store` off ``app.state``.

    Callers that mount this package's routers (:func:`evariste.api.app.create_app`,
    test fixtures) MUST do
    ``app.state.store = store`` *before* their first request.
    A missing store surfaces as 503 (not 500) so a misconfigured
    deployment reports "temporarily unavailable" rather than a
    stack trace.
    """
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
    """API-key-only gate. Rejects JWTs — use ``_user_dep`` for those.

    Hot path for machine clients (CLI, MCP, CI). The dashboard uses
    ``_user_dep`` instead so a session JWT works at the same URLs.
    """
    return authenticate_key(authorization, store)


async def _user_dep(
    authorization: Optional[str] = Header(default=None),
    store: Store = Depends(_get_store),
) -> Tuple[Tenant, Optional[str]]:
    """User-aware gate: API key OR HS256 JWT. Returns
    ``(tenant, user_id)``. ``user_id`` is None when the caller
    authenticated with an API key (which is tenant-scoped, not
    user-scoped).
    """
    return authenticate_user(authorization, store)


async def _project_gate(conn: HTTPConnection) -> None:
    """Every ``/projects/{project_id}/…`` route: a team member reaches only
    the projects a team of theirs was granted (404 otherwise, as for a
    project of another tenant). Owners and API keys pass.

    Requests without ``Authorization`` (the Live iframe on its cookie, the
    activity socket on ``?token=``) are left to the route's own check.
    """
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
