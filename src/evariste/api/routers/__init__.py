"""HTTP routers under ``/user``."""

from __future__ import annotations

from fastapi import APIRouter

from evariste.api.routers import (
    account,
    billing,
    health,
    integrations,
    keys,
    projects,
    resources,
    session,
)

USER_ROUTERS = (
    health,
    session,
    account,
    keys,
    billing,
    resources,
    projects,
    integrations,
)


def make_user_router() -> APIRouter:
    """All ``/user`` routes on one router (each module carries the prefix)."""
    main = APIRouter()
    for module in USER_ROUTERS:
        main.include_router(module.router)
    return main
