"""``/user/projects``: workspace project routes, graph views, chat, preview, and databases."""

from __future__ import annotations

from fastapi import APIRouter

from evariste.api.routers.projects import (
    ask,
    crud,
    databases,
    environment,
    files,
    git,
    preview,
    views,
    workspace,
)

router = APIRouter()
for _module in (crud, views, ask, files, workspace, preview, environment, databases, git):
    router.include_router(_module.router)
