"""``/user/projects``: a project groups a tenant's repos and owns a slice of its graph, an agent chat, and a hosted."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from evariste.api.deps import _project_gate
from evariste.api.routers.projects import (
    access,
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
for _module in (crud, views, ask, files, workspace, preview, environment, databases, git, access):
    router.include_router(_module.router, dependencies=[Depends(_project_gate)])
