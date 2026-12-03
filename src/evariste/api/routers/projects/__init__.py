"""``/user/projects``: a project groups a tenant's repos and owns a slice of
its graph, an agent chat, and a hosted workspace.

LLM keys are bring-your-own: the dashboard keeps them in the browser and
sends them with each ask, so the server never stores them.

Every route here runs :func:`evariste.api.deps._project_gate` first: a team
member sees only the projects their teams were granted.
"""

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
