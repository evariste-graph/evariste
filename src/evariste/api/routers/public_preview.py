"""Permanent public Live URLs: ``/p/{preview_hash}/…``.

The hash is an unlisted capability token stored on the project. Anyone with
the link can view the running preview; Launch still happens inside Évariste.
"""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Request

from evariste.api.deps import _get_store
from evariste.api.routers.projects.workspace import (
    _LIVE_COOKIE,
    serve_live_proxy,
)
from evariste.repositories import Store
from evariste.services.preview import by_live_cookie
from evariste.services.preview import current as preview_current

router = APIRouter(tags=["public — Live preview"])


@router.api_route(
    "/p/{preview_hash}/{path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
    include_in_schema=False,
)
@router.api_route(
    "/p/{preview_hash}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
    include_in_schema=False,
)
@router.api_route(
    "/p/{preview_hash}/",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
    include_in_schema=False,
)
async def permanent_live_proxy(
    preview_hash: str,
    request: Request,
    path: str = "",
    store: Store = Depends(_get_store),
):
    """Serve Live under the project's permanent hash (no session login)."""
    def _lookup_and_start():
        proj = store.projects.get_by_preview_hash(preview_hash)
        if proj is None:
            return None, None
        sess = preview_current(proj.tenant_id, proj.id)
        if sess is None and request.method == "GET" and not path.startswith("_api/"):
            try:
                from evariste.services.project_graph import graph_with_memory
                from evariste.services.repo_workspace import ensure_workspace
                from evariste.services.views import start_live

                ws = ensure_workspace(
                    tenant_id=proj.tenant_id, project_id=proj.id, store=store,
                )
                if ws is not None:
                    graph, *_ = graph_with_memory(store, proj.tenant_id, proj.id)
                    start_live(ws, store, proj.tenant_id, proj.id, graph)
                    sess = preview_current(proj.tenant_id, proj.id)
            except Exception:
                pass
        return proj, sess

    project, session = await asyncio.to_thread(_lookup_and_start)
    if project is None:
        raise HTTPException(status_code=404, detail="unknown preview link")
    cookie = request.cookies.get(_LIVE_COOKIE) or ""
    via_cookie = by_live_cookie(project.id, cookie) is not None
    # Knowing the hash is enough to view (unlisted link). Mint the Live
    # cookie on first hit so Vite's follow-up JS/CSS stay on this path.
    mint = session is not None and bool(session.auth_token) and not via_cookie
    return await serve_live_proxy(
        request,
        tenant_id=project.tenant_id,
        project_id=project.id,
        path=path,
        via_cookie=via_cookie,
        preview_hash=preview_hash,
        mint_cookie=mint,
    )
