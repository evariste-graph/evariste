"""HTTP endpoints for graph ingestion."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict
from typing import Any, Dict, Optional, Tuple

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from evariste.graph.digest import canonical_version
from evariste.repositories import GraphSnapshotMeta, Store
from evariste.services.activity import notify_snapshot
from evariste.services.graph_cache import GraphCache


class ScanResponseMeta(BaseModel):
    version: str
    nodes: int
    edges: int
    uploaded_at: int

    @classmethod
    def of(cls, meta: GraphSnapshotMeta) -> "ScanResponseMeta":
        return cls(**asdict(meta))


class ScanUploadBody(BaseModel):
    """Body of ``POST /v1/scan``."""

    nodes: list[dict[str, Any]] = Field(default_factory=list)
    edges: list[dict[str, Any]] = Field(default_factory=list)
    format: Optional[int] = None
    ev_version: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)
    hook_calls: list[list[Any]] = Field(default_factory=list)
    sources: dict[str, str] = Field(default_factory=dict)


def _derive_and_store_annotations(
    store: Store, computed: str, payload_dict: Dict[str, Any],
    *, stream: Optional[str] = None, prev_version: Optional[str] = None,
) -> None:
    """Auto-label a newly uploaded graph and close any open episode."""
    try:
        from evariste.graph.annotations import derive_annotations
        from evariste.graph.model import Graph
        from evariste.scanner.cache import deserialize_graph
        _g = Graph()
        deserialize_graph(payload_dict, _g)
        anns = derive_annotations(_g)
        if anns:
            store.annotations.put(computed, anns)
        open_ep = store.episodes.latest_open(stream)
        base_ver = (open_ep.start_snapshot if open_ep and open_ep.start_snapshot else prev_version)
        if open_ep is not None and base_ver and base_ver != computed:
            old_g = store.snapshots.load_graph(base_ver)
            if old_g is not None:
                from evariste.agent.episodes import close_open_episode
                close_open_episode(
                    old_g, _g,
                    stream=stream,
                    new_version=computed, store=store,
                )
    except Exception as e:                                           # pragma: no cover
        logging.getLogger(__name__).warning(
            "annotation derivation failed on POST /v1/scan version=%s: %r",
            computed, e,
        )


def _register_scan_routes(
    router: APIRouter, store: Store, cache: GraphCache
) -> None:
    """Attach the three ``/v1/scan*`` endpoints to ``router``."""

    @router.head("/scan", status_code=200)
    async def _head_scan(version: str) -> Response:
        if store.snapshots.exists(version):
            return Response(status_code=200)
        return Response(status_code=404)

    @router.post("/scan", status_code=201)
    async def _post_scan(
        body: ScanUploadBody,
        request: Request,                                            # noqa: ARG001
        x_evariste_version: Optional[str] = Header(default=None),
        x_evariste_stream: Optional[str] = Header(default=None),
    ) -> JSONResponse:
        def _ingest() -> Tuple[str, Optional[str], Any]:
            payload_dict = body.model_dump()
            computed = canonical_version(payload_dict)
            if x_evariste_version is not None and x_evariste_version != computed:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": "version_mismatch",
                        "client_version": x_evariste_version,
                        "server_version": computed,
                    },
                )
            stream = (x_evariste_stream or "").strip()[:80] or None
            if stream and stream.startswith("project:"):
                raise HTTPException(status_code=400, detail="project_stream_reserved")
            already_had = store.snapshots.exists(computed)
            prev_meta = store.snapshots.latest(stream=stream, legacy_fallback=False)
            meta = store.snapshots.put(computed, payload_dict, stream=stream)
            cache.evict(computed)
            if not already_had:
                _derive_and_store_annotations(
                    store, computed, payload_dict,
                    stream=stream,
                    prev_version=prev_meta.version if prev_meta else None,
                )
            return computed, stream, meta

        computed, stream, meta = await asyncio.to_thread(_ingest)
        notify_snapshot(
            computed,
            nodes=meta.nodes, edges=meta.edges, stream=stream,
        )
        return JSONResponse(
            status_code=201,
            content=ScanResponseMeta.of(meta).model_dump(),
        )

    @router.get("/scan/latest", status_code=200)
    async def _latest_scan() -> JSONResponse:
        meta = store.snapshots.latest()
        if meta is None:
            raise HTTPException(status_code=404, detail="no_snapshots")
        return JSONResponse(content=ScanResponseMeta.of(meta).model_dump())


class LinkedProject(BaseModel):
    id: str
    name: str
    repos: list[str]


class LinkedProjectList(BaseModel):
    projects: list[LinkedProject]


class ProjectSyncBody(BaseModel):
    version: str
    repo: str
    branch: Optional[str] = None
    who: Optional[str] = None


class ProjectSyncResponse(BaseModel):
    version: str
    nodes: int
    edges: int
    changed: int
    files: list[str]


def _register_link_routes(router: APIRouter, store: Store) -> None:
    """``evariste link``: list projects, and merge a linked checkout's upload into its project."""
    from fastapi.concurrency import run_in_threadpool

    from evariste.services.live_link import merge_repo_upload, publish_edit

    @router.get("/projects", response_model=LinkedProjectList)
    async def _linkable_projects() -> LinkedProjectList:
        return LinkedProjectList(projects=[
            LinkedProject(id=p["id"], name=p["name"],
                          repos=[r.name for r in store.repos.list_for_project(p["id"])])
            for p in store.projects.list()
        ])

    @router.post("/projects/{project_id}/sync", response_model=ProjectSyncResponse)
    async def _sync_project(
        project_id: str,
        body: ProjectSyncBody,
    ) -> ProjectSyncResponse:
        if store.projects.get(project_id) is None:
            raise HTTPException(status_code=404, detail="project_not_found")
        try:
            result = await run_in_threadpool(
                merge_repo_upload, store, project_id, body.version, body.repo)
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        if result is None:
            raise HTTPException(status_code=404, detail="upload_first")
        if result.changed:
            publish_edit(project_id, result,
                         who=body.who, repo=body.repo, branch=body.branch)
        return ProjectSyncResponse(
            version=result.version, nodes=result.nodes, edges=result.edges,
            changed=len(result.changed), files=result.files[:20],
        )


def make_router(store: Store, cache: GraphCache) -> APIRouter:
    """Build the ``/v1/scan`` router wired to a specific store + cache."""
    router = APIRouter(prefix="/v1", tags=["scan"])
    _register_scan_routes(router, store, cache)
    _register_link_routes(router, store)
    return router
