"""HTTP endpoints for graph ingestion.

The wire shape:

``HEAD /v1/scan?version=<sha256>``
    Cheapness: 0 bytes uploaded, ~1 indexed SQLite SELECT.
    Response: 200 if we already have that snapshot for the caller's
    tenant, 404 if we don't. The agent uses this as a pre-flight: if
    nothing changed since last connect, the whole upload step is
    skipped and the WS handshake can carry the same ``?version`` hint
    directly.

``POST /v1/scan`` (Bearer required, JSON body)
    Body: serialized-graph dict matching :func:`evariste.scanner.engine.\
    serialize_graph`'s output (``{"nodes": [...], "edges": [...], …}``).
    The ``X-Evariste-Version`` header carries the agent's locally-computed
    sha256; the server recomputes it server-side and rejects on mismatch
    (a sanity check against accidental corruption / chunked-upload
    truncation, not a security boundary — we already trust the Bearer).
    Response: 201 + ``GraphSnapshotMeta`` on success, 409 on hash
    mismatch.

Both endpoints honor ``X-Evariste-Tenant`` only as a debug echo —
authoritative tenant resolution is always the Bearer token. We do NOT
allow a client to claim a tenant id; that would be a trivial impersonation
hole.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, Optional

# FastAPI / Pydantic are imported at module top because this module
# IS the gateway HTTP layer — there's no path that imports it without
# wanting fastapi. (Compare with ``mcp.register_ws_route`` which lazy-
# imports because stdio clients shouldn't pay for fastapi.)
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from evariste.services.activity import notify_snapshot
from evariste.services.graph_cache import GraphCache
from evariste.repositories import GraphSnapshotMeta, Store
from evariste.auth.tenancy import Tenant
from evariste.auth.deps import make_bearer_dep
from evariste.graph.digest import canonical_version


# --------------------------------------------------------------------------- #
# Pydantic request / response shapes                                          #
# --------------------------------------------------------------------------- #


class ScanResponseMeta(BaseModel):
    tenant_id: str
    version: str
    nodes: int
    edges: int
    uploaded_at: int

    @classmethod
    def of(cls, meta: GraphSnapshotMeta) -> "ScanResponseMeta":
        return cls(**asdict(meta))


class ScanUploadBody(BaseModel):
    """Body of ``POST /v1/scan``. Mirrors :func:`~evariste.scanner.cache.serialize_graph`'s
    output shape — we keep the wire schema loose (``nodes`` / ``edges``
    as lists of arbitrary dicts) because the inner Node / Edge schema
    can evolve and the gateway has no business gatekeeping the
    AST-analyzer's vocabulary."""

    nodes: list[dict[str, Any]] = Field(default_factory=list)
    edges: list[dict[str, Any]] = Field(default_factory=list)
    # The wrapper fields ``format`` / ``ev_version`` are accepted but
    # ignored on the server side (see canonical_version's docstring).
    format: Optional[int] = None
    ev_version: Optional[str] = None
    # Scan-time warnings (wrong scan root), shown by ``brief``; not hashed.
    warnings: list[str] = Field(default_factory=list)
    # React hook calls for ``react_hooks``; not hashed.
    hook_calls: list[list[Any]] = Field(default_factory=list)
    # Scanned file text by path, so hosted ``excerpt`` / ``call_sites``
    # answer without the checkout. Hashed (see ``canonical_version``).
    sources: dict[str, str] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Router factory                                                              #
# --------------------------------------------------------------------------- #


def _record_scan_audit(store: Store, tenant_id: str, computed: str, meta) -> None:
    """Best-effort audit stamp on a successful ingest.  Pulled out so
    the main POST handler is linear: a logging failure must never
    fail the upload for the customer."""
    try:
        store.audit.record(
            tenant_id=tenant_id, event="scan.upload",
            metadata={
                "version": computed[:12],
                "nodes": meta.nodes,
                "edges": meta.edges,
            },
        )
    except Exception:                                                # pragma: no cover
        pass


def _derive_and_store_annotations(
    store: Store, tenant_id: str, computed: str, payload_dict: Dict[str, Any],
    *, stream: Optional[str] = None, prev_version: Optional[str] = None,
) -> None:
    """Petit-poucet (Phase 2) auto-labeling, run once per upload.

    Why do this *here*, not on the WS load path:
      * Detector results are deterministic per (tenant, version), so
        we'd recompute identical labels on every reconnect if we
        went lazy.  Doing it once on upload — paid by the scan
        request, not by the WS handshake — keeps reconnects fast
        and gives ``inspect`` / ``brief`` something to read before
        the agent even opens a WS.
      * Persistence lets agent-written labels (Phase 2 ``annotate``
        tool) coexist on the same table without a separate bootstrap.

    Failures are non-fatal — the user's upload already succeeded; the
    worst case is no detector labels for this snapshot, which the WS
    layer's fallback derivation papers over silently.  We log so a
    real bug doesn't go unnoticed."""
    try:
        from evariste.graph.annotations import derive_annotations
        from evariste.graph.model import Graph
        from evariste.scanner.cache import deserialize_graph
        _g = Graph()
        deserialize_graph(payload_dict, _g)
        anns = derive_annotations(_g)
        if anns:
            store.annotations.put(tenant_id, computed, anns)
        open_ep = store.episodes.latest_open(tenant_id, stream)
        base_ver = (open_ep.start_snapshot if open_ep and open_ep.start_snapshot else prev_version)
        if open_ep is not None and base_ver and base_ver != computed:
            old_g = store.snapshots.load_graph(tenant_id, base_ver)
            if old_g is not None:
                from evariste.agent.episodes import close_open_episode
                close_open_episode(
                    old_g, _g,
                    tenant_id=tenant_id, stream=stream,
                    new_version=computed, store=store,
                )
    except Exception as e:                                           # pragma: no cover
        import logging
        logging.getLogger(__name__).warning(
            "annotation derivation failed on POST /v1/scan "
            "for tenant=%s version=%s: %r",
            tenant_id, computed, e,
        )


def _register_scan_routes(
    router: APIRouter, store: Store, cache: GraphCache, bearer_dep
) -> None:
    """Attach the three ``/v1/scan*`` endpoints to ``router``.

    Lifted out of ``make_router`` so Évariste's complexity detector
    sees three separate small handlers instead of one 126-line factory
    (the previous shape scored cx=26.2)."""

    @router.head("/scan", status_code=200)
    async def _head_scan(
        version: str,
        tenant: Tenant = Depends(bearer_dep),
    ) -> Response:
        # Empty body either way — this is a HEAD, the status code IS
        # the answer. 200 = present, 404 = absent. The HTTP spec
        # forbids a body on HEAD responses, so we use ``Response()``
        # with no content rather than ``JSONResponse(...)``.
        if store.snapshots.exists(tenant.id, version):
            return Response(status_code=200)
        return Response(status_code=404)

    @router.post("/scan", status_code=201)
    async def _post_scan(
        body: ScanUploadBody,
        request: Request,                                            # noqa: ARG001
        tenant: Tenant = Depends(bearer_dep),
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
            already_had = store.snapshots.exists(tenant.id, computed)
            prev_meta = store.snapshots.latest(tenant.id, stream=stream, legacy_fallback=False)
            meta = store.snapshots.put(tenant.id, computed, payload_dict, stream=stream)
            _record_scan_audit(store, tenant.id, computed, meta)
            cache.evict(tenant.id, computed)
            if not already_had:
                _derive_and_store_annotations(
                    store, tenant.id, computed, payload_dict,
                    stream=stream,
                    prev_version=prev_meta.version if prev_meta else None,
                )
            return computed, stream, meta

        import asyncio
        computed, stream, meta = await asyncio.to_thread(_ingest)
        notify_snapshot(
            tenant.id, computed,
            nodes=meta.nodes, edges=meta.edges, stream=stream,
        )
        return JSONResponse(
            status_code=201,
            content=ScanResponseMeta.of(meta).model_dump(),
        )

    @router.get("/scan/latest", status_code=200)
    async def _latest_scan(
        tenant: Tenant = Depends(bearer_dep),
    ) -> JSONResponse:
        meta = store.snapshots.latest(tenant.id)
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


def _register_link_routes(router: APIRouter, store: Store, bearer_dep) -> None:
    """``evariste link``: list projects, and merge a linked checkout's
    upload into its project (see :mod:`.live_link`)."""
    from fastapi.concurrency import run_in_threadpool

    from evariste.services.live_link import merge_repo_upload, publish_edit

    @router.get("/projects", response_model=LinkedProjectList)
    async def _linkable_projects(tenant: Tenant = Depends(bearer_dep)) -> LinkedProjectList:
        return LinkedProjectList(projects=[
            LinkedProject(id=p["id"], name=p["name"],
                          repos=[r.name for r in store.repos.list_for_project(tenant.id, p["id"])])
            for p in store.projects.list(tenant.id)
        ])

    @router.post("/projects/{project_id}/sync", response_model=ProjectSyncResponse)
    async def _sync_project(
        project_id: str,
        body: ProjectSyncBody,
        tenant: Tenant = Depends(bearer_dep),
    ) -> ProjectSyncResponse:
        if store.projects.get(tenant.id, project_id) is None:
            raise HTTPException(status_code=403, detail="not_your_project")
        try:
            result = await run_in_threadpool(
                merge_repo_upload, store, tenant.id, project_id, body.version, body.repo)
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        if result is None:
            raise HTTPException(status_code=404, detail="upload_first")
        if result.changed:
            publish_edit(tenant.id, project_id, result,
                         who=body.who, repo=body.repo, branch=body.branch)
        return ProjectSyncResponse(
            version=result.version, nodes=result.nodes, edges=result.edges,
            changed=len(result.changed), files=result.files[:20],
        )


def make_router(store: Store, cache: GraphCache) -> APIRouter:
    """Build the ``/v1/scan`` router wired to a specific store + cache.

    Returning a fresh router per (store, cache) pair instead of a
    module-level singleton is what lets tests run in parallel without
    stomping each other's DB or cache state. Production wiring calls
    this exactly once at server startup with the production singletons.
    """
    router = APIRouter(prefix="/v1", tags=["scan"])
    bearer_dep = make_bearer_dep(store)
    _register_scan_routes(router, store, cache, bearer_dep)
    _register_link_routes(router, store, bearer_dep)
    return router
