"""Read-only views of a project's graph: graph, node, audit, architecture, flags."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
)

from evariste.api.deps import _get_store, _user_dep
from evariste.auth.tenancy import (
    Tenant,
)
from evariste.repositories import Store
from evariste.schemas.graph_view import (
    ArchitectureView,
    AuditReport,
    FlagRead,
    KnowledgeGraphView,
    NodeDetail,
    ProjectGraph,
)
from evariste.services.activity import project_stream
from evariste.services.project_graph import (
    example_stamp_root,
    filter_and_shape,
    graph_with_memory,
    memory_for_view,
    project_snapshot,
)

log = logging.getLogger(__name__)

# Module-level router — see sibling modules for the rationale.
router = APIRouter(prefix="/user", tags=["user"])


@router.get("/projects/{project_id}/flags", response_model=List[FlagRead])
def project_flags(
    project_id: str,
    limit: int = 50,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> List[FlagRead]:
    """Graph gaps agents flagged while working on this project."""
    tenant, _ = auth
    if store.projects.get(tenant.id, project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    rows = store.flags.list(
        tenant.id, stream=project_stream(project_id), limit=max(1, min(limit, 200)))
    return [FlagRead(**{k: v for k, v in r.to_dict().items()
                        if k in FlagRead.model_fields}) for r in rows]


_AUDIT_CACHE: Dict[Tuple[str, str, str, str, str], dict] = {}


@router.get("/projects/{project_id}/audit", response_model=AuditReport)
def project_audit(
    project_id: str,
    template: str = "orm_api_db_front",
    scope: Optional[str] = None,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> AuditReport:
    """Run an audit template over this project's latest graph."""
    from evariste.analysis import stack_audit
    from evariste.services.project_graph import project_snapshot_version

    tenant, _ = auth
    fast_ver = project_snapshot_version(store, tenant.id, project_id)
    if fast_ver is not None:
        cached = _AUDIT_CACHE.get((tenant.id, project_id, fast_ver, template, scope or ""))
        if cached is not None:
            return AuditReport(version=fast_ver, **cached)
    project = store.projects.get(tenant.id, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    from evariste.services.example_project import resolve_view

    example = resolve_view(project)
    if example is not None:
        graph, _tags, version = example
    else:
        repo_tags = {r.name for r in store.repos.list_for_project(tenant.id, project_id)}
        meta = project_snapshot(store, tenant.id, project_id, repo_tags)
        if meta is None:
            return AuditReport(template=template)
        graph, version = store.snapshots.load_graph(tenant.id, meta.version), meta.version
        if graph is None:
            return AuditReport(template=template, version=version)
    try:
        report = stack_audit.run(graph, template, scope=scope or None)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    if version:
        if len(_AUDIT_CACHE) > 64:
            _AUDIT_CACHE.clear()
        _AUDIT_CACHE[(tenant.id, project_id, version, template, scope or "")] = report
    return AuditReport(version=version, **report)


_ARCH_CACHE: Dict[Tuple[str, str, str], dict] = {}


@router.get("/projects/{project_id}/architecture", response_model=ArchitectureView)
def project_architecture(
    project_id: str,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> ArchitectureView:
    """Layered map: UI, client, API, services, integrations, data."""
    from evariste.analysis import architecture
    from evariste.services.project_graph import project_snapshot_version

    tenant, _ = auth
    fast_ver = project_snapshot_version(store, tenant.id, project_id)
    if fast_ver is not None:
        cached = _ARCH_CACHE.get((tenant.id, project_id, fast_ver))
        if cached is not None:
            return ArchitectureView(version=fast_ver, **cached)
    graph, tags, version, anns = graph_with_memory(store, tenant.id, project_id)
    if graph is None:
        return ArchitectureView(version=version)
    key = (tenant.id, project_id, version or f"{len(graph.nodes)}:{len(graph.edges)}")
    view = _ARCH_CACHE.get(key)
    if view is None:
        view = architecture.build_architecture(graph, anns, repo_tags=tags or None)
        if len(_ARCH_CACHE) > 64:
            _ARCH_CACHE.clear()
        _ARCH_CACHE[key] = view
    return ArchitectureView(version=version, **view)


_KG_CACHE: Dict[Tuple[str, str, str], dict] = {}


@router.get("/projects/{project_id}/knowledge", response_model=KnowledgeGraphView)
def project_knowledge(
    project_id: str,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> KnowledgeGraphView:
    """Conceptual Knowledge Graph layered over AST-addressed Code Graph nodes."""
    from evariste.graph.knowledge import build_knowledge_graph
    from evariste.services.project_graph import project_snapshot_version

    tenant, _ = auth
    fast_ver = project_snapshot_version(store, tenant.id, project_id)
    if fast_ver is not None:
        cached = _KG_CACHE.get((tenant.id, project_id, fast_ver))
        if cached is not None:
            return KnowledgeGraphView(version=fast_ver, **cached)
    graph, tags, version, anns = graph_with_memory(store, tenant.id, project_id)
    if graph is None:
        return KnowledgeGraphView(version=version)
    key = (tenant.id, project_id, version or f"{len(graph.nodes)}:{len(graph.edges)}")
    view = _KG_CACHE.get(key)
    if view is None:
        ep_rows: List[Tuple[str, List[str], Optional[str]]] = []
        try:
            stream = project_stream(project_id)
            for ep in store.episodes.list_closed(tenant.id, stream=stream, limit=30):
                if ep.changed_nodes:
                    ep_rows.append((ep.query, list(ep.changed_nodes), ep.motif))
        except Exception:
            pass
        kg = build_knowledge_graph(
            graph,
            annotations=anns,
            episodes=ep_rows or None,
            repo_tags=tags or None,
        )
        view = kg.to_view_dict(graph)
        if len(_KG_CACHE) > 64:
            _KG_CACHE.clear()
        _KG_CACHE[key] = view
    return KnowledgeGraphView(version=version, **view)


@router.get("/projects/{project_id}/node", response_model=NodeDetail)
def project_node(
    project_id: str,
    id: str,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> NodeDetail:
    """One symbol: memory, links, tables touched and blast radius."""
    from evariste.analysis import architecture

    tenant, _ = auth
    graph, _tags, _version, anns = graph_with_memory(store, tenant.id, project_id)
    if graph is None:
        raise HTTPException(status_code=404, detail="no graph yet")
    try:
        return NodeDetail(**architecture.node_detail(graph, id, anns))
    except KeyError:
        raise HTTPException(status_code=404, detail="node not found") from None


@router.get("/projects/{project_id}/graph", response_model=ProjectGraph)
def project_graph(
    project_id: str,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> ProjectGraph:
    """Return the latest tenant graph, filtered to repos in this project.

    Resolution:

    1. Validate the project belongs to the caller's tenant (404
       otherwise).
    2. Fetch the attached repos — their ``name`` field is the
       workspace-scan ``repo=...`` tag.
    3. Load the latest snapshot (``store.snapshots.latest`` → version
       → ``store.snapshots.load_graph``). If there's no snapshot yet, return
       an empty graph with ``version=None`` so the frontend can
       render "run ``evariste agent`` to populate this".
    4. Filter: keep nodes whose ``repo`` tag is in the project set
       (OR whose ``repo`` is None AND the project set is {None} —
       i.e. a single-repo scan with no namespacing).
    5. Keep edges whose endpoints survived the node filter.
    """
    tenant, _ = auth
    project = store.projects.get(tenant.id, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    repos = store.repos.list_for_project(tenant.id, project_id)
    repo_tags = {r.name for r in repos}

    # The built-in Évariste project is not a GitHub clone. Its graph
    # lives in the on-disk example cache, tagged evariste-backend /
    # evariste-frontend, so it still draws when this tenant has
    # never connected a provider.
    from evariste.services.example_project import resolve_view
    example = resolve_view(project)
    if example is not None:
        graph, tags, version = example
        return filter_and_shape(
            graph, tags, snapshot_version=version,
            annotations=memory_for_view(graph, stored=None, stamps_root=example_stamp_root()),
        )

    meta = project_snapshot(store, tenant.id, project_id, repo_tags)
    if meta is None and any(r.provider == "local" for r in repos):
        from evariste.services.scanning import rescan_project
        rescan_project(tenant_id=tenant.id, project_id=project_id, store=store)
        meta = project_snapshot(store, tenant.id, project_id, repo_tags)
    if meta is None:
        return ProjectGraph(version=None, repos=sorted(repo_tags))

    graph = store.snapshots.load_graph(tenant.id, meta.version)
    if graph is None:
        # Snapshot meta exists but payload fetch failed — treat as
        # "no graph yet" from the frontend's POV; the audit log
        # will tell us why on the backend.
        return ProjectGraph(version=meta.version, repos=sorted(repo_tags))

    stored = store.annotations.list(tenant.id, meta.version)
    # Build the filtered view.  ``filter_and_shape`` is factored
    # out so the LLM Q&A path can reuse the same pruning logic for
    # the context block it feeds to the model.
    return filter_and_shape(
        graph, repo_tags, snapshot_version=meta.version,
        annotations=memory_for_view(graph, stored=stored),
    )
