"""Read-only views of a project's graph: graph, node, audit, architecture, knowledge, flags."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException

from evariste.api.deps import _get_store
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

router = APIRouter(prefix="/user", tags=["user"])


@router.get("/projects/{project_id}/flags", response_model=List[FlagRead])
def project_flags(
    project_id: str,
    limit: int = 50,
    store: Store = Depends(_get_store),
) -> List[FlagRead]:
    """Graph gaps agents flagged while working on this project."""
    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    rows = store.flags.list(
        stream=project_stream(project_id), limit=max(1, min(limit, 200)))
    return [FlagRead(**{k: v for k, v in r.to_dict().items()
                        if k in FlagRead.model_fields}) for r in rows]


_AUDIT_CACHE: Dict[Tuple[str, str, str, str], dict] = {}


@router.get("/projects/{project_id}/audit", response_model=AuditReport)
def project_audit(
    project_id: str,
    template: str = "orm_api_db_front",
    scope: Optional[str] = None,
    store: Store = Depends(_get_store),
) -> AuditReport:
    """Run an audit template over this project's latest graph."""
    from evariste.analysis import stack_audit
    from evariste.services.project_graph import project_snapshot_version

    fast_ver = project_snapshot_version(store, project_id)
    if fast_ver is not None:
        cached = _AUDIT_CACHE.get((project_id, fast_ver, template, scope or ""))
        if cached is not None:
            return AuditReport(version=fast_ver, **cached)
    project = store.projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    from evariste.services.example_project import resolve_view

    example = resolve_view(project)
    if example is not None:
        graph, _tags, version = example
    else:
        repo_tags = {r.name for r in store.repos.list_for_project(project_id)}
        meta = project_snapshot(store, project_id, repo_tags)
        if meta is None:
            return AuditReport(template=template)
        graph, version = store.snapshots.load_graph(meta.version), meta.version
        if graph is None:
            return AuditReport(template=template, version=version)
    try:
        report = stack_audit.run(graph, template, scope=scope or None)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    if version:
        if len(_AUDIT_CACHE) > 64:
            _AUDIT_CACHE.clear()
        _AUDIT_CACHE[(project_id, version, template, scope or "")] = report
    return AuditReport(version=version, **report)


_ARCH_CACHE: Dict[Tuple[str, str], dict] = {}


@router.get("/projects/{project_id}/architecture", response_model=ArchitectureView)
def project_architecture(
    project_id: str,
    store: Store = Depends(_get_store),
) -> ArchitectureView:
    """Layered map: UI, client, API, services, integrations, data."""
    from evariste.analysis import architecture
    from evariste.services.project_graph import project_snapshot_version

    fast_ver = project_snapshot_version(store, project_id)
    if fast_ver is not None:
        cached = _ARCH_CACHE.get((project_id, fast_ver))
        if cached is not None:
            return ArchitectureView(version=fast_ver, **cached)
    graph, tags, version, anns = graph_with_memory(store, project_id)
    if graph is None:
        return ArchitectureView(version=version)
    key = (project_id, version or f"{len(graph.nodes)}:{len(graph.edges)}")
    view = _ARCH_CACHE.get(key)
    if view is None:
        view = architecture.build_architecture(graph, anns, repo_tags=tags or None)
        if len(_ARCH_CACHE) > 64:
            _ARCH_CACHE.clear()
        _ARCH_CACHE[key] = view
    return ArchitectureView(version=version, **view)


_KG_CACHE: Dict[Tuple[str, str], dict] = {}


@router.get("/projects/{project_id}/knowledge", response_model=KnowledgeGraphView)
def project_knowledge(
    project_id: str,
    store: Store = Depends(_get_store),
) -> KnowledgeGraphView:
    """Conceptual Knowledge Graph layered over AST-addressed Code Graph nodes."""
    from evariste.graph.knowledge import build_knowledge_graph
    from evariste.services.project_graph import project_snapshot_version

    fast_ver = project_snapshot_version(store, project_id)
    if fast_ver is not None:
        cached = _KG_CACHE.get((project_id, fast_ver))
        if cached is not None:
            return KnowledgeGraphView(version=fast_ver, **cached)
    graph, tags, version, anns = graph_with_memory(store, project_id)
    if graph is None:
        return KnowledgeGraphView(version=version)
    key = (project_id, version or f"{len(graph.nodes)}:{len(graph.edges)}")
    view = _KG_CACHE.get(key)
    if view is None:
        ep_rows: List[Tuple[str, List[str], Optional[str]]] = []
        try:
            stream = project_stream(project_id)
            for ep in store.episodes.list_closed(stream=stream, limit=30):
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
    store: Store = Depends(_get_store),
) -> NodeDetail:
    """One symbol: memory, links, tables touched and blast radius."""
    from evariste.analysis import architecture

    graph, _tags, _version, anns = graph_with_memory(store, project_id)
    if graph is None:
        raise HTTPException(status_code=404, detail="no graph yet")
    try:
        return NodeDetail(**architecture.node_detail(graph, id, anns))
    except KeyError:
        raise HTTPException(status_code=404, detail="node not found") from None


@router.get("/projects/{project_id}/graph", response_model=ProjectGraph)
def project_graph(
    project_id: str,
    store: Store = Depends(_get_store),
) -> ProjectGraph:
    """Return the latest workspace graph, filtered to repos in this project."""
    project = store.projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    repos = store.repos.list_for_project(project_id)
    repo_tags = {r.name for r in repos}

    from evariste.services.example_project import resolve_view
    example = resolve_view(project)
    if example is not None:
        graph, tags, version = example
        return filter_and_shape(
            graph, tags, snapshot_version=version,
            annotations=memory_for_view(graph, stored=None, stamps_root=example_stamp_root()),
        )

    meta = project_snapshot(store, project_id, repo_tags)
    if meta is None and any(r.provider == "local" for r in repos):
        from evariste.services.scanning import rescan_project
        rescan_project(project_id=project_id, store=store)
        meta = project_snapshot(store, project_id, repo_tags)
    if meta is None:
        return ProjectGraph(version=None, repos=sorted(repo_tags))

    graph = store.snapshots.load_graph(meta.version)
    if graph is None:
        return ProjectGraph(version=meta.version, repos=sorted(repo_tags))

    stored = store.annotations.list(meta.version)
    return filter_and_shape(
        graph, repo_tags, snapshot_version=meta.version,
        annotations=memory_for_view(graph, stored=stored),
    )
