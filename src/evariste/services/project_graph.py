"""A project's slice of the tenant graph, with its labels, shaped for the dashboard."""

from __future__ import annotations

import logging
from typing import Any, Iterable, List, Optional

from evariste.repositories import Store
from evariste.schemas.graph_view import GraphEdge, GraphNode, ProjectGraph
from evariste.services.activity import project_stream
from evariste.services.errors import NotFound

log = logging.getLogger(__name__)


def graph_with_memory(store: Store, tenant_id: str, project_id: str):
    """``(graph, repo_tags, version, annotations)`` for this project, or
    ``(None, tags, version, [])`` before the first scan."""
    project = store.projects.get(tenant_id, project_id)
    if project is None:
        raise NotFound("project not found")
    from evariste.services.example_project import resolve_view

    example = resolve_view(project)
    if example is not None:
        graph, tags, version = example
        anns = memory_for_view(graph, stored=None, stamps_root=example_stamp_root())
        return graph, set(tags), version, anns
    repos = store.repos.list_for_project(tenant_id, project_id)
    tags = {r.name for r in repos}
    meta = project_snapshot(store, tenant_id, project_id, tags)
    if meta is None and any(r.provider == "local" for r in repos):
        from evariste.services.scanning import rescan_project
        rescan_project(tenant_id=tenant_id, project_id=project_id, store=store)
        meta = project_snapshot(store, tenant_id, project_id, tags)
    if meta is None:
        return None, tags, None, []
    graph = store.snapshots.load_graph(tenant_id, meta.version)
    if graph is None:
        return None, tags, meta.version, []
    stored = store.annotations.list(tenant_id, meta.version)
    return graph, tags, meta.version, memory_for_view(graph, stored=stored)


def project_snapshot_version(store: Store, tenant_id: str, project_id: str) -> Optional[str]:
    """Snapshot version string for ``project_id`` without deserializing the
    graph or deriving annotations when the project stream already exists."""
    project = store.projects.get(tenant_id, project_id)
    if project is None:
        raise NotFound("project not found")
    from evariste.services.example_project import resolve_view

    example = resolve_view(project)
    if example is not None:
        return example[2]
    tags = {r.name for r in store.repos.list_for_project(tenant_id, project_id)}
    meta = project_snapshot(store, tenant_id, project_id, tags)
    return meta.version if meta is not None else None




# How many nodes/edges we'll ship to the frontend in one payload.
# Beyond this, we drop ``kind=call`` edges first (the chattiest
# kind), then ``kind=contains`` nested-descendant edges, keeping
# cross-repo + ``calls_http`` + ``endpoint`` nodes intact. The cap
# protects the browser: react-flow's layout algorithm cost is
# roughly quadratic in node count, so a 5k-node project would hang
# a tab for a few seconds otherwise.
_MAX_NODES = 1500
_MAX_EDGES = 3000


def example_stamp_root():
    """Repo root that may hold ``.evariste/memory.json`` for the example scan."""
    from evariste.services.example_project import example_root
    return example_root()


def memory_for_view(
    graph: Any,
    *,
    stored: Optional[Iterable[Any]] = None,
    stamps_root: Any = None,
) -> List[Any]:
    """Detector labels + store rows + local verified stamps.

    Same mix MCP ``brief`` already binds. The graph page used to
    ship nodes with no labels, so the canvas could not show the
    memory the tools were already ranking on.
    """
    from evariste.agent.recall import load_local_stamps
    from evariste.graph.annotations import merge_annotations

    stamps = load_local_stamps(stamps_root) if stamps_root is not None else []
    return merge_annotations(graph, stored, stamps)


def project_snapshot(store: Store, tenant_id: str, project_id: str, repo_tags: set):
    """This project's graph: its own dashboard scans first, else the
    newest upload (any stream) that holds one of its repos. Never the
    account's latest upload of an unrelated workspace."""
    meta = store.snapshots.latest(
        tenant_id, stream=project_stream(project_id), legacy_fallback=False)
    if meta is not None:
        return meta
    if not repo_tags:
        return store.snapshots.latest(tenant_id)
    for meta in store.snapshots.recent(tenant_id, limit=10):
        graph = store.snapshots.load_graph(tenant_id, meta.version)
        if graph is not None and any(
                node.repo in repo_tags for node in graph.nodes.values()):
            return meta
    return None


def filter_and_shape(
    graph: Any,  # evariste.graph.model.Graph — not imported at module level
    repo_tags: set,
    *,
    snapshot_version: Optional[str] = None,
    annotations: Optional[Iterable[Any]] = None,
) -> ProjectGraph:
    """Project an in-memory :class:`Graph` down to the wire shape.

    Factored out so :func:`project_graph` and :func:`ask_project`
    share the same filtering pass (consistent context between the
    pixels and the prompt).
    """
    from evariste.graph.annotations import count_by_label, index_by_node

    ann_list = list(annotations or [])
    by_node = index_by_node(ann_list)
    bookmark_counts = count_by_label(ann_list)
    verified_count = int(bookmark_counts.get("verified") or 0)
    # First pass: pick the keeper nodes. A node is kept if either
    # (a) its ``repo`` tag is in the project set, OR (b) the
    # project set is empty — meaning "project with no repos
    # attached yet, show everything so the user can see what they
    # have before they attach".
    show_all = not repo_tags
    kept_ids: set = set()
    kept_nodes: List[GraphNode] = []
    seen_repos: set = set()
    endpoint_count = 0
    for node in graph.nodes.values():
        tag = node.repo
        if not show_all and tag not in repo_tags:
            continue
        kept_ids.add(node.id)
        if node.kind == "endpoint":
            endpoint_count += 1
        if tag:
            seen_repos.add(tag)
        kept_nodes.append(GraphNode(
            id=node.id,
            label=node.label,
            kind=node.kind,
            repo=node.repo,
            file=node.file,
            line=node.line,
            route=node.route,
            parent=node.parent,
            labels=sorted({a.label for a in by_node.get(node.id, [])}),
        ))

    # Node cap — keep what the map draws first. The symbol board is
    # built from ``calls_http`` pairs, so a frontend function that
    # fetches a route must survive the cut, or every link dies with
    # it. Then the pair's owners and direct callers, then endpoints,
    # modules, classes, other functions, globals.
    if len(kept_nodes) > _MAX_NODES:
        linked: set = set()
        for edge in graph.edges:
            if (edge.kind == "calls_http"
                    and edge.source in kept_ids and edge.target in kept_ids):
                linked.update((edge.source, edge.target))
        near: set = set()
        for nid in linked:
            parent = graph.nodes[nid].parent
            if parent in kept_ids:
                near.add(parent)
        for edge in graph.edges:
            if edge.kind == "call" and edge.target in linked and edge.source in kept_ids:
                near.add(edge.source)
        priority = {"endpoint": 2, "module": 3, "class": 4,
                    "function": 5, "global": 6}

        def _rank(n: GraphNode) -> int:
            if n.id in linked:
                return 0
            if n.id in near:
                return 1
            return priority.get(n.kind, 7)

        kept_nodes.sort(key=_rank)
        kept_nodes = kept_nodes[:_MAX_NODES]
        kept_ids = {n.id for n in kept_nodes}

    # Second pass: edges where both endpoints survived.
    kept_edges: List[GraphEdge] = []
    cross_repo = 0
    for edge in graph.edges:
        if edge.source not in kept_ids or edge.target not in kept_ids:
            continue
        src_node = graph.nodes.get(edge.source)
        dst_node = graph.nodes.get(edge.target)
        is_cross = bool(
            src_node and dst_node
            and src_node.repo and dst_node.repo
            and src_node.repo != dst_node.repo
        )
        if is_cross:
            cross_repo += 1
        kept_edges.append(GraphEdge(
            source=edge.source,
            target=edge.target,
            kind=edge.kind,
            cross_repo=is_cross,
        ))

    # Edge cap — drop ``call`` first (chattiest), then ``contains``.
    if len(kept_edges) > _MAX_EDGES:
        edge_priority = {"calls_http": 0, "call": 2, "reads": 3,
                         "writes": 3, "contains": 4}
        kept_edges.sort(key=lambda e: edge_priority.get(e.kind, 5))
        kept_edges = kept_edges[:_MAX_EDGES]

    return ProjectGraph(
        version=snapshot_version,
        repos=sorted(seen_repos),
        nodes=kept_nodes,
        edges=kept_edges,
        endpoint_count=endpoint_count,
        cross_repo_edge_count=cross_repo,
        bookmark_counts=bookmark_counts,
        verified_count=verified_count,
    )
