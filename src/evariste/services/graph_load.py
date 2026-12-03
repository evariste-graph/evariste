"""Load a tenant graph, preferring a pinned version then the latest.

MCP used to close the socket with ``snapshot_missing`` when the
client still carried an old ``?version=``. A chat edit uploads a
new snapshot; the open Cursor connection kept answering from the
dead hash. This helper is the handshake and the hot-swap path:

* asked version still in the store → use it
* asked version gone (or never sent) → latest snapshot
* no snapshots at all → ``FileNotFoundError``
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterable, Iterator, List, Optional, Tuple

if TYPE_CHECKING:
    from evariste.graph.annotations import Annotation
    from evariste.graph.model import Graph
    from evariste.repositories import Store
    from evariste.services.graph_cache import GraphCache


@contextmanager
def bind_graph_memory(
    graph: "Graph",
    annotations: Optional[Iterable["Annotation"]] = None,
    edge_annotations: Optional[Iterable[Any]] = None,
) -> Iterator[None]:
    """Make ``graph`` and its labels what every tool handler reads in this task.

    ``annotations`` is the merged node memory (see :func:`load_tenant_memory`);
    ``None`` leaves the node labels unbound. All bindings are reset on exit, so
    one tenant's graph never leaks into the next request on the same worker.
    """
    from evariste.graph.annotations import (
        index_by_node,
        index_edge_annotations_by_endpoint,
    )
    from evariste.graph.model import reset_active_graph, set_active_graph
    from evariste.scanner.engine import (
        reset_active_annotations,
        reset_active_edge_annotations,
        set_active_annotations,
        set_active_edge_annotations,
    )

    resets = [(reset_active_graph, set_active_graph(graph))]
    try:
        if annotations is not None:
            resets.append((reset_active_annotations,
                           set_active_annotations(index_by_node(list(annotations)))))
        if edge_annotations is not None:
            resets.append((reset_active_edge_annotations, set_active_edge_annotations(
                index_edge_annotations_by_endpoint(list(edge_annotations)))))
        yield
    finally:
        for reset, token in reversed(resets):
            reset(token)


def load_tenant_graph(
    store: "Store",
    cache: "GraphCache",
    tenant_id: str,
    requested_version: Optional[str],
) -> Tuple["Graph", str]:
    """Return ``(graph, version)``.

    The asked hash is a hint. After a dashboard edit the latest
    row is the live picture, and a stale pin must not win.
    """
    if requested_version:
        hit = _from_cache_or_store(store, cache, tenant_id, requested_version)
        if hit is not None:
            return hit, requested_version
    meta = store.snapshots.latest(tenant_id)
    if meta is None:
        raise FileNotFoundError(f"no snapshot uploaded for tenant {tenant_id}")
    hit = _from_cache_or_store(store, cache, tenant_id, meta.version)
    if hit is None:
        raise FileNotFoundError(f"snapshot {meta.version} not found")
    return hit, meta.version


def _from_cache_or_store(
    store: "Store",
    cache: "GraphCache",
    tenant_id: str,
    version: str,
) -> Optional["Graph"]:
    cached = cache.get(tenant_id, version)
    if cached is not None:
        return cached
    graph = store.snapshots.load_graph(tenant_id, version)
    if graph is None:
        return None
    cache.put(tenant_id, version, graph)
    return graph


def load_tenant_memory(
    store: "Store",
    cache: "GraphCache",
    tenant_id: str,
    requested_version: Optional[str],
    extra_stamps: Optional[Iterable["Annotation"]] = None,
) -> Tuple["Graph", str, List["Annotation"]]:
    """Same handshake as :func:`load_tenant_graph`, plus the label index.

    Detector tags (``http_gate``, …) always run. Store rows and
    local ``.evariste/memory.json`` stamps overlay them. Ask / MCP /
    ``GET /graph`` should all go through this so the pixels, the
    prompt, and the tools see one memory.
    """
    from evariste.graph.annotations import merge_annotations

    graph, version = load_tenant_graph(store, cache, tenant_id, requested_version)
    stored = store.annotations.list(tenant_id, version)
    return graph, version, merge_annotations(graph, stored, extra_stamps)
