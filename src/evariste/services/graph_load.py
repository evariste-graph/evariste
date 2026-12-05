"""Load a workspace graph, preferring a pinned version then the latest."""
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
    """Make ``graph`` and its labels what every tool handler reads in this task."""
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


def load_graph(
    store: "Store",
    cache: "GraphCache",
    requested_version: Optional[str],
) -> Tuple["Graph", str]:
    """Return ``(graph, version)``."""
    if requested_version:
        hit = _from_cache_or_store(store, cache, requested_version)
        if hit is not None:
            return hit, requested_version
    meta = store.snapshots.latest()
    if meta is None:
        raise FileNotFoundError("no snapshot uploaded yet")
    hit = _from_cache_or_store(store, cache, meta.version)
    if hit is None:
        raise FileNotFoundError(f"snapshot {meta.version} not found")
    return hit, meta.version


def _from_cache_or_store(
    store: "Store",
    cache: "GraphCache",
    version: str,
) -> Optional["Graph"]:
    cached = cache.get(version)
    if cached is not None:
        return cached
    graph = store.snapshots.load_graph(version)
    if graph is None:
        return None
    cache.put(version, graph)
    return graph


def load_memory(
    store: "Store",
    cache: "GraphCache",
    requested_version: Optional[str],
    extra_stamps: Optional[Iterable["Annotation"]] = None,
) -> Tuple["Graph", str, List["Annotation"]]:
    """Same handshake as :func:`load_graph`, plus the merged label index."""
    from evariste.graph.annotations import merge_annotations

    graph, version = load_graph(store, cache, requested_version)
    stored = store.annotations.list(version)
    return graph, version, merge_annotations(graph, stored, extra_stamps)
