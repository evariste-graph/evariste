"""Stale MCP version pins fall through to the latest snapshot."""
from __future__ import annotations

from evariste.graph.annotations import Annotation
from evariste.graph.model import Graph, Node
from evariste.services.graph_cache import GraphCache
from evariste.services.graph_load import load_tenant_graph, load_tenant_memory
from evariste.repositories import Store


def _graph(label: str) -> dict:
    g = Graph()
    g.add_node(Node(id=f"mod.{label}", label=label, kind="module"))
    return g.to_dict()


def test_missing_pin_uses_latest(tmp_path) -> None:
    store = Store(tmp_path / "t.db")
    tenant, _key = store.tenants.create()
    store.snapshots.put(tenant.id, "aaa", _graph("old"))
    old = store.snapshots.meta(tenant.id, "aaa")
    store.snapshots.set_uploaded_at(tenant.id, "aaa", old.uploaded_at - 10)
    store.snapshots.put(tenant.id, "bbb", _graph("new"))
    cache = GraphCache()
    graph, version = load_tenant_graph(store, cache, tenant.id, "gone")
    assert version == "bbb"
    assert "mod.new" in graph.nodes


def test_live_pin_is_honoured(tmp_path) -> None:
    store = Store(tmp_path / "t.db")
    tenant, _key = store.tenants.create()
    store.snapshots.put(tenant.id, "aaa", _graph("old"))
    store.snapshots.put(tenant.id, "bbb", _graph("new"))
    cache = GraphCache()
    graph, version = load_tenant_graph(store, cache, tenant.id, "aaa")
    assert version == "aaa"
    assert "mod.old" in graph.nodes


def test_load_tenant_memory_merges_store_and_stamps(tmp_path) -> None:
    store = Store(tmp_path / "t.db")
    tenant, _key = store.tenants.create()
    g = Graph()
    g.add_node(Node(
        id="app.ping", label="ping", kind="endpoint", route="GET /ping",
    ))
    store.snapshots.put(tenant.id, "v1", g.to_dict())
    store.annotations.put(tenant.id, "v1", [
        Annotation(node_id="app.ping", label="http_gate", source="detector"),
    ])
    cache = GraphCache()
    graph, version, anns = load_tenant_memory(
        store, cache, tenant.id, "v1",
        extra_stamps=[
            Annotation(node_id="app.ping", label="verified", source="agent"),
        ],
    )
    assert version == "v1"
    assert "app.ping" in graph.nodes
    labels = {(a.node_id, a.label) for a in anns}
    assert ("app.ping", "http_gate") in labels
    assert ("app.ping", "verified") in labels


def test_no_snapshots_raises(tmp_path) -> None:
    store = Store(tmp_path / "t.db")
    tenant, _key = store.tenants.create()
    cache = GraphCache()
    try:
        load_tenant_graph(store, cache, tenant.id, None)
    except FileNotFoundError:
        return
    raise AssertionError("expected FileNotFoundError")
