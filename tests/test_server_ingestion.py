"""Tests for :mod:`evariste.api.routers.ingestion`.

The router is exercised through ``fastapi.testclient.TestClient`` —
zero network, zero ports, every assertion is an in-process function
call. Each test brings up its own ``Store`` + ``GraphCache`` so they
can run in any order / in parallel.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from evariste.services.graph_cache import GraphCache
from evariste.api.routers.ingestion import make_router
from evariste.graph.digest import canonical_version
from evariste.repositories import Store


# --------------------------------------------------------------------------- #
# Fixtures                                                                    #
# --------------------------------------------------------------------------- #


@pytest.fixture
def env(tmp_path: Path):
    """Throwaway store + cache + FastAPI app pre-mounted with the
    ingestion router. Returns a small bag of handles so tests can
    drive auth (need raw_key), introspection (store, cache), and
    the wire (client) without redundant boilerplate."""
    store = Store(db_path=tmp_path / "tenants.db")
    cache = GraphCache(max_entries=8)
    app = FastAPI()
    app.include_router(make_router(store, cache))
    client = TestClient(app)
    return type("Env", (), {
        "store": store, "cache": cache,
        "app": app, "client": client,
    })()


def _payload() -> dict:
    """Minimal valid graph payload — same shape as
    ``_serialize_graph(graph)`` produces. Fields restricted to those
    the live ``Node`` dataclass accepts so a roundtrip through
    ``Store.load_graph`` doesn't raise on unknown kwargs."""
    return {
        "nodes": [
            {"id": "m.foo", "label": "foo", "kind": "function",
             "file": "m.py", "line": 1, "end_line": 5},
        ],
        "edges": [],
    }


# --------------------------------------------------------------------------- #
# Canonical version                                                            #
# --------------------------------------------------------------------------- #


def test_canonical_version_is_deterministic() -> None:
    p1 = _payload()
    p2 = _payload()
    assert canonical_version(p1) == canonical_version(p2)


def test_canonical_version_ignores_wrapper_metadata() -> None:
    # ``format`` and ``ev_version`` change across releases; if those
    # leaked into the hash, every server upgrade would invalidate
    # every tenant's cache. Pin the contract.
    p1 = {"nodes": [], "edges": [], "format": 1, "ev_version": "0.5.0"}
    p2 = {"nodes": [], "edges": [], "format": 2, "ev_version": "0.6.0"}
    assert canonical_version(p1) == canonical_version(p2)


def test_canonical_version_changes_with_node_set() -> None:
    p1 = _payload()
    p2 = _payload()
    p2["nodes"].append({"id": "m.bar", "label": "bar", "kind": "function",
                        "file": "m.py", "line": 7, "end_line": 9})
    assert canonical_version(p1) != canonical_version(p2)


def test_canonical_version_is_dict_order_independent() -> None:
    # ``sort_keys=True`` should make these equivalent. If it didn't,
    # two clients with different dict insertion orders (older vs
    # newer Python builds, JSON parsers) would produce different
    # hashes for the same data — silent cache-miss city.
    p1 = {"nodes": [{"id": "x", "kind": "function"}], "edges": []}
    p2 = {"nodes": [{"kind": "function", "id": "x"}], "edges": []}
    assert canonical_version(p1) == canonical_version(p2)


# --------------------------------------------------------------------------- #
# Auth                                                                        #
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Upload + skip-when-unchanged                                                #
# --------------------------------------------------------------------------- #


def test_post_then_head_short_circuits(env) -> None:
    payload = _payload()
    expected_version = canonical_version(payload)

    # First time: HEAD returns 404 — server doesn't have it yet.
    r = env.client.head(f"/v1/scan?version={expected_version}")
    assert r.status_code == 404

    # Upload.
    r = env.client.post("/v1/scan", json=payload)
    assert r.status_code == 201
    body = r.json()
    assert body["version"] == expected_version
    assert body["nodes"] == 1 and body["edges"] == 0

    # Now HEAD must return 200 — cache-skip path.
    r = env.client.head(f"/v1/scan?version={expected_version}")
    assert r.status_code == 200


def test_post_with_matching_x_evariste_version_succeeds(env) -> None:
    payload = _payload()
    version = canonical_version(payload)
    r = env.client.post(
        "/v1/scan",
        headers={"X-Evariste-Version": version},
        json=payload,
    )
    assert r.status_code == 201


def test_post_with_mismatched_x_evariste_version_409(env) -> None:
    r = env.client.post(
        "/v1/scan",
        headers={"X-Evariste-Version": "deadbeef" * 8},
        json=_payload(),
    )
    assert r.status_code == 409
    assert r.json()["detail"]["error"] == "version_mismatch"


def test_latest_snapshot_endpoint(env) -> None:
    # No upload yet → 404
    r = env.client.get("/v1/scan/latest")
    assert r.status_code == 404

    payload = _payload()
    env.client.post("/v1/scan", json=payload)
    r = env.client.get("/v1/scan/latest")
    assert r.status_code == 200
    body = r.json()
    assert body["version"] == canonical_version(payload)


def test_post_invalidates_in_process_cache(env) -> None:
    payload = _payload()
    version = canonical_version(payload)
    from evariste.scanner.engine import Graph
    sentinel = Graph()
    env.cache.put(version, sentinel)
    assert env.cache.get(version) is sentinel

    env.client.post("/v1/scan", json=payload)
    assert env.cache.get(version) is None
