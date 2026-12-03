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


def test_head_scan_without_auth_is_401(env) -> None:
    r = env.client.head("/v1/scan?version=abc")
    assert r.status_code == 401


def test_post_scan_with_unknown_key_is_401(env) -> None:
    r = env.client.post(
        "/v1/scan",
        headers={"Authorization": "Bearer sk_live_" + "0" * 48},
        json=_payload(),
    )
    assert r.status_code == 401


def test_post_scan_with_canceled_tenant_is_402(env) -> None:
    _, key = env.store.tenants.create(sub_status="canceled")
    r = env.client.post(
        "/v1/scan",
        headers={"Authorization": f"Bearer {key}"},
        json=_payload(),
    )
    # 402 = "Payment Required". We deliberately split this from 401
    # so the dashboard can surface a "your card declined" banner
    # rather than a generic "key rejected".
    assert r.status_code == 402


# --------------------------------------------------------------------------- #
# Upload + skip-when-unchanged                                                #
# --------------------------------------------------------------------------- #


def test_post_then_head_short_circuits(env) -> None:
    _, key = env.store.tenants.create()
    auth = {"Authorization": f"Bearer {key}"}
    payload = _payload()
    expected_version = canonical_version(payload)

    # First time: HEAD returns 404 — server doesn't have it yet.
    r = env.client.head(f"/v1/scan?version={expected_version}", headers=auth)
    assert r.status_code == 404

    # Upload.
    r = env.client.post("/v1/scan", headers=auth, json=payload)
    assert r.status_code == 201
    body = r.json()
    assert body["version"] == expected_version
    assert body["nodes"] == 1 and body["edges"] == 0

    # Now HEAD must return 200 — this is the cache-skip path the
    # agent depends on to avoid re-uploading on every reconnect.
    r = env.client.head(f"/v1/scan?version={expected_version}", headers=auth)
    assert r.status_code == 200


def test_post_with_matching_x_evariste_version_succeeds(env) -> None:
    _, key = env.store.tenants.create()
    payload = _payload()
    version = canonical_version(payload)
    r = env.client.post(
        "/v1/scan",
        headers={
            "Authorization": f"Bearer {key}",
            "X-Evariste-Version": version,
        },
        json=payload,
    )
    assert r.status_code == 201


def test_post_with_mismatched_x_evariste_version_409(env) -> None:
    # Integrity check — agent claims one hash, body actually hashes
    # to another. A truncated body or a broken serializer is the
    # likely cause; we want a loud failure, not a silent accept.
    _, key = env.store.tenants.create()
    r = env.client.post(
        "/v1/scan",
        headers={
            "Authorization": f"Bearer {key}",
            "X-Evariste-Version": "deadbeef" * 8,
        },
        json=_payload(),
    )
    assert r.status_code == 409
    assert r.json()["detail"]["error"] == "version_mismatch"


def test_tenants_are_isolated(env) -> None:
    # Tenant A uploads. Tenant B's HEAD for the same version must
    # still return 404 — graphs are namespaced by tenant_id, no
    # cross-tenant reuse even when content is identical.
    _, key_a = env.store.tenants.create()
    _, key_b = env.store.tenants.create()
    payload = _payload()
    version = canonical_version(payload)

    env.client.post(
        "/v1/scan",
        headers={"Authorization": f"Bearer {key_a}"},
        json=payload,
    )
    r = env.client.head(
        f"/v1/scan?version={version}",
        headers={"Authorization": f"Bearer {key_b}"},
    )
    assert r.status_code == 404


def test_latest_snapshot_endpoint(env) -> None:
    _, key = env.store.tenants.create()
    auth = {"Authorization": f"Bearer {key}"}

    # No upload yet → 404
    r = env.client.get("/v1/scan/latest", headers=auth)
    assert r.status_code == 404

    payload = _payload()
    env.client.post("/v1/scan", headers=auth, json=payload)
    r = env.client.get("/v1/scan/latest", headers=auth)
    assert r.status_code == 200
    body = r.json()
    assert body["version"] == canonical_version(payload)


def test_post_invalidates_in_process_cache(env) -> None:
    # Pre-populate the cache as if a previous upload had warmed it,
    # then upload a new graph at the same (tenant, version) key. The
    # router must drop the cached entry so the next read goes through
    # to SQLite and picks up the fresh blob.
    tenant, key = env.store.tenants.create()
    payload = _payload()
    version = canonical_version(payload)
    from evariste.scanner.engine import Graph
    sentinel = Graph()
    env.cache.put(tenant.id, version, sentinel)
    assert env.cache.get(tenant.id, version) is sentinel

    env.client.post(
        "/v1/scan",
        headers={"Authorization": f"Bearer {key}"},
        json=payload,
    )
    # Cache must have been evicted by the POST handler.
    assert env.cache.get(tenant.id, version) is None
