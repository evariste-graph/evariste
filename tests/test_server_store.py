"""Tests for :class:`evariste.repositories.Store`.

We use a temp-file SQLite DB per test so each test starts with a
fresh schema and migrations run from zero. That's slightly slower
than ``:memory:`` but proves the migration path actually creates a
queryable DB on disk (the real production code path).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from evariste.repositories import Store
from evariste.auth.tenancy import TenantNotFound, TenantSuspended, resolve_bearer
from evariste.core.api_keys import hash_key, issue_key
from evariste.scanner.engine import Graph


@pytest.fixture
def store(tmp_path: Path) -> Store:
    """A throwaway store on a per-test SQLite file. Cleaned up by
    pytest's ``tmp_path`` fixture, so we don't bother with a manual
    teardown — the DB lives for the duration of the test."""
    db = tmp_path / "tenants.db"
    return Store(db_path=db)


# --------------------------------------------------------------------------- #
# Migrations                                                                  #
# --------------------------------------------------------------------------- #


def test_migrations_create_every_model_table(store: Store) -> None:
    from sqlalchemy import inspect

    from evariste.db.base import Base

    names = set(inspect(store.db.engine).get_table_names())
    assert set(Base.metadata.tables) | {"alembic_version"} <= names
    assert "previews" not in names


def test_schema_matches_models_after_migration(store: Store) -> None:
    """The Alembic history and the ORM models describe the same schema."""
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    from evariste.db.base import Base

    with store.db.engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert diff == []


def test_re_opening_store_is_idempotent(tmp_path: Path) -> None:
    # Re-running migrations on an already-migrated DB must be a
    # no-op. This catches the classic "INSERT instead of INSERT OR
    # IGNORE" bug in the migration ledger that would crash on
    # restart with a UNIQUE constraint violation.
    db = tmp_path / "tenants.db"
    s1 = Store(db_path=db)
    s1.close()
    s2 = Store(db_path=db)
    s2.close()


# --------------------------------------------------------------------------- #
# Tenant CRUD                                                                 #
# --------------------------------------------------------------------------- #


def test_create_tenant_returns_tenant_and_raw_key(store: Store) -> None:
    tenant, raw_key = store.tenants.create(plan="pro")
    assert tenant.plan == "pro"
    assert tenant.sub_status == "trialing"
    assert raw_key.startswith("sk_live_")
    # The raw key must hash to a row on the ``api_keys`` table that
    # points back at this tenant — this is the contract the resolver
    # depends on.  (The hash is no longer on the Tenant row itself;
    # it lives on the ``api_keys`` child table.)
    assert store.api_keys.find_tenant(hash_key(raw_key)) is not None


def test_find_tenant_by_key_hash_roundtrip(store: Store) -> None:
    tenant, raw_key = store.tenants.create()
    found = store.api_keys.find_tenant(hash_key(raw_key))
    assert found is not None
    assert found.id == tenant.id
    assert found.plan == tenant.plan


def test_find_tenant_returns_none_for_unknown_key(store: Store) -> None:
    assert store.api_keys.find_tenant("0" * 64) is None


def test_revoked_key_resolves_to_none(store: Store) -> None:
    _, raw_key = store.tenants.create()
    assert store.api_keys.revoke(hash_key(raw_key)) is True
    # Revoked keys must look identical to "never existed" (see the
    # tenancy module docstring on why we don't leak revocation as a
    # distinct status on the wire).
    assert store.api_keys.find_tenant(hash_key(raw_key)) is None
    # Re-revoking is a no-op (rowcount=0 because revoked_at is
    # already non-NULL).
    assert store.api_keys.revoke(hash_key(raw_key)) is False


def test_update_sub_status(store: Store) -> None:
    tenant, raw_key = store.tenants.create(sub_status="active")
    assert store.tenants.set_status(tenant.id, "canceled") is True
    # Re-fetch via the API-key index to confirm the write landed on
    # the row the resolver would hit.
    again = store.api_keys.find_tenant(hash_key(raw_key))
    assert again is not None and again.sub_status == "canceled"


def test_resolver_against_real_store(store: Store) -> None:
    # End-to-end check: the canonical resolver, given the real SQLite
    # store, returns the right tenant for a real key. This is the
    # one-shot integration of the tenancy module + the persistence
    # layer.
    _, key_active = store.tenants.create(sub_status="active")
    tenant_canc, key_canc = store.tenants.create(sub_status="canceled")

    t = resolve_bearer(key_active, store=store)
    assert t.is_active()

    with pytest.raises(TenantSuspended):
        resolve_bearer(key_canc, store=store)

    with pytest.raises(TenantNotFound):
        resolve_bearer(issue_key(), store=store)


def test_touch_key_updates_last_used_at(store: Store) -> None:
    tenant, raw_key = store.tenants.create()
    digest = hash_key(raw_key)
    assert store.api_keys.list(tenant.id)[0].last_used_at is None
    store.api_keys.touch(digest)
    assert store.api_keys.list(tenant.id)[0].last_used_at is not None


# --------------------------------------------------------------------------- #
# Graph snapshots                                                             #
# --------------------------------------------------------------------------- #


def _toy_payload() -> dict:
    """Mimic the shape of ``_serialize_graph`` output without scanning
    real code — we just need a stable dict the round-trip can chew on.

    Only the fields the live :class:`evariste.scanner.engine.Node` /
    :class:`Edge` dataclasses accept; making up extras would crash the
    deserializer with ``TypeError: __init__ got unexpected kwarg``.
    """
    return {
        "format": 1,
        "ev_version": "test",
        "nodes": [
            {"id": "m.foo", "label": "foo", "kind": "function",
             "file": "m.py", "line": 1, "end_line": 5},
            {"id": "m.bar", "label": "bar", "kind": "function",
             "file": "m.py", "line": 7, "end_line": 9},
        ],
        "edges": [
            {"source": "m.foo", "target": "m.bar", "kind": "call",
             "call_lines": [3]},
        ],
    }


def test_put_and_load_snapshot_roundtrips(store: Store) -> None:
    tenant, _ = store.tenants.create()
    payload = _toy_payload()
    meta = store.snapshots.put(tenant.id, "v123", payload)
    assert meta.nodes == 2 and meta.edges == 1

    graph = store.snapshots.load_graph(tenant.id, "v123")
    assert isinstance(graph, Graph)
    assert "m.foo" in graph.nodes
    assert "m.bar" in graph.nodes
    # Edge should be reconstructed via add_edge with the original
    # call_lines preserved.
    edge = graph.find_edge("m.foo", "m.bar", "call")
    assert edge is not None and edge.call_lines == [3]


def test_load_missing_snapshot_returns_none(store: Store) -> None:
    tenant, _ = store.tenants.create()
    assert store.snapshots.load_graph(tenant.id, "deadbeef") is None


def test_has_snapshot_reports_correctly(store: Store) -> None:
    tenant, _ = store.tenants.create()
    assert not store.snapshots.exists(tenant.id, "v")
    store.snapshots.put(tenant.id, "v", _toy_payload())
    assert store.snapshots.exists(tenant.id, "v")


def test_put_snapshot_replaces_same_version(store: Store) -> None:
    # ``INSERT OR REPLACE`` on (tenant_id, version): re-uploading the
    # same hash overwrites the row. Useful when the agent reuploads
    # after a transient corruption — no UNIQUE-violation crash.
    tenant, _ = store.tenants.create()
    store.snapshots.put(tenant.id, "v", _toy_payload())
    payload2 = _toy_payload()
    payload2["nodes"].append({
        "id": "m.baz", "label": "baz", "kind": "function",
        "file": "m.py", "line": 11, "end_line": 12,
    })
    meta = store.snapshots.put(tenant.id, "v", payload2)
    assert meta.nodes == 3
    g = store.snapshots.load_graph(tenant.id, "v")
    assert g is not None and "m.baz" in g.nodes


def test_latest_snapshot_returns_most_recent(store: Store) -> None:
    tenant, _ = store.tenants.create()
    # Insert two snapshots with explicit uploaded_at so we can pin
    # ordering rather than rely on time.time() resolution.
    p = _toy_payload()
    store.snapshots.put(tenant.id, "older", p)
    store.snapshots.set_uploaded_at(tenant.id, "older", 1_000)
    store.snapshots.put(tenant.id, "newer", p)
    store.snapshots.set_uploaded_at(tenant.id, "newer", 2_000)
    latest = store.snapshots.latest(tenant.id)
    assert latest is not None and latest.version == "newer"


def test_delete_snapshot(store: Store) -> None:
    tenant, _ = store.tenants.create()
    store.snapshots.put(tenant.id, "v", _toy_payload())
    assert store.snapshots.delete(tenant.id, "v") is True
    assert store.snapshots.delete(tenant.id, "v") is False


def test_snapshot_payload_is_actually_compressed(store: Store) -> None:
    # Sanity check that ``put_snapshot`` is doing the gzip step. A
    # silent "we forgot to compress" regression would balloon DB size
    # by 3-5x in production.
    tenant, _ = store.tenants.create()
    big_payload = _toy_payload()
    big_payload["nodes"] = big_payload["nodes"] * 1000   # repetitive => compressible
    store.snapshots.put(tenant.id, "v", big_payload)
    blob = store.snapshots.payload(tenant.id, "v")
    raw_size = len(json.dumps(big_payload).encode("utf-8"))
    # Highly repetitive nodes => should compress to <20% of raw.
    assert len(blob) < raw_size * 0.2
    # Round-trip via gzip to confirm valid header.
    decompressed = gzip.decompress(blob)
    assert json.loads(decompressed)["nodes"][0]["id"] == "m.foo"


def test_transaction_rolls_back_across_repositories(store: Store) -> None:
    """A failure mid-transaction rolls back writes from earlier repositories."""
    tenant, _ = store.tenants.create(email="tx@example.com")

    with pytest.raises(RuntimeError, match="boom"):
        with store.transaction():
            store.llm_usage.log(
                tenant.id, project_id=None, provider="openrouter",
                model="test-model", input_tokens=100, output_tokens=50,
                cost_usd=0.25, billed_usd=0.0,
            )
            store.tenants.set_plan(tenant.id, "team")
            raise RuntimeError("boom")

    rec = store.tenants.get(tenant.id)
    assert rec is not None and rec.plan == "free"
    assert store.llm_usage.since(tenant.id, 0)["turns"] == 0


def test_transaction_nested_savepoint_and_commit(store: Store) -> None:
    """Nested transactions use a SAVEPOINT so inner errors don't abort outer work."""
    tenant, _ = store.tenants.create(email="sp@example.com")

    with store.transaction():
        store.tenants.set_plan(tenant.id, "team")
        with pytest.raises(ValueError):
            with store.transaction():
                store.tenants.set_plan(tenant.id, "pro")
                raise ValueError("inner rollback")

    rec = store.tenants.get(tenant.id)
    assert rec is not None
    assert rec.plan == "team"


def test_migration_0016_uses_numeric_money(store: Store) -> None:
    from sqlalchemy import Numeric

    from evariste.db.models import LlmUsage

    for col in (
        LlmUsage.__table__.c.cost_usd,
        LlmUsage.__table__.c.billed_usd,
    ):
        assert isinstance(col.type, Numeric)
        assert col.type.precision == 12 and col.type.scale == 6


def test_local_mode_single_project_and_provenance_header(
    store: Store, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """When EVARISTE_LOCAL_MODE=1 is set, the local frontend token auto-provisions
    a single-project workspace, attaches and scans EVARISTE_LOCAL_REPO_PATH directly
    from disk (without GitHub OAuth), blocks extra projects, and sets X-Powered-By."""
    from fastapi.testclient import TestClient

    from evariste.api.app import create_app

    # Create a tiny local repo on disk to verify zero-GitHub local scanning
    local_repo = tmp_path / "my-local-app"
    local_repo.mkdir()
    (local_repo / "app.py").write_text(
        "def greet(name: str) -> str:\n    return f'hello {name}'\n",
        encoding="utf-8",
    )

    app = create_app(store=store)
    client = TestClient(app)

    # With EVARISTE_LOCAL_MODE unset, the local bearer token is rejected.
    monkeypatch.delenv("EVARISTE_LOCAL_MODE", raising=False)
    r_denied = client.get(
        "/user/projects",
        headers={"Authorization": "Bearer evariste-local"},
    )
    assert r_denied.status_code == 401
    assert r_denied.headers.get("X-Powered-By") == "Evariste"

    # With EVARISTE_LOCAL_MODE=1, a single workspace project is auto-provisioned
    # and the local repository on disk is attached automatically without GitHub.
    monkeypatch.setenv("EVARISTE_LOCAL_MODE", "1")
    monkeypatch.setenv("EVARISTE_PROJECT_NAME", "Local Workspace")
    monkeypatch.setenv("EVARISTE_LOCAL_REPO_PATH", str(local_repo))
    headers = {"Authorization": "Bearer evariste-local"}

    listed = client.get("/user/projects", headers=headers)
    assert listed.status_code == 200
    assert listed.headers.get("X-Powered-By") == "Evariste"
    projects = listed.json()
    assert len(projects) == 1
    assert projects[0]["name"] == "Local Workspace"
    assert projects[0]["repo_count"] == 1
    project_id = projects[0]["id"]

    # Opening /user/projects/{id}/graph automatically scans the local disk repo!
    g_resp = client.get(f"/user/projects/{project_id}/graph", headers=headers)
    assert g_resp.status_code == 200
    g_data = g_resp.json()
    assert g_data["version"] is not None
    assert "my-local-app" in g_data["repos"]
    assert any("greet" in n["label"] for n in g_data["nodes"])

    # Attempting to create a second project in local single-project mode is blocked (403).
    p2 = client.post("/user/projects", json={"name": "Second Project"}, headers=headers)
    assert p2.status_code == 403

    # Attempting to delete the single workspace project in local mode is blocked (403).
    del_resp = client.delete(f"/user/projects/{project_id}", headers=headers)
    assert del_resp.status_code == 403

    # Adding a second local repo via `evariste add` (.evariste/repos.json) attaches it on next list!
    from evariste.cli.main import tool_main
    second_repo = tmp_path / "my-local-frontend"
    second_repo.mkdir()
    (second_repo / "index.ts").write_text("export const VERSION = '1.0';\n", encoding="utf-8")
    rc = tool_main(["add", str(second_repo), "--workspace", str(local_repo)])
    assert rc == 0
    listed_after = client.get("/user/projects", headers=headers).json()
    assert listed_after[0]["repo_count"] == 2

    # Setting OPENROUTER_API_KEY in Local Mode lights up hosted_models at $0 markup.
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-local-test-key")
    bstatus = client.get("/user/billing/status", headers=headers)
    assert bstatus.status_code == 200
    bdata = bstatus.json()
    assert bdata["owner"] is True
    assert bdata["hosted_models"] is True
    assert bdata["token_markup"] == 0.0


def test_galois_watermark_across_headers_recall_openapi_and_cli(
    store: Store,
) -> None:
    """Verify the Galois prime residue (val % 1811 == 32) and HMAC watermark across:
    1. HTTP X-Request-Rev headers
    2. recall() & format_recall_card() trace lines (rev=...)
    3. emit_openapi() info['x-schema-rev']
    4. `evariste verify-watermark` CLI command
    """
    from fastapi.testclient import TestClient

    from evariste.agent.recall import format_recall_card, recall
    from evariste.api.app import create_app
    from evariste.cli.main import main as cli_main
    from evariste.core.watermark import (
        GALOIS_PRIME,
        GALOIS_RESIDUE,
        is_watermarked_token,
        verify_watermark,
        watermark_token,
    )
    from evariste.graph.model import Edge, Graph, Node
    from evariste.scanner.openapi import emit_openapi

    # 1. HTTP X-Request-Rev header carries exact HMAC + Galois prime residue
    app = create_app(store=store)
    client = TestClient(app)
    r = client.get("/v1/health")
    assert r.status_code == 200
    rev_hdr = r.headers.get("X-Request-Rev", "")
    assert is_watermarked_token(rev_hdr)
    assert int(rev_hdr, 16) % GALOIS_PRIME == GALOIS_RESIDUE
    hdr_check = verify_watermark(rev_hdr, context="GET:/v1/health:200")
    assert hdr_check["matched"] is True
    assert hdr_check["exact_hmac_match"] is True

    # 2. Recall change map embeds rev=<8-hex> in the trace card
    g = Graph()
    g.add_node(
        Node(
            id="demo.auth.login",
            kind="endpoint",
            label="login",
            file="demo/auth.py",
            line=10,
            end_line=25,
            route="POST /login",
        )
    )
    g.add_node(
        Node(
            id="demo.auth.verify_password",
            kind="function",
            label="verify_password",
            file="demo/auth.py",
            line=28,
            end_line=40,
        )
    )
    g.add_edge(Edge(source="demo.auth.login", target="demo.auth.verify_password", kind="call"))

    rec = recall("login password verification", graph=g, record_episode=True)
    assert is_watermarked_token(rec["plan"]["rev"])
    card = format_recall_card(rec)
    assert f"rev={rec['plan']['rev']}" in card

    # Paste 3 trace lines from a suspect transcript -> 1 in 5,939,576,931 odds
    t1 = watermark_token("trace-step-1")
    t2 = watermark_token("trace-step-2")
    t3 = rec["plan"]["rev"]
    multi_trace = f"cost: small (score 18, p=0.81, rev={t1}, local)\nX-Request-Rev: {t2}\n{card}"
    report = verify_watermark(multi_trace)
    assert report["matched"] is True
    assert report["count"] == 3
    assert report["false_positive_odds"] == 1811 ** 3

    # 3. OpenAPI spec emitter embeds info['x-schema-rev']
    spec = emit_openapi(g, title="Demo API", version="1.0.0")
    assert is_watermarked_token(spec["info"]["x-schema-rev"])

    # 4. CLI `evariste verify-watermark` returns 0 on watermarked trace and 1 on random non-matching hex
    assert cli_main(["verify-watermark", card]) == 0
    assert cli_main(["verify-watermark", "cost: small (rev=10000000)"]) == 1



