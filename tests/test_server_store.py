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
from evariste.scanner.engine import Graph


@pytest.fixture
def store(tmp_path: Path) -> Store:
    """A throwaway store on a per-test SQLite file."""
    db = tmp_path / "workspace.db"
    return Store(db_path=db)


# --------------------------------------------------------------------------- #
# Schema bootstrap                                                            #
# --------------------------------------------------------------------------- #


def test_bootstrap_creates_every_model_table(store: Store) -> None:
    from sqlalchemy import inspect

    from evariste.db.base import Base

    names = set(inspect(store.db.engine).get_table_names())
    assert set(Base.metadata.tables) <= names
    assert "tenants" not in names
    assert "api_keys" not in names


def test_re_opening_store_is_idempotent(tmp_path: Path) -> None:
    db = tmp_path / "workspace.db"
    s1 = Store(db_path=db)
    s1.close()
    s2 = Store(db_path=db)
    s2.close()


# --------------------------------------------------------------------------- #
# Graph snapshots                                                             #
# --------------------------------------------------------------------------- #


def _toy_payload() -> dict:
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
    payload = _toy_payload()
    meta = store.snapshots.put("v123", payload)
    assert meta.nodes == 2 and meta.edges == 1

    graph = store.snapshots.load_graph("v123")
    assert isinstance(graph, Graph)
    assert "m.foo" in graph.nodes
    assert "m.bar" in graph.nodes
    edge = graph.find_edge("m.foo", "m.bar", "call")
    assert edge is not None and edge.call_lines == [3]


def test_load_missing_snapshot_returns_none(store: Store) -> None:
    assert store.snapshots.load_graph("deadbeef") is None


def test_has_snapshot_reports_correctly(store: Store) -> None:
    assert not store.snapshots.exists("v")
    store.snapshots.put("v", _toy_payload())
    assert store.snapshots.exists("v")


def test_put_snapshot_replaces_same_version(store: Store) -> None:
    store.snapshots.put("v", _toy_payload())
    payload2 = _toy_payload()
    payload2["nodes"].append({
        "id": "m.baz", "label": "baz", "kind": "function",
        "file": "m.py", "line": 11, "end_line": 12,
    })
    meta = store.snapshots.put("v", payload2)
    assert meta.nodes == 3
    g = store.snapshots.load_graph("v")
    assert g is not None and "m.baz" in g.nodes


def test_latest_snapshot_returns_most_recent(store: Store) -> None:
    p = _toy_payload()
    store.snapshots.put("older", p)
    store.snapshots.set_uploaded_at("older", 1_000)
    store.snapshots.put("newer", p)
    store.snapshots.set_uploaded_at("newer", 2_000)
    latest = store.snapshots.latest()
    assert latest is not None and latest.version == "newer"


def test_delete_snapshot(store: Store) -> None:
    store.snapshots.put("v", _toy_payload())
    assert store.snapshots.delete("v") is True
    assert store.snapshots.delete("v") is False


def test_snapshot_payload_is_actually_compressed(store: Store) -> None:
    big_payload = _toy_payload()
    big_payload["nodes"] = big_payload["nodes"] * 1000
    store.snapshots.put("v", big_payload)
    blob = store.snapshots.payload("v")
    raw_size = len(json.dumps(big_payload).encode("utf-8"))
    assert len(blob) < raw_size * 0.2
    decompressed = gzip.decompress(blob)
    assert json.loads(decompressed)["nodes"][0]["id"] == "m.foo"


def test_transaction_rolls_back_across_repositories(store: Store) -> None:
    """A failure mid-transaction rolls back writes from earlier repositories."""
    proj = store.projects.create(name="tx-proj")
    with pytest.raises(RuntimeError, match="boom"):
        with store.transaction():
            store.llm_usage.log(
                project_id=proj.id, provider="openrouter",
                model="test-model", input_tokens=100, output_tokens=50,
                cost_usd=0.25, billed_usd=0.0,
            )
            store.projects.update(proj.id, name="renamed")
            raise RuntimeError("boom")

    rec = store.projects.get(proj.id)
    assert rec is not None and rec.name == "tx-proj"
    assert store.llm_usage.since(0)["turns"] == 0


def test_transaction_nested_savepoint_and_commit(store: Store) -> None:
    """Nested transactions use a SAVEPOINT so inner errors don't abort outer work."""
    proj = store.projects.create(name="sp-proj")
    with store.transaction():
        store.projects.update(proj.id, name="outer")
        with pytest.raises(ValueError):
            with store.transaction():
                store.projects.update(proj.id, name="inner")
                raise ValueError("inner rollback")

    rec = store.projects.get(proj.id)
    assert rec is not None and rec.name == "outer"


def test_numeric_money_columns(store: Store) -> None:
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
    """Local single-workspace mode auto-provisions the workspace project without auth."""
    from fastapi.testclient import TestClient

    from evariste.api.app import create_app

    local_repo = tmp_path / "my-local-app"
    local_repo.mkdir()
    (local_repo / "app.py").write_text(
        "def greet(name: str) -> str:\n    return f'hello {name}'\n",
        encoding="utf-8",
    )

    app = create_app(store=store)
    client = TestClient(app)

    monkeypatch.setenv("EVARISTE_LOCAL_MODE", "1")
    monkeypatch.setenv("EVARISTE_PROJECT_NAME", "Local Workspace")
    monkeypatch.setenv("EVARISTE_LOCAL_REPO_PATH", str(local_repo))

    listed = client.get("/user/projects")
    assert listed.status_code == 200
    assert listed.headers.get("X-Powered-By") == "Evariste"
    projects = listed.json()
    assert len(projects) == 1
    assert projects[0]["name"] == "Local Workspace"
    assert projects[0]["repo_count"] == 1
    project_id = projects[0]["id"]

    # Opening /user/projects/{id}/graph automatically scans the local disk repo!
    g_resp = client.get(f"/user/projects/{project_id}/graph")
    assert g_resp.status_code == 200
    g_data = g_resp.json()
    assert g_data["version"] is not None
    assert "my-local-app" in g_data["repos"]
    assert any("greet" in n["label"] for n in g_data["nodes"])

    # Attempting to create a second project in local single-project mode is blocked (403).
    p2 = client.post("/user/projects", json={"name": "Second Project"})
    assert p2.status_code == 403

    # Attempting to delete the single workspace project in local mode is blocked (403).
    del_resp = client.delete(f"/user/projects/{project_id}")
    assert del_resp.status_code == 403

    # Adding a second local repo via `evariste add` (.evariste/repos.json) attaches it on next list!
    from evariste.cli.main import tool_main
    second_repo = tmp_path / "my-local-frontend"
    second_repo.mkdir()
    (second_repo / "index.ts").write_text("export const VERSION = '1.0';\n", encoding="utf-8")
    rc = tool_main(["add", str(second_repo), "--workspace", str(local_repo)])
    assert rc == 0
    listed_after = client.get("/user/projects").json()
    assert listed_after[0]["repo_count"] == 2

    # /user/hosted-models works without auth headers.
    hm = client.get("/user/hosted-models")
    assert hm.status_code == 200
    assert isinstance(hm.json(), list)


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



