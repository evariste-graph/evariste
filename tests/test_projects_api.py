"""End-to-end tests for the ``/user/projects`` + ``/user/integrations`` surface.

Covers:

* Full CRUD on projects.
* Repo attach / detach / list from a project.
* ``GET /projects/{id}/graph`` with no uploaded snapshot (empty
  envelope) + with a uploaded snapshot (filtered to project repos).
* Integration disconnect flow.

We deliberately do NOT exercise ``/integrations/github/connect`` or
``/callback`` here — those hit real github.com endpoints. Those
paths get a config-missing 503 check instead so the "env not set"
error branch is covered.

Why its own file (vs. appending to ``test_user_api.py``):
the project surface is big enough — ~15 endpoints — that cramming
it into the existing 900-LOC test file would make the latter
unnavigable.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from evariste.api.errors import install_error_handlers
from evariste.api.routers import make_user_router
from evariste.repositories import Store


@pytest.fixture
def client_and_key(tmp_path, monkeypatch):
    """Returns ``(client, api_key, tenant_id)``.

    We register via the pre-Auth ``/user/register`` endpoint to
    mint an ``sk_live_...`` API key — simpler than wiring a Auth
    JWT fixture here (which the user-dep accepts equivalently).
    """
    monkeypatch.setenv("EVARISTE_PUBLIC_SIGNUP", "1")
    store = Store(db_path=tmp_path / "t.db")
    app = FastAPI()
    app.state.store = store
    app.include_router(make_user_router())
    install_error_handlers(app)
    client = TestClient(app)
    reg = client.post(
        "/user/register",
        json={"email": "a@b.c", "display_name": "A"},
    )
    assert reg.status_code == 200
    api_key = reg.json()["api_key"]
    tenant_id = reg.json()["tenant_id"]
    return client, api_key, tenant_id, store


def _h(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}"}


def test_project_crud_roundtrip(client_and_key):
    client, api_key, _tid, _store = client_and_key

    # A fresh tenant still gets the built-in Évariste example,
    # scanned from the server's own tree. No GitHub required.
    r = client.get("/user/projects", headers=_h(api_key))
    assert r.status_code == 200
    listed = r.json()
    assert len(listed) == 1
    assert listed[0]["name"] == "Évariste"

    # Create.
    r = client.post(
        "/user/projects",
        headers=_h(api_key),
        json={"name": "My App", "description": "a dashboard"},
    )
    assert r.status_code == 201
    created = r.json()
    pid = created["id"]
    assert created["name"] == "My App"
    assert created["repo_count"] == 0

    # Duplicate name → 409 (unique index catches it).
    r = client.post(
        "/user/projects",
        headers=_h(api_key),
        json={"name": "My App"},
    )
    assert r.status_code == 409

    # Fetch detail.
    r = client.get(f"/user/projects/{pid}", headers=_h(api_key))
    assert r.status_code == 200
    detail = r.json()
    assert detail["id"] == pid
    assert detail["repos"] == []
    assert detail["savings"] == {
        "tokens_saved": 0,
        "seconds_saved": 0,
        "turns": 0,
        "tool_calls": 0,
    }

    # Patch.
    r = client.patch(
        f"/user/projects/{pid}",
        headers=_h(api_key),
        json={"description": "a renamed dashboard"},
    )
    assert r.status_code == 200
    assert r.json()["description"] == "a renamed dashboard"

    # Delete.
    r = client.delete(f"/user/projects/{pid}", headers=_h(api_key))
    assert r.status_code == 200
    # ... and it's gone.
    r = client.get(f"/user/projects/{pid}", headers=_h(api_key))
    assert r.status_code == 404


def test_service_not_found_maps_to_404_in_create_app(tmp_path, monkeypatch):
    from evariste.api.app import create_app

    monkeypatch.setenv("EVARISTE_PUBLIC_SIGNUP", "1")
    client = TestClient(create_app(scope="frontend", store=Store(db_path=tmp_path / "t.db")))
    api_key = client.post("/user/register", json={"email": "a@b.c"}).json()["api_key"]
    r = client.get("/user/projects/prj_missing/architecture", headers=_h(api_key))
    assert r.status_code == 404
    assert r.json() == {"detail": "project not found"}


def test_attach_and_detach_repos(client_and_key):
    client, api_key, _tid, _store = client_and_key

    # Create a project.
    pid = client.post(
        "/user/projects",
        headers=_h(api_key),
        json={"name": "Mesh"},
    ).json()["id"]

    # Create two repos directly via /user/repos.
    r1 = client.post(
        "/user/repos",
        headers=_h(api_key),
        json={"name": "evariste"},
    ).json()
    r2 = client.post(
        "/user/repos",
        headers=_h(api_key),
        json={"name": "evariste-frontend"},
    ).json()

    # Attach both.
    r = client.post(
        f"/user/projects/{pid}/repos/{r1['id']}",
        headers=_h(api_key),
    )
    assert r.status_code == 201
    r = client.post(
        f"/user/projects/{pid}/repos/{r2['id']}",
        headers=_h(api_key),
    )
    assert r.status_code == 201

    detail = client.get(
        f"/user/projects/{pid}", headers=_h(api_key),
    ).json()
    assert detail["repo_count"] == 2
    names = sorted(r["name"] for r in detail["repos"])
    assert names == ["evariste", "evariste-frontend"]

    # Detach one.
    r = client.delete(
        f"/user/projects/{pid}/repos/{r1['id']}",
        headers=_h(api_key),
    )
    assert r.status_code == 200

    detail = client.get(
        f"/user/projects/{pid}", headers=_h(api_key),
    ).json()
    assert detail["repo_count"] == 1


def test_graph_empty_without_snapshot(client_and_key):
    client, api_key, _tid, _store = client_and_key
    pid = client.post(
        "/user/projects",
        headers=_h(api_key),
        json={"name": "No Scan Yet"},
    ).json()["id"]

    r = client.get(
        f"/user/projects/{pid}/graph",
        headers=_h(api_key),
    )
    assert r.status_code == 200
    body = r.json()
    assert body["version"] is None
    assert body["nodes"] == []
    assert body["edges"] == []
    assert body["endpoint_count"] == 0


def test_graph_filters_by_project_repos(client_and_key):
    """Upload a workspace-shaped snapshot, then verify the project
    endpoint returns only the nodes whose ``repo`` tag matches one
    of the attached repos.
    """
    client, api_key, tid, store = client_and_key

    # Create a project + attach ONE of the two "repos".
    pid = client.post(
        "/user/projects",
        headers=_h(api_key),
        json={"name": "Backend Only"},
    ).json()["id"]
    # The repo ``name`` is the key that must match the snapshot's
    # ``repo=...`` tag.
    r = client.post(
        "/user/repos",
        headers=_h(api_key),
        json={"name": "backend"},
    ).json()
    client.post(
        f"/user/projects/{pid}/repos/{r['id']}",
        headers=_h(api_key),
    )

    # Hand-craft a two-repo graph payload with one endpoint per side.
    # ``put_snapshot`` takes the raw dict payload — it handles gzip +
    # json encoding internally.
    payload = {
        "nodes": [
            {
                "id": "backend::server.api.me",
                "label": "me",
                "kind": "endpoint",
                "repo": "backend",
                "route": "GET /me",
            },
            {
                "id": "frontend::src.pages.Dashboard",
                "label": "Dashboard",
                "kind": "function",
                "repo": "frontend",
            },
        ],
        "edges": [],
    }
    store.snapshots.put(
        tenant_id=tid,
        version="v_test_1",
        graph_payload_json=payload,
    )

    r = client.get(
        f"/user/projects/{pid}/graph",
        headers=_h(api_key),
    )
    assert r.status_code == 200
    body = r.json()
    assert body["version"] == "v_test_1"
    # Only the backend node (repo tag matches "backend") survives.
    ids = [n["id"] for n in body["nodes"]]
    assert ids == ["backend::server.api.me"]
    assert body["endpoint_count"] == 1
    assert body["repos"] == ["backend"]


def test_integrations_list_never_exposes_access_token(client_and_key):
    client, api_key, tid, store = client_and_key

    store.integrations.upsert(
        tenant_id=tid, provider="github",
        access_token="ghp_fake", user_login="alice",
        scopes="repo user:email",
    )

    r = client.get("/user/integrations", headers=_h(api_key))
    assert r.status_code == 200
    rows = r.json()
    assert len(rows) == 1
    assert rows[0]["provider"] == "github"
    assert "access_token" not in rows[0]


def test_example_project_graph_without_github(client_and_key, tmp_path, monkeypatch):
    """The Évariste row's graph comes from a local scan, not a clone."""
    root = tmp_path / "tree"
    src = root / "evariste-backend" / "src"
    src.mkdir(parents=True)
    (src / "hello.py").write_text("def ping():\n    return 1\n")
    monkeypatch.setenv("EVARISTE_EXAMPLE_ROOT", str(root))
    monkeypatch.setenv("EVARISTE_EXAMPLE_CACHE", str(tmp_path / "example-graph.json"))

    client, api_key, _tid, _store = client_and_key
    rows = client.get("/user/projects", headers=_h(api_key)).json()
    example = next(p for p in rows if p["name"] == "Évariste")

    got = client.get(
        f"/user/projects/{example['id']}/graph",
        headers=_h(api_key),
    )
    assert got.status_code == 200
    body = got.json()
    assert body["version"] == "example"
    assert any(n["label"] == "ping" for n in body["nodes"])
    assert "evariste-backend" in body["repos"]
    assert "bookmark_counts" in body
    assert "verified_count" in body
    assert all("labels" in n for n in body["nodes"])


def test_renaming_the_example_keeps_one_example(client_and_key):
    client, api_key, _tid, _store = client_and_key
    rows = client.get("/user/projects", headers=_h(api_key)).json()
    example = next(p for p in rows if p["kind"] == "example")

    r = client.patch(f"/user/projects/{example['id']}", headers=_h(api_key),
                     json={"name": "Our map"})
    assert r.status_code == 200
    assert r.json()["kind"] == "example"

    rows = client.get("/user/projects", headers=_h(api_key)).json()
    assert [(p["id"], p["name"], p["kind"]) for p in rows] == [
        (example["id"], "Our map", "example")]


def test_deleted_example_stays_deleted(client_and_key):
    client, api_key, _tid, _store = client_and_key
    rows = client.get("/user/projects", headers=_h(api_key)).json()
    assert client.delete(f"/user/projects/{rows[0]['id']}", headers=_h(api_key)).status_code == 200
    assert client.get("/user/projects", headers=_h(api_key)).json() == []


def test_own_project_named_like_the_example_is_not_the_example(client_and_key):
    client, api_key, _tid, _store = client_and_key
    rows = client.get("/user/projects", headers=_h(api_key)).json()
    client.patch(f"/user/projects/{rows[0]['id']}", headers=_h(api_key), json={"name": "Demo"})
    mine = client.post("/user/projects", headers=_h(api_key), json={"name": "Évariste"}).json()
    assert mine["kind"] is None


def test_migration_tags_a_renamed_example(tmp_path):
    """A row the old code created and the user renamed is still the example."""
    from sqlalchemy import text
    from evariste.db.session import Database
    from evariste.services.example_project import EXAMPLE_DESCRIPTION

    db = Database(tmp_path / "t.db", migrate=False)
    db.upgrade("0003")
    with db.engine.begin() as c:
        c.execute(text("INSERT INTO tenants (id, sub_status, plan, created_at) "
                       "VALUES ('tnt_a', 'active', 'free', 1)"))
        c.execute(text("INSERT INTO projects (id, tenant_id, name, description, created_at) "
                       "VALUES ('prj_old', 'tnt_a', 'renamed', :d, 1), "
                       "('prj_mine', 'tnt_a', 'Évariste', 'my app', 2)"),
                  {"d": EXAMPLE_DESCRIPTION})
    db = Database(tmp_path / "t.db")
    with db.engine.connect() as c:
        kinds = dict(c.execute(text("SELECT id, kind FROM projects")).all())
        seeded = c.execute(text("SELECT example_seeded_at FROM tenants")).scalar()
    assert kinds == {"prj_old": "example", "prj_mine": None}
    assert seeded


def test_filter_and_shape_ships_memory_labels() -> None:
    from evariste.graph.annotations import Annotation
    from evariste.graph.model import Graph, Node
    from evariste.services.project_graph import filter_and_shape

    g = Graph()
    g.add_node(Node(id="app.ping", label="ping", kind="function"))
    out = filter_and_shape(
        g, set(), snapshot_version="x",
        annotations=[
            Annotation(node_id="app.ping", label="verified", source="agent"),
        ],
    )
    assert out.nodes[0].labels == ["verified"]
    assert out.verified_count == 1
    assert out.bookmark_counts["verified"] == 1


def test_node_cap_keeps_front_to_back_links(monkeypatch) -> None:
    from evariste.graph.model import Edge, Graph, Node
    from evariste.services import project_graph as P

    monkeypatch.setattr(P, "_MAX_NODES", 4)
    g = Graph()
    for i in range(6):
        g.add_node(Node(id=f"be.m{i}", label=f"m{i}", kind="module", repo="be"))
    g.add_node(Node(id="be.r", label="r", kind="endpoint", repo="be", route="GET /x"))
    g.add_node(Node(id="fe.page", label="page", kind="module", repo="fe"))
    g.add_node(Node(id="fe.load", label="load", kind="function", repo="fe", parent="fe.page"))
    g.add_edge(Edge(source="fe.load", target="be.r", kind="calls_http"))
    out = P.filter_and_shape(g, {"be", "fe"}, snapshot_version="x", annotations=[])
    ids = {n.id for n in out.nodes}
    assert {"fe.load", "be.r", "fe.page"} <= ids
    assert [e.kind for e in out.edges] == ["calls_http"]

