"""``evariste link``: a developer's checkout mirrored into a project."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from evariste.runtime import live_link as client_link
from evariste.graph.model import Edge, Graph, Node
from evariste.services import live_link
from evariste.services.activity import project_stream
from evariste.services.graph_cache import GraphCache
from evariste.api.routers.ingestion import make_router
from evariste.services.scanning import _snapshot_composite
from evariste.repositories import Store


@pytest.fixture
def env(tmp_path: Path):
    store = Store(db_path=tmp_path / "tenants.db")
    app = FastAPI()
    app.include_router(make_router(store, GraphCache(max_entries=8)))
    tenant, key = store.tenants.create()
    project = store.projects.create(tenant_id=tenant.id, name="Shop", description="")
    for i, name in enumerate(("acme/api", "acme/web")):
        repo = store.repos.create(tenant_id=tenant.id, name=name, provider="github",
                                 provider_repo_id=str(i), default_branch="main")
        store.repos.attach(tenant_id=tenant.id, project_id=project.id,
                                     repo_id=repo.id)
    composite = Graph()
    for nid, repo, end in (("acme/web::web.page", "acme/web", 4),
                           ("acme/api::api.handler", "acme/api", 5),
                           ("acme/api::api.kept", "acme/api", 3),
                           ("acme/api::api.gone", "acme/api", 3)):
        composite.add_node(Node(id=nid, label=nid.rsplit(".", 1)[-1], kind="function",
                                file="x.py", line=1, end_line=end, repo=repo))
    composite.add_edge(Edge(source="acme/web::web.page", target="acme/api::api.handler",
                            kind="call"))
    _snapshot_composite(composite, store, tenant.id, project_stream(project.id))
    return type("Env", (), {"store": store, "client": TestClient(app), "tenant": tenant,
                            "auth": {"Authorization": f"Bearer {key}"},
                            "project": project.id})()


def _upload(env) -> str:
    payload = {"nodes": [
        {"id": "api.handler", "label": "handler", "kind": "function",
         "file": "/laptop/api.py", "line": 10, "end_line": 19},
        {"id": "api.kept", "label": "kept", "kind": "function",
         "file": "/laptop/api.py", "line": 30, "end_line": 32},
        {"id": "api.new", "label": "new", "kind": "function",
         "file": "/laptop/new.py", "line": 1, "end_line": 2},
    ], "edges": []}
    r = env.client.post("/v1/scan", json=payload, headers=env.auth)
    assert r.status_code == 201
    return r.json()["version"]


def test_sync_swaps_only_the_linked_repo(env) -> None:
    r = env.client.post(f"/v1/projects/{env.project}/sync", headers=env.auth,
                        json={"version": _upload(env), "repo": "acme/api", "who": "Ana"})
    assert r.status_code == 200, r.text
    # handler grew, new appeared; kept only moved down the file.
    assert r.json()["changed"] == 2
    meta = env.store.snapshots.latest(env.tenant.id, stream=project_stream(env.project),
                                     legacy_fallback=False)
    g = env.store.snapshots.load_graph(env.tenant.id, meta.version)
    assert set(g.nodes) == {"acme/web::web.page", "acme/api::api.handler",
                            "acme/api::api.kept", "acme/api::api.new"}
    assert g.nodes["acme/api::api.new"].repo == "acme/api"


def test_sync_refuses_foreign_projects_and_repos(env) -> None:
    version = _upload(env)
    r = env.client.post("/v1/projects/prj_nope/sync", headers=env.auth,
                        json={"version": version, "repo": "acme/api"})
    assert r.status_code == 403
    r = env.client.post(f"/v1/projects/{env.project}/sync", headers=env.auth,
                        json={"version": version, "repo": "acme/other"})
    assert r.status_code == 409
    r = env.client.post("/v1/scan", json={"nodes": [], "edges": []},
                        headers={**env.auth, "X-Evariste-Stream": f"project:{env.project}"})
    assert r.status_code == 400


def test_projects_list_carries_repos(env) -> None:
    r = env.client.get("/v1/projects", headers=env.auth)
    assert r.json()["projects"] == [
        {"id": env.project, "name": "Shop", "repos": ["acme/api", "acme/web"]}]


class _Store:
    class projects:
        @staticmethod
        def get(tenant_id, project_id):
            return object() if project_id == "prj_1" else None

    class repos:
        @staticmethod
        def list_for_project(tenant_id, project_id):
            return [type("R", (), {"name": "acme/api"})()]


def test_linked_session_lights_project_ids(monkeypatch) -> None:
    events = []
    monkeypatch.setattr(live_link.BUS, "publish", lambda t, p, e: events.append((p, e)))
    params = {"project": "prj_1", "repo": "acme/api", "who": "Ana", "branch": "feat"}
    assert live_link.LinkedSession.from_query(_Store(), "t", {**params, "repo": "x/y"}, "k") is None
    s = live_link.LinkedSession.from_query(_Store(), "t", params, "k")
    s.open()
    assert events[-1][1]["type"] == "presence"
    assert events[-1][1]["sessions"][0]["who"] == "Ana"
    s.note({"method": "tools/call", "params": {"name": "inspect",
                                              "arguments": {"id": "api.handler"}}})
    p, e = events[-1]
    assert (p, e["type"], e["node_ids"], e["who"]) == (
        "prj_1", "focus", ["acme/api::api.handler"], "Ana")
    s.note({"method": "tools/call", "params": {"name": "brief", "arguments": {}}})
    assert events[-1][1]["type"] == "focus"
    s.close()
    assert events[-1][1]["sessions"] == []


@pytest.mark.parametrize("url,want", [
    ("git@github.com:acme/api.git", "acme/api"),
    ("https://github.com/acme/api", "acme/api"),
    ("https://x-access-token:t@gitlab.com/group/sub/api.git", "group/sub/api"),
])
def test_remote_full_name(monkeypatch, url, want) -> None:
    monkeypatch.setattr(client_link, "_git", lambda path, *a: url)
    assert client_link.remote_full_name(".") == want


def test_link_picks_project_and_repo(tmp_path: Path) -> None:
    projects = [{"id": "prj_1", "name": "Shop", "repos": ["acme/api", "acme/web"]},
                {"id": "prj_2", "name": "Shopify sync", "repos": ["acme/sync"]}]
    assert client_link.pick_project(projects, "shop")["id"] == "prj_1"
    assert client_link.pick_project(projects, "sync")["id"] == "prj_2"
    assert client_link.pick_repo(projects[0], "ACME/web") == "acme/web"
    assert client_link.pick_repo(projects[0], "fork/api") == "acme/api"
    assert client_link.pick_repo(projects[0], None) is None
    client_link.write_link(str(tmp_path), {"project_id": "prj_1", "repo": "acme/api"})
    assert client_link.read_link(str(tmp_path))["repo"] == "acme/api"
    assert (tmp_path / ".evariste" / ".gitignore").read_text() == "*\n"
    assert client_link.remove_link(str(tmp_path))
