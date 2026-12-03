"""Layered architecture map, node detail panel and savings ledger."""
from __future__ import annotations

import json
from pathlib import Path

from evariste.analysis import architecture
from evariste.agent.local import _scan_workspace_to_payload
from evariste.mcp.context import Context
from evariste.mcp.dispatch import dispatch
from evariste.services.activity import project_stream
from evariste.scanner.engine import Graph, scan

from test_projects_api import _h, client_and_key  # noqa: F401  (fixture)
from test_protocol_flags import _stack


def _raw_sql_stack(root: Path) -> list:
    svc = root / "svc"
    svc.mkdir()
    (svc / "db.py").write_text(
        "SCHEMA = 'CREATE TABLE IF NOT EXISTS invoices (id TEXT)'\n"
        "def save(conn, i):\n    conn.execute('INSERT INTO invoices VALUES (?)', (i,))\n"
        "def load(conn):\n    return conn.execute('SELECT * FROM invoices').fetchall()\n")
    (svc / "pay.py").write_text(
        "import httpx\n"
        "def charge(amount):\n    return httpx.post('https://pay', json={'a': amount})\n")
    return [("svc", str(svc))]


def _graph(tmp_path: Path) -> Graph:
    g = Graph()
    for name, path in _stack(tmp_path) + _raw_sql_stack(tmp_path):
        scan(path, graph=g, repo=name)
    return g


def test_layers_come_from_graph_classes(tmp_path: Path) -> None:
    g = _graph(tmp_path)
    layer = architecture.classify(g)
    assert layer["api::routes.list_orders"] == "api"
    assert layer["api::models.Order"] == "data"
    assert layer["web::api.listOrders"] == "client"
    assert layer["web::Orders.Orders"] == "ui"
    assert layer["api::routes.q"] == "service"
    assert layer["svc::pay.charge"] == "integration"


def test_architecture_clusters_and_sql_tables(tmp_path: Path) -> None:
    view = architecture.build_architecture(_graph(tmp_path))
    by_id = {c["id"]: c for c in view["nodes"]}
    assert "data:table:invoices" in by_id
    assert by_id["data:table:invoices"]["layer"] == "data"
    kinds = {(e["source"], e["target"], e["kind"]) for e in view["edges"]}
    db = view["index"]["svc::db.save"]
    assert (db, "data:table:invoices", "write") in kinds
    assert (view["index"]["svc::db.load"], "data:table:invoices", "read") in kinds
    assert (view["index"]["web::api.listOrders"],
            view["index"]["api::routes.list_orders"], "http") in kinds
    assert view["symbols"]["data"] >= 2


def _orm_backend(root: Path) -> Graph:
    app = root / "be"
    app.mkdir()
    (app / "config.py").write_text("DATABASE_URL = 'postgresql+psycopg://u@h/db'\n"
                                   "TEST_URL = 'sqlite+pysqlite:///:memory:'\n")
    (app / "models.py").write_text(
        "from sqlalchemy import ForeignKey, Text\n"
        "from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship\n"
        "class Base(DeclarativeBase):\n    pass\n"
        "class Family(Base):\n"
        "    __tablename__ = 'families'\n"
        "    id: Mapped[int] = mapped_column(primary_key=True)\n"
        "    name: Mapped[str | None] = mapped_column(Text)\n"
        "class Child(Base):\n"
        "    __tablename__ = 'children'\n"
        "    id: Mapped[int] = mapped_column(primary_key=True)\n"
        "    family_id: Mapped[int] = mapped_column(\n"
        "        ForeignKey('families.id', ondelete='CASCADE'), index=True\n"
        "    )\n"
        "    family = relationship('Family')\n"
        "    def label(self):\n        x: int = 1\n        return x\n")
    (app / "schemas.py").write_text(
        "from pydantic import BaseModel\n"
        "class CamelModel(BaseModel):\n    pass\n"
        "class ChildRead(CamelModel):\n    id: int\n    name: str\n")
    (app / "routes.py").write_text(
        "from fastapi import APIRouter\n"
        "from schemas import ChildRead\n"
        "router = APIRouter()\n"
        "@router.get('/children/{cid}', response_model=ChildRead)\n"
        "def get_child(cid: int) -> ChildRead:\n    return ChildRead(id=cid, name='a')\n")
    g = Graph()
    scan(str(app), graph=g, repo="be")
    return g


def test_tables_have_columns_keys_and_a_database(tmp_path: Path) -> None:
    view = architecture.build_architecture(_orm_backend(tmp_path))
    tables = {c["table"]: c for c in view["nodes"] if c["layer"] == "data"}
    assert set(tables) == {"families", "children"}
    cols = {f["name"]: f for f in tables["children"]["fields"]}
    assert list(cols) == ["id", "family_id"]
    assert cols["id"]["pk"] and cols["family_id"]["fk"] == "families"
    edges = {(e["source"], e["target"], e["kind"]) for e in view["edges"]}
    assert (tables["children"]["id"], tables["families"]["id"], "fk") in edges

    [db] = view["databases"]
    assert db["engine"] == "PostgreSQL" and db["also"] == ["SQLite"] and db["tables"] == 2
    assert tables["children"]["db"] == db["id"]


def test_schemas_get_a_lane_and_the_routes_that_use_them(tmp_path: Path) -> None:
    g = _orm_backend(tmp_path)
    layer = architecture.classify(g)
    assert layer["be::schemas.ChildRead"] == "schema"
    assert layer["be::schemas.CamelModel"] == "schema"
    view = architecture.build_architecture(g)
    schema = next(c for c in view["nodes"] if c["layer"] == "schema")
    read = next(m for m in schema["members"] if m["label"] == "ChildRead")
    assert [f["name"] for f in read["fields"]] == ["id", "name"]
    edges = {(e["source"], e["target"], e["kind"]) for e in view["edges"]}
    assert (view["index"]["be::routes.get_child"], schema["id"], "uses") in edges


def test_repos_scanned_alone_link_once_merged(tmp_path: Path) -> None:
    from evariste.services.scanning import _merge_into

    composite = Graph()
    for name, path in _stack(tmp_path):
        alone = Graph()
        scan(path, graph=alone, repo=name)
        _merge_into(composite, alone)
    http = [(e.source, e.target) for e in composite.edges if e.kind == "calls_http"]
    assert ("web::api.listOrders", "api::routes.list_orders") in http


def test_node_detail_has_memory_links_and_impact(tmp_path: Path) -> None:
    g = _graph(tmp_path)

    class Ann:
        node_id, label, notes, source, confidence = (
            "api::routes.q", "role", "Loads every order.", "agent", 1.0)

    d = architecture.node_detail(g, "api::routes.q", [Ann()])
    assert d["annotations"][0]["notes"] == "Loads every order."
    assert [c["id"] for c in d["callers"]] == ["api::routes.list_orders"]
    assert d["models"] == {"Order": "read"}
    assert "GET /orders" in d["impact"]["routes"]


def test_links_is_callable_off_the_menu(monkeypatch) -> None:
    listed = dispatch({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, Context())
    assert "links" not in {t["name"] for t in listed["result"]["tools"]}
    called = dispatch({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                       "params": {"name": "links", "arguments": {"mode": "impact", "id": "nope"}}},
                      Context())
    assert "Unknown tool" not in json.dumps(called)
    monkeypatch.setenv("EVARISTE_TOOLS", "all")
    listed = dispatch({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}, Context())
    assert "links" in {t["name"] for t in listed["result"]["tools"]}


def test_dashboard_architecture_node_and_savings_log(client_and_key, tmp_path: Path) -> None:  # noqa: F811
    client, api_key, tid, store = client_and_key
    pid = client.post("/user/projects", headers=_h(api_key),
                      json={"name": "Shop"}).json()["id"]
    for name in ("api", "web"):
        repo = client.post("/user/repos", headers=_h(api_key), json={"name": name}).json()
        client.post(f"/user/projects/{pid}/repos/{repo['id']}", headers=_h(api_key))

    empty = client.get(f"/user/projects/{pid}/architecture", headers=_h(api_key)).json()
    assert empty["version"] is None and empty["nodes"] == []

    store.snapshots.put(tid, "shop1", _scan_workspace_to_payload(_stack(tmp_path)),
                       stream=project_stream(pid))
    arch = client.get(f"/user/projects/{pid}/architecture", headers=_h(api_key)).json()
    assert arch["version"] == "shop1"
    assert {c["layer"] for c in arch["nodes"]} >= {"api", "client", "ui", "data"}

    node = client.get(f"/user/projects/{pid}/node", headers=_h(api_key),
                      params={"id": "api::routes.list_orders"}).json()
    assert node["route"] == "GET /orders"
    assert any(h["id"] == "web::api.listOrders" for h in node["http_in"])
    assert client.get(f"/user/projects/{pid}/node", headers=_h(api_key),
                      params={"id": "nope"}).status_code == 404

    store.savings.log(tid, pid, tokens_saved=900, seconds_saved=12.5, tool_calls=4,
                      tools={"recall": 1, "inspect": 3}, question="add a field",
                      files_changed=2, nodes_touched=5, snapshot_version="shop1")
    log = client.get(f"/user/projects/{pid}/savings/log", headers=_h(api_key)).json()
    assert log[0]["tools"] == {"recall": 1, "inspect": 3}
    assert log[0]["files_changed"] == 2 and log[0]["question"] == "add a field"


def test_example_cache_keeps_sources_and_follows_edits(tmp_path: Path, monkeypatch) -> None:
    import os
    import time

    from evariste.services import example_project as ep

    src = tmp_path / "evariste-backend" / "src" / "app"
    src.mkdir(parents=True)
    (src / "db.py").write_text(
        "S = 'CREATE TABLE IF NOT EXISTS runs (id TEXT)'\n"
        "def add(c):\n    c.execute('INSERT INTO runs VALUES (1)')\n")
    cache = tmp_path / "cache.json"
    monkeypatch.setenv("EVARISTE_EXAMPLE_CACHE", str(cache))
    monkeypatch.setattr(ep, "example_root", lambda: tmp_path)

    first = ep.load_example_graph()
    assert architecture.sql_tables(ep.load_example_graph()) == {"runs"}
    assert first.sources

    old = time.time() - 60
    os.utime(cache, (old, old))
    (src / "jobs.py").write_text("def job():\n    return 1\n")
    assert any(n.endswith("jobs.job") for n in ep.load_example_graph().nodes)


def test_endpoint_contract_reads_aliased_depends_and_inherited_models(tmp_path: Path) -> None:
    """``CurrentUser = Annotated[User, Depends(get_user)]`` hides the
    Depends from the parameter; the call on the signature line still
    marks it injected. ``BillingRead`` subclasses the project's own
    base, so its fields come from the class source."""
    src = tmp_path / "billing.py"
    src.write_text(
        "from typing import Annotated\n"
        "from fastapi import APIRouter, Depends\n"
        "from pydantic import BaseModel\n"
        "router = APIRouter()\n"
        "class CamelModel(BaseModel):\n    pass\n"
        "class BillingRead(CamelModel):\n    plan: str\n    active: bool\n"
        "def get_user():\n    return 1\n"
        "def get_db():\n    return 2\n"
        "def status_for(user, db):\n    return BillingRead(plan='x', active=True)\n"
        "CurrentUser = Annotated[int, Depends(get_user)]\n"
        "@router.get('/api/billing')\n"
        "def my_billing(user: CurrentUser,\n"
        "               db=Depends(get_db)) -> BillingRead:\n"
        "    return status_for(user, db)\n")
    g = Graph()
    scan(str(src), module="billing", graph=g)
    ep = next(n for n in g.nodes.values() if n.kind == "endpoint")
    c = architecture.endpoint_contract(g, ep)
    assert c is not None
    providers = {d["provider"] for d in c["injected"]}
    assert {"get_user", "get_db"} <= providers
    assert "status_for" not in providers
    assert c["returns"] == {"model": "BillingRead", "fields": ["plan", "active"]}
    assert architecture.endpoint_contract(g, g.nodes["billing.get_db"]) is None
