"""Enforced protocol: MCP instructions, the ``flag`` tool, the audit
template, the hosted edit gate, and the dashboard endpoints for them."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from evariste.analysis import stack_audit
from evariste.agent.local import _scan_workspace_to_payload
from evariste.mcp.context import Context
from evariste.mcp.dispatch import dispatch
from evariste.mcp.menu import PROTOCOL
from evariste.services.activity import project_stream
from evariste.api.routers.agent_gateway import ProtocolGate
from evariste.scanner.engine import Graph, scan

from test_projects_api import _h, client_and_key  # noqa: F401  (fixture)


def _stack(root: Path) -> list:
    api, web = root / "api", root / "web"
    api.mkdir()
    web.mkdir()
    (api / "models.py").write_text(
        "from sqlalchemy.orm import DeclarativeBase\n"
        "class Base(DeclarativeBase):\n    pass\n"
        "class Order(Base):\n    __tablename__ = 'orders'\n"
        "class Ghost(Base):\n    __tablename__ = 'ghosts'\n")
    (api / "routes.py").write_text(
        "from fastapi import APIRouter\nfrom .models import Order\n"
        "router = APIRouter()\n"
        "def q(session):\n    return session.query(Order).all()\n"
        "@router.get('/orders')\ndef list_orders(session=None):\n    return q(session)\n"
        "@router.post('/orders')\ndef create_order(session=None):\n"
        "    o = Order()\n    session.add(o)\n    session.commit()\n    return o\n"
        "@router.get('/sync')\ndef sync(session=None):\n"
        "    session.add(Order())\n    session.commit()\n"
        "@router.delete('/orders/{id}')\ndef delete_order(id: int):\n    return None\n")
    (web / "api.ts").write_text(
        "export async function listOrders() { return fetch('/orders'); }\n"
        "export async function createOrder() { return fetch('/orders', {method: 'POST'}); }\n"
        "export async function stats() { return fetch('/stats'); }\n")
    (web / "Orders.tsx").write_text(
        "import { listOrders } from './api';\n"
        "export function Orders() { listOrders(); return null; }\n")
    return [("api", str(api)), ("web", str(web))]


def test_stack_audit_names_every_break(tmp_path: Path) -> None:
    g = Graph()
    for name, path in _stack(tmp_path):
        scan(path, graph=g, repo=name)
    report = stack_audit.run(g, "orm_api_db_front")
    chains = {c["route"]: c for c in report["chains"]}

    assert chains["GET /orders"]["models"] == {"Order": "read"}
    assert chains["GET /orders"]["ui"] == ["web::Orders.Orders"]
    assert chains["POST /orders"]["models"] == {"Order": "write"}
    assert "get_writes" in chains["GET /sync"]["breaks"]
    assert set(chains["DELETE /orders/{id}"]["breaks"]) == {
        "no_frontend_caller", "mutation_reaches_no_model"}
    kinds = {(b["kind"], b["where"]) for b in report["breaks"]}
    assert ("fetch_without_route", "GET /stats") in kinds
    assert ("model_unreached", "Ghost") in kinds
    assert report["summary"]["models"] == 2
    with pytest.raises(ValueError):
        stack_audit.run(g, "nope")


def test_initialize_sends_the_protocol() -> None:
    resp = dispatch({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                    Context())
    assert resp["result"]["instructions"] == PROTOCOL
    assert "`flag`" in PROTOCOL and "`recall`" in PROTOCOL
    assert "CHANGE MAP" in PROTOCOL and "do not Grep" in PROTOCOL
    listed = dispatch({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}, Context())
    tools = listed["result"]["tools"]
    assert [t["name"] for t in tools][0] == "recall"
    assert {"flag", "excerpt", "contracts"} <= {t["name"] for t in tools}
    assert "audit_flow" not in {t["name"] for t in tools}
    assert all("Returns:" in t["description"] for t in tools)


def _call(ctx: Context, name: str, args: dict) -> dict:
    resp = dispatch({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                     "params": {"name": name, "arguments": args}}, ctx)
    return resp


def test_flag_goes_to_the_writer_with_session_stream() -> None:
    seen = []
    ctx = Context(tenant_id="t1", stream="local:abc", snapshot_version="v1",
                  flag_writer=lambda *a: seen.append(a) or "f1")
    resp = _call(ctx, "flag", {"kind": "missing_edge", "subject": "api::routes.q",
                               "detail": "query(Order) not linked", "tool": "trace"})
    assert "error" not in resp
    assert seen == [("t1", "local:abc", "v1", {
        "kind": "missing_edge", "subject": "api::routes.q",
        "detail": "query(Order) not linked", "tool": "trace"})]

    bad = _call(ctx, "flag", {"kind": "whatever", "subject": "x"})
    assert "error" in bad or bad["result"].get("isError")


def test_flag_without_gateway_writes_locally(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    resp = _call(Context(), "flag", {"kind": "tool_gap", "subject": "audit_flow"})
    assert "error" not in resp
    line = (tmp_path / ".evariste" / "flags.jsonl").read_text().strip()
    assert json.loads(line)["subject"] == "audit_flow"


def test_gate_refuses_blind_writes_to_existing_files(tmp_path: Path) -> None:
    g = Graph()
    for name, path in _stack(tmp_path):
        scan(path, graph=g, repo=name)
    gate = ProtocolGate(g)

    refused = gate.refuse("write_file", {"path": "api/routes.py", "content": "x"})
    assert refused is not None and "protocol_step_2" in refused
    assert gate.refuse("write_file", {"path": "api/new_module.py"}) is None

    gate.saw("inspect", {"id": "api::routes.create_order"})
    assert gate.refuse("write_file", {"path": "api/routes.py"}) is None

    other = ProtocolGate(g)
    other.saw("read_file", {"path": "web/api.ts"})
    assert other.refuse("write_file", {"path": "web/api.ts"}) is None


def test_dashboard_lists_savings_flags_and_audit(client_and_key, tmp_path: Path) -> None:  # noqa: F811
    client, api_key, tid, store = client_and_key
    pid = client.post("/user/projects", headers=_h(api_key),
                      json={"name": "Shop"}).json()["id"]
    for name in ("api", "web"):
        repo = client.post("/user/repos", headers=_h(api_key), json={"name": name}).json()
        client.post(f"/user/projects/{pid}/repos/{repo['id']}", headers=_h(api_key))

    store.savings.add_turn(tid, pid, tokens_saved=1500, seconds_saved=40, tool_calls=3)
    rows = {p["id"]: p for p in client.get("/user/projects", headers=_h(api_key)).json()}
    assert rows[pid]["savings"]["tokens_saved"] == 1500

    store.flags.put(tid, kind="missing_node", subject="api::models.Order",
                   stream=project_stream(pid))
    store.flags.put(tid, kind="other", subject="elsewhere", stream="local:zzz")
    flags = client.get(f"/user/projects/{pid}/flags", headers=_h(api_key)).json()
    assert [f["subject"] for f in flags] == ["api::models.Order"]

    empty = client.get(f"/user/projects/{pid}/audit", headers=_h(api_key)).json()
    assert empty["version"] is None and empty["chains"] == []

    payload = _scan_workspace_to_payload(_stack(tmp_path))
    store.snapshots.put(tid, "shop1", payload, stream=project_stream(pid))
    audit = client.get(f"/user/projects/{pid}/audit", headers=_h(api_key)).json()
    assert audit["version"] == "shop1"
    assert {c["route"] for c in audit["chains"]} >= {"GET /orders", "POST /orders"}
    assert audit["summary"]["breaks"]["fetch_without_route"] == 1
    assert client.get(f"/user/projects/{pid}/audit?template=x",
                      headers=_h(api_key)).status_code == 400


def test_relative_imports_become_call_edges(tmp_path: Path) -> None:
    pkg = tmp_path / "app"
    (pkg / "api" / "routes").mkdir(parents=True)
    for d in (pkg, pkg / "api", pkg / "api" / "routes"):
        (d / "__init__.py").write_text("")
    (pkg / "savings.py").write_text("def credit():\n    return 1\n")
    (pkg / "api" / "util.py").write_text("def helper():\n    return 2\n")
    (pkg / "api" / "routes" / "ask.py").write_text(
        "from ...savings import credit\nfrom ..util import helper\n"
        "def ask():\n    from .. import util\n    return credit() + helper()\n")
    (pkg / "api" / "__init__.py").write_text("from .util import helper\n"
                                             "def boot():\n    return helper()\n")
    g = Graph()
    scan(str(tmp_path), graph=g)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("app.api.routes.ask.ask", "app.savings.credit") in calls
    assert ("app.api.routes.ask.ask", "app.api.util.helper") in calls
    assert ("app.api.boot", "app.api.util.helper") in calls
