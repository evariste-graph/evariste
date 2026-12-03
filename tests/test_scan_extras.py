"""Tables, fixtures, test→route links, style tokens, and tool errors."""
from __future__ import annotations

import json
from pathlib import Path

from evariste.graph.model import set_active_graph, reset_active_graph
from evariste.agent.recall import recall
from evariste.mcp.context import Context
from evariste.mcp.dispatch import dispatch
from evariste.scanner.engine import Graph, scan


def _repo(root: Path) -> Path:
    app = root / "app"
    tests = root / "tests"
    web = root / "web"
    for d in (app, tests, web):
        d.mkdir()
    (app / "__init__.py").write_text("")
    (app / "store.py").write_text(
        "SCHEMA = '''CREATE TABLE IF NOT EXISTS orders (id TEXT)'''\n"
        "def save_order(conn, i):\n"
        "    conn.execute('INSERT INTO orders VALUES (?)', (i,))\n"
        "def list_orders(conn):\n"
        "    return conn.execute(\n        'SELECT id FROM orders').fetchall()\n")
    (app / "api.py").write_text(
        "from fastapi import APIRouter\nfrom .store import list_orders\n"
        "router = APIRouter()\n"
        "@router.get('/orders/{oid}')\ndef get_order(oid: str):\n    return list_orders(None)\n")
    (tests / "test_orders.py").write_text(
        "import pytest\n"
        "@pytest.fixture\ndef client():\n    return None\n"
        "def test_get_order(client):\n"
        "    oid = 'x'\n"
        "    client.get(f'/orders/{oid}')\n"
        "    client.get('/missing')\n"
        "    'CREATE TABLE scratch (a)'\n")
    (web / "tailwind.config.ts").write_text(
        "export default {\n  theme: {\n    extend: {\n      colors: {\n"
        "        brand: {\n          accent: '#635bff',\n        },\n      },\n    },\n  },\n};\n")
    (web / "index.css").write_text(".surface {\n  @apply rounded-xl;\n}\n")
    return root


def _graph(tmp_path: Path) -> Graph:
    g = Graph()
    scan(str(_repo(tmp_path)), graph=g)
    return g


def _call(g: Graph, name: str, args: dict) -> dict:
    tok = set_active_graph(g)
    try:
        resp = dispatch({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                         "params": {"name": name, "arguments": args}}, Context())
    finally:
        reset_active_graph(tok)
    text = resp["result"]["content"][0]["text"]
    return {"error": text} if resp["result"].get("isError") else resp["result"]["structuredContent"]


def test_sql_tables_get_nodes_and_line_numbered_edges(tmp_path: Path) -> None:
    g = _graph(tmp_path)
    tables = {n.label: n for n in g.nodes.values() if n.annotation == "sql_table"}
    assert set(tables) == {"orders"}
    info = _call(g, "inspect", {"id": tables["orders"].id})["sql_table"]
    assert info["writers"] == [{"id": "app.store.save_order", "lines": [3]}]
    assert info["readers"] == [{"id": "app.store.list_orders", "lines": [6]}]


def test_tests_link_to_fixtures_routes_and_symbols(tmp_path: Path) -> None:
    g = _graph(tmp_path)
    calls = {(e.source, e.target, e.kind) for e in g.edges}
    assert ("tests.test_orders.test_get_order", "tests.test_orders.client", "call") in calls
    assert ("tests.test_orders.test_get_order", "app.api.get_order", "calls_http") in calls

    route = _call(g, "inspect", {"id": "app.api.get_order"})
    assert "http_callers" not in route
    assert route["tests"][0]["id"] == "tests.test_orders.test_get_order"
    deep = _call(g, "inspect", {"id": "app.store.list_orders"})
    assert [t["id"] for t in deep["tests"]] == ["tests.test_orders.test_get_order"]

    from evariste.analysis.mesh import _dangling_http_calls
    assert _dangling_http_calls(g) == []


def test_style_tokens_and_css_classes(tmp_path: Path) -> None:
    g = _graph(tmp_path)
    styles = {n.label: n for n in g.nodes.values()
              if n.annotation in ("style_token", "css_class")}
    assert styles["colors.brand.accent"].signature == "#635bff"
    assert "@apply rounded-xl" in styles["surface"].signature
    assert _call(g, "inspect", {"id": styles["surface"].id})["value"].startswith(".surface")


def test_tool_argument_errors_name_the_argument(tmp_path: Path) -> None:
    g = _graph(tmp_path)
    assert _call(g, "inspect", {})["error"] == (
        "inspect: missing required argument 'id'. Accepted arguments: id.")
    assert _call(g, "inspect", {"node_id": "app.api.get_order"})["route"] == "GET /orders/{oid}"
    out = _call(g, "react_hooks", {"scope": "web", "bogus": 1})
    assert out["ignored_arguments"] == ["bogus"]


def test_recall_prefers_source_over_tests(tmp_path: Path) -> None:
    g = _graph(tmp_path)
    hits = recall("get order", graph=g, root=tmp_path, stamps=[])["hits"]
    assert hits[0]["id"] == "app.api.get_order"
    asked = recall("test get order", graph=g, root=tmp_path, stamps=[])["hits"]
    assert asked[0]["id"] == "tests.test_orders.test_get_order"


def test_src_layout_absolute_imports_keep_their_edges(tmp_path: Path) -> None:
    pkg = tmp_path / "src" / "shop"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "money.py").write_text("def total():\n    return 1\n")
    (pkg / "cart.py").write_text(
        "from shop.money import total\ndef checkout():\n    return total()\n")
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_cart.py").write_text(
        "from shop import cart\ndef test_checkout():\n    assert cart.checkout() == 1\n")
    g = Graph()
    scan(str(tmp_path), graph=g)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("src.shop.cart.checkout", "src.shop.money.total") in calls
    assert ("tests.test_cart.test_checkout", "src.shop.cart.checkout") in calls
    from evariste.scanner.extras import tests_reaching
    assert [t["id"] for t in tests_reaching(g, "src.shop.money.total")] == [
        "tests.test_cart.test_checkout"]
