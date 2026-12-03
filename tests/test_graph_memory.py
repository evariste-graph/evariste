"""Source-bearing answers come from graph memory: Python HTTP clients
link to the routes they hit, ``trace`` reads stored file text when the
clone is gone, and the bridge answers file-text tools from its local
graph."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from evariste.graph.model import reset_active_graph, set_active_graph
from evariste.mcp.context import Context
from evariste.mcp.dispatch import dispatch
from evariste.mcp.transports.bridge import answer_locally, local_tool_name
from evariste.analysis.mesh import _dangling_http_calls
from evariste.scanner.engine import Graph, scan


def _write(root: Path, files: dict) -> Path:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return root


def _repo(root: Path) -> Path:
    return _write(root, {
        "app/__init__.py": "",
        "app/api.py": (
            "from fastapi import APIRouter\n"
            "router = APIRouter()\n"
            "@router.post('/v1/previews')\n"
            "def create_preview():\n    return 1\n"
            "def helper():\n    return 2\n"),
        "app/cli.py": (
            "import httpx\n"
            "from app.api import helper\n"
            "def upload(base, session, Model):\n"
            "    httpx.post(f'{base}/v1/previews', json={})\n"
            "    session.get(Model, 1)\n"
            "    httpx.get('https://api.openai.com/v1/models')\n"
            "    return helper()\n"
            "def push(client, base):\n"
            "    post_url = f'{base}/v1/previews'\n"
            "    return client.post(post_url, content=b'')\n"),
    })


def _tool(msg_name: str, args: dict) -> dict:
    return {"jsonrpc": "2.0", "id": 7, "method": "tools/call",
            "params": {"name": msg_name, "arguments": args}}


def test_python_http_client_links_to_route_and_skips_lookalikes(tmp_path: Path) -> None:
    g = Graph()
    scan(str(_repo(tmp_path)), graph=g)
    urls = [hc["url"] for hc in g.nodes["app.cli.upload"].http_calls]
    assert urls == ["/v1/previews", "/v1/models"]
    assert g.find_edge("app.cli.upload", "app.api.create_preview", "calls_http") is not None
    assert g.find_edge("app.cli.push", "app.api.create_preview", "calls_http") is not None
    assert _dangling_http_calls(g) == []


def test_trace_reads_stored_text_and_names_caller_without_it(tmp_path: Path) -> None:
    g = Graph()
    scan(str(_repo(tmp_path / "r")), graph=g)
    g.sources = {}
    shutil.rmtree(tmp_path / "r")
    tok = set_active_graph(g)
    try:
        resp = dispatch(_tool("trace", {"id": "app.api.helper"}), Context())
    finally:
        reset_active_graph(tok)
    text = resp["result"]["content"][0]["text"]
    assert "app.cli.upload" in text


def test_bridge_answers_file_text_tools_from_local_graph(tmp_path: Path) -> None:
    assert local_tool_name(_tool("get_source", {})) == "excerpt"
    assert local_tool_name(_tool("find_call_sites", {})) == "trace"
    assert local_tool_name(_tool("inspect", {})) is None
    g = Graph()
    scan(str(_repo(tmp_path)), graph=g)
    reply = answer_locally(_tool("trace", {"id": "app.api.helper"}), g)
    assert reply["id"] == 7
    body = reply["result"]["structuredContent"]
    sites = body["sites"] if isinstance(body, dict) else body
    assert any("return helper()" in (s.get("snippet") or "") for s in sites)
