"""A browser ``new WebSocket(...)`` links to the FastAPI websocket
route it opens, the same way a ``fetch`` links to its endpoint."""
from __future__ import annotations

from pathlib import Path

from evariste.scanner.engine import Graph, scan


def test_websocket_constructor_links_to_websocket_route(tmp_path: Path) -> None:
    be = tmp_path / "be"
    fe = tmp_path / "fe"
    (be / "app").mkdir(parents=True)
    (be / "app" / "__init__.py").write_text("")
    (be / "app" / "ws.py").write_text(
        "from fastapi import APIRouter, WebSocket\n"
        "router = APIRouter()\n"
        "@router.websocket('/user/projects/{project_id}/activity')\n"
        "async def project_activity(ws: WebSocket, project_id: str):\n"
        "    await ws.accept()\n")
    fe.mkdir()
    (fe / "useActivity.ts").write_text(
        "export function useActivity(id: string, token: string) {\n"
        "  const proto = 'wss:';\n"
        "  const s = new WebSocket(\n"
        "    `${proto}//${window.location.host}/user/projects/${id}/activity?token=${token}`,\n"
        "  );\n"
        "  const t = new Map();\n"
        "  return [s, t];\n"
        "}\n")
    g = Graph()
    scan(str(be), graph=g, repo="be", languages=["python"])
    scan(str(fe), graph=g, repo="fe", languages=["ts"])
    links = [(e.source, e.target) for e in g.edges if e.kind == "calls_http"]
    assert len(links) == 1
    src, dst = links[0]
    assert src.endswith("useActivity") and dst.endswith("project_activity")
