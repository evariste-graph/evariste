"""Microservice mesh view and the ``mesh`` MCP tool.

Three concerns, three groups:

1. Mesh assembly over a hand-built graph — the pure functions in
   :mod:`evariste.analysis.mesh` must correctly bucket by service, filter
   intra-service edges out of ``cross_service_edges``, and detect
   dangling frontend fetches.
2. End-to-end over a real multi-service workspace scan (requires
   the TS grammar; skipped if absent) — proves the pipeline hooks
   together: ``scan(repo=…)`` → ``Node.repo`` → ``calls_http`` edges
   → ``mesh_report``.
3. The ``mesh`` MCP tool wrapper.
"""
from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Optional

import pytest

from evariste.analysis import mesh
from evariste.graph.model import Edge, Graph, Node, REPO_ID_SEP
from evariste.mcp.context import Context
from evariste.mcp.tools.analysis import tool_mesh
from evariste.scanner.engine import scan


# --------------------------------------------------------------------------- #
# Test helpers                                                                #
# --------------------------------------------------------------------------- #


def _node(**kw) -> Node:
    """Factory with defaults so tests only spell out what they test.

    ``kind=function``, ``file=/tmp/f.py``, line/end_line=1/5 are the
    sane boring defaults — override only the field under test.
    """
    kw.setdefault("label", kw["id"].rsplit(".", 1)[-1].rsplit(REPO_ID_SEP, 1)[-1])
    kw.setdefault("kind", "function")
    kw.setdefault("file", "/tmp/f.py")
    kw.setdefault("line", 1)
    kw.setdefault("end_line", 5)
    return Node(**kw)


def _write(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
    return p


# --------------------------------------------------------------------------- #
# Service bucketing (unit)                                                    #
# --------------------------------------------------------------------------- #


def test_single_repo_scan_reports_untagged_not_mesh() -> None:
    """A graph with no ``Node.repo`` tags is NOT a mesh — the view
    returns one ``<untagged>`` bucket with ``is_mesh=False`` so a
    client can degrade to the per-project tools instead."""
    g = Graph()
    g.nodes["m.a"] = _node(id="m.a")
    g.nodes["m.b"] = _node(id="m.b")
    report = mesh.mesh_report(g)
    assert report["is_mesh"] is False
    assert report["services_count"] == 1
    (svc,) = report["services"]
    assert svc["name"] == "<untagged>"
    assert svc["nodes"] == 2


def test_multi_service_scan_buckets_by_repo_tag() -> None:
    """Two ``Node.repo`` tags → two services, counted independently
    and sorted by name."""
    g = Graph()
    g.nodes["svc_api::m.handler"] = _node(
        id="svc_api::m.handler", repo="svc_api",
    )
    g.nodes["svc_api::m.ep"] = _node(
        id="svc_api::m.ep", repo="svc_api",
        kind="endpoint", route="GET /orders",
    )
    g.nodes["svc_web::ui.load"] = _node(
        id="svc_web::ui.load", repo="svc_web",
    )
    report = mesh.mesh_report(g)
    assert report["is_mesh"] is True
    assert report["services_count"] == 2
    names = [s["name"] for s in report["services"]]
    assert names == ["svc_api", "svc_web"]  # sorted
    svc_api = next(s for s in report["services"] if s["name"] == "svc_api")
    assert svc_api["endpoints"] == 1
    assert svc_api["endpoint_routes"] == ["GET /orders"]


def test_service_tag_falls_back_to_id_prefix() -> None:
    """A node missing the explicit ``repo`` field but carrying the
    ``{repo}::`` id prefix (older snapshot) still resolves to the
    right service — forward-compat for cached blobs."""
    g = Graph()
    g.nodes["legacy::m.f"] = _node(id="legacy::m.f", repo=None)
    report = mesh.mesh_report(g)
    names = [s["name"] for s in report["services"]]
    assert "legacy" in names


# --------------------------------------------------------------------------- #
# Cross-service edges + drift                                                 #
# --------------------------------------------------------------------------- #


def test_calls_http_within_single_service_is_not_cross_service() -> None:
    """``calls_http`` edge with source + target in the same service
    is intra-service, NOT reported as cross-service.  Guards against
    the mesh view mis-counting an in-process reverse-proxy call."""
    g = Graph()
    g.nodes["svc_a::ui.load"] = _node(id="svc_a::ui.load", repo="svc_a")
    g.nodes["svc_a::api.list"] = _node(
        id="svc_a::api.list", repo="svc_a",
        kind="endpoint", route="GET /x",
    )
    g.edges.append(Edge(
        source="svc_a::ui.load", target="svc_a::api.list", kind="calls_http",
    ))
    report = mesh.mesh_report(g)
    assert report["cross_service_edges"] == []


def test_cross_service_calls_http_is_captured() -> None:
    """An edge FE → BE across services shows up in
    ``cross_service_edges`` with the route carried through."""
    g = Graph()
    g.nodes["svc_web::ui.load"] = _node(id="svc_web::ui.load", repo="svc_web")
    g.nodes["svc_api::api.list"] = _node(
        id="svc_api::api.list", repo="svc_api",
        kind="endpoint", route="GET /orders",
    )
    g.edges.append(Edge(
        source="svc_web::ui.load", target="svc_api::api.list",
        kind="calls_http", call_lines=[42],
    ))
    report = mesh.mesh_report(g)
    (edge,) = report["cross_service_edges"]
    assert edge["from_service"] == "svc_web"
    assert edge["to_service"] == "svc_api"
    assert edge["route"] == "GET /orders"
    assert edge["call_lines"] == [42]


def test_dangling_fetch_without_matching_endpoint_is_reported() -> None:
    """A ``Node.http_calls`` entry with no corresponding
    ``calls_http`` edge is API drift — reported in
    ``dangling_http_calls`` with method + url + line."""
    g = Graph()
    g.nodes["svc_web::ui.load"] = _node(
        id="svc_web::ui.load", repo="svc_web",
        http_calls=[{"method": "GET", "url": "/api/orders", "line": 10}],
    )
    # No ``calls_http`` edge → the fetch is dangling.
    report = mesh.mesh_report(g)
    (drift,) = report["dangling_http_calls"]
    assert drift["from"] == "svc_web::ui.load"
    assert drift["from_service"] == "svc_web"
    assert drift["method"] == "GET"
    assert drift["url"] == "/api/orders"
    assert drift["line"] == 10


def test_matched_fetch_is_not_dangling() -> None:
    """When the ``calls_http`` linker DID match the fetch (same line),
    it must NOT also appear in ``dangling_http_calls`` — the match
    index is keyed by (source_id, line)."""
    g = Graph()
    g.nodes["svc_web::ui.load"] = _node(
        id="svc_web::ui.load", repo="svc_web",
        http_calls=[{"method": "GET", "url": "/api/orders", "line": 10}],
    )
    g.nodes["svc_api::api.list"] = _node(
        id="svc_api::api.list", repo="svc_api",
        kind="endpoint", route="GET /orders",
    )
    g.edges.append(Edge(
        source="svc_web::ui.load", target="svc_api::api.list",
        kind="calls_http", call_lines=[10],
    ))
    report = mesh.mesh_report(g)
    assert report["dangling_http_calls"] == []
    assert len(report["cross_service_edges"]) == 1


# --------------------------------------------------------------------------- #
# Topology (Mermaid-friendly)                                                 #
# --------------------------------------------------------------------------- #


def test_topology_counts_edges_per_direction() -> None:
    """Two edges from svc_web to svc_api collapse to ``count=2``.
    One in the other direction stays a separate entry — direction
    matters for arrows in the diagram."""
    g = Graph()
    for s in ("svc_web", "svc_api"):
        g.nodes[f"{s}::m.ep"] = _node(
            id=f"{s}::m.ep", repo=s, kind="endpoint", route=f"GET /{s}",
        )
    g.nodes["svc_web::ui.a"] = _node(id="svc_web::ui.a", repo="svc_web")
    g.nodes["svc_web::ui.b"] = _node(id="svc_web::ui.b", repo="svc_web")
    g.nodes["svc_api::callback"] = _node(
        id="svc_api::callback", repo="svc_api",
    )
    # Two web → api edges, one api → web.
    g.edges.extend([
        Edge(source="svc_web::ui.a", target="svc_api::m.ep", kind="calls_http"),
        Edge(source="svc_web::ui.b", target="svc_api::m.ep", kind="calls_http"),
        Edge(source="svc_api::callback", target="svc_web::m.ep", kind="calls_http"),
    ])
    topo = mesh.mesh_report(g)["topology"]
    pairs = {(e["from"], e["to"]): e["count"] for e in topo["edges"]}
    assert pairs == {
        ("svc_web", "svc_api"): 2,
        ("svc_api", "svc_web"): 1,
    }
    assert topo["nodes"] == ["svc_api", "svc_web"]


def test_topology_omits_isolated_services() -> None:
    """A service with no inter-service edges is in ``services`` but
    NOT in ``topology`` — the diagram should only show what talks."""
    g = Graph()
    g.nodes["lonely::m.f"] = _node(id="lonely::m.f", repo="lonely")
    g.nodes["chatty_a::ui.x"] = _node(id="chatty_a::ui.x", repo="chatty_a")
    g.nodes["chatty_b::api.y"] = _node(
        id="chatty_b::api.y", repo="chatty_b",
        kind="endpoint", route="GET /y",
    )
    g.edges.append(Edge(
        source="chatty_a::ui.x", target="chatty_b::api.y", kind="calls_http",
    ))
    topo = mesh.mesh_report(g)["topology"]
    assert "lonely" not in topo["nodes"]
    assert set(topo["nodes"]) == {"chatty_a", "chatty_b"}


# --------------------------------------------------------------------------- #
# Overall log verdict                                                         #
# --------------------------------------------------------------------------- #


def test_overall_verdict_is_worst_of_services() -> None:
    """A single service with a swallowed exception makes the mesh
    overall ``fail`` even when every other service is clean — right
    behaviour for a CI gate."""
    g = Graph()
    g.nodes["svc_ok::m.f"] = _node(
        id="svc_ok::m.f", repo="svc_ok",
        log_calls=[],  # scannable, no gaps
        except_blocks=[],
    )
    g.nodes["svc_broken::m.g"] = _node(
        id="svc_broken::m.g", repo="svc_broken",
        log_calls=None,
        except_blocks=[{"line": 2, "end_line": 3, "has_log": False}],
    )
    report = mesh.mesh_report(g)
    assert report["overall_log_verdict"] == "fail"
    broken = next(s for s in report["services"]
                  if s["name"] == "svc_broken")
    assert broken["log_verdict"] == "fail"
    assert broken["log_critical_gaps"] == 1


def test_overall_verdict_passes_when_services_pass() -> None:
    """All green per service → overall pass.  Guards against the
    rollup silently defaulting to warn/fail when no evidence."""
    g = Graph()
    g.nodes["svc_a::m.f"] = _node(id="svc_a::m.f", repo="svc_a")
    g.nodes["svc_b::m.g"] = _node(id="svc_b::m.g", repo="svc_b")
    report = mesh.mesh_report(g)
    assert report["overall_log_verdict"] == "pass"


# --------------------------------------------------------------------------- #
# End-to-end over a real workspace scan                                       #
# --------------------------------------------------------------------------- #


def test_end_to_end_scan_detects_cross_service_edge(tmp_path: Path) -> None:
    """Real pipeline: scan a workspace with repo=``web`` + repo=``api``,
    run mesh_report, confirm the FE fetch resolves to a cross-service
    ``calls_http`` edge AND the dangling list is empty.  Skipped
    without the TS grammar."""
    pytest.importorskip("tree_sitter_typescript")

    # Frontend (TS) — a loadOrders fetch.
    web_root = tmp_path / "web"
    _write(web_root / "src" / "api.ts", """
        export function loadOrders() {
          return fetch('/api/orders');
        }
    """)

    # Backend (Python/FastAPI) — matching endpoint.
    api_root = tmp_path / "api"
    _write(api_root / "app.py", """
        from fastapi import FastAPI

        app = FastAPI()

        @app.get("/api/orders")
        def list_orders():
            return []
    """)

    g = Graph()
    scan(str(web_root), graph=g, repo="web")
    scan(str(api_root), graph=g, repo="api")

    report = mesh.mesh_report(g)
    assert report["is_mesh"] is True
    assert {s["name"] for s in report["services"]} >= {"web", "api"}
    # The cross-service edge resolved: no drift.
    assert len(report["cross_service_edges"]) == 1
    edge = report["cross_service_edges"][0]
    assert edge["from_service"] == "web"
    assert edge["to_service"] == "api"
    assert report["dangling_http_calls"] == []


def test_end_to_end_scan_detects_drift_when_route_missing(
    tmp_path: Path,
) -> None:
    """Real pipeline, drift case: FE fetches ``/api/orders`` but BE
    only exposes ``/api/invoices``.  Dangling list must flag the
    unresolved fetch (= API-drift signal the mesh view is here for)."""
    pytest.importorskip("tree_sitter_typescript")

    web_root = tmp_path / "web"
    _write(web_root / "src" / "api.ts", """
        export function loadOrders() {
          return fetch('/api/orders');
        }
    """)
    api_root = tmp_path / "api"
    _write(api_root / "app.py", """
        from fastapi import FastAPI
        app = FastAPI()
        @app.get("/api/invoices")
        def list_invoices():
            return []
    """)
    g = Graph()
    scan(str(web_root), graph=g, repo="web")
    scan(str(api_root), graph=g, repo="api")
    report = mesh.mesh_report(g)
    assert report["cross_service_edges"] == []
    assert len(report["dangling_http_calls"]) == 1
    drift = report["dangling_http_calls"][0]
    assert drift["url"] == "/api/orders"
    assert drift["from_service"] == "web"


# --------------------------------------------------------------------------- #
# MCP tool wrapper                                                            #
# --------------------------------------------------------------------------- #


def test_mesh_mcp_tool_wraps_report(bind_graph) -> None:
    """The ``mesh`` MCP handler just adapts :func:`mesh.mesh_report`
    to the tool-call signature — contract: same output shape."""
    g = Graph()
    g.nodes["svc::m.f"] = _node(id="svc::m.f", repo="svc")
    bind_graph(g)
    out = tool_mesh({}, Context())
    assert out["services_count"] == 1
    assert out["services"][0]["name"] == "svc"
    assert out["is_mesh"] is True
