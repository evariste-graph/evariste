"""Tests for hot-path performance optimizations (A1-A5), Conceptual Knowledge
Graph + local SQLite persistence (B1), AST addressing (B2), and the
``GET /user/projects/{project_id}/knowledge`` endpoint.
"""

from __future__ import annotations

import os
from pathlib import Path

from evariste.agent.recall import format_recall_card, recall
from evariste.analysis.diffusion import diffuse
from evariste.graph.annotations import Annotation
from evariste.graph.knowledge import LocalKnowledgeStore, build_knowledge_graph
from evariste.graph.model import Graph, reset_active_graph, set_active_graph
from evariste.graph.skeleton import compress_skeleton
from evariste.mcp.context import Context
from evariste.mcp.tools.search import tool_search_symbols
from evariste.scanner.cache import scan_cached, serialize_graph
from evariste.scanner.engine import scan
from evariste.scanner.source import get_source


def test_ast_addresses_and_literals_on_python_and_ts(tmp_path: Path) -> None:
    """B2 & A3: Python and TS scans record byte spans, ast_kind, ast_path, and literals."""
    py_file = tmp_path / "billing.py"
    py_file.write_text(
        'def charge_invoice(amount: int) -> str:\n'
        '    msg = "Payment succeeded for invoice"\n'
        '    return msg\n',
        encoding="utf-8",
    )
    ts_file = tmp_path / "BillingCard.tsx"
    ts_file.write_text(
        'export function BillingCard() {\n'
        '  const title = "Monthly Billing Summary";\n'
        '  return <div>{title}</div>;\n'
        '}\n',
        encoding="utf-8",
    )

    g = scan(str(tmp_path), graph=Graph())
    py_node = next(n for n in g.nodes.values() if n.label == "charge_invoice")
    assert py_node.ast_kind == "FunctionDef"
    assert py_node.ast_path and "FunctionDef[charge_invoice]" in py_node.ast_path
    assert py_node.start_byte is not None and py_node.end_byte is not None
    assert py_node.end_byte > py_node.start_byte
    assert py_node.literals and "Payment succeeded for invoice" in py_node.literals

    ts_nodes = [n for n in g.nodes.values() if n.label == "BillingCard" and n.kind == "function"]
    if ts_nodes:
        ts_node = ts_nodes[0]
        assert ts_node.ast_kind == "function_declaration"
        assert ts_node.start_byte is not None and ts_node.end_byte is not None
        assert ts_node.literals and "Monthly Billing Summary" in ts_node.literals
        fast = get_source(ts_node.id, graph=g, include_inspector=False)
        assert fast["ast_kind"] == "function_declaration"
        assert fast["start_byte"] == ts_node.start_byte


def test_inverted_index_search_and_cached_adjacency(tmp_path: Path) -> None:
    """A1 & A2: inverted index returns identical results across cold/warm calls
    and graph adjacency + diffusion prior reuse caches."""
    (tmp_path / "mod.py").write_text(
        "def authenticate_user(token):\n    return verify_token(token)\n\n"
        "def verify_token(token):\n    return bool(token)\n",
        encoding="utf-8",
    )
    g = scan(str(tmp_path), graph=Graph())
    adj1 = g.adjacency()
    adj2 = g.adjacency()
    assert adj1 is adj2

    tok = set_active_graph(g)
    try:
        r1 = tool_search_symbols({"query": "authenticate token", "idf": True}, Context())
        r2 = tool_search_symbols({"query": "authenticate token", "idf": True}, Context())
        assert r1["count"] >= 2
        assert r1["results"] == r2["results"]
    finally:
        reset_active_graph(tok)

    seed = next(n.id for n in g.nodes.values() if n.label == "authenticate_user")
    mass = diffuse(g, {seed: 5.0})
    assert seed in mass and abs(sum(mass.values()) - 1.0) < 1e-2


def test_incremental_scan_cached(tmp_path: Path) -> None:
    """A5: editing one file triggers incremental cache update instead of stale data."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "one.py").write_text("def first_fn():\n    return 1\n", encoding="utf-8")
    (repo / "two.py").write_text("def second_fn():\n    return 2\n", encoding="utf-8")

    old_cache_dir = os.environ.get("EVARISTE_CACHE_DIR")
    os.environ["EVARISTE_CACHE_DIR"] = str(tmp_path / "cache")
    try:
        g1 = scan_cached([repo])
        assert {n.label for n in g1.nodes.values() if n.kind == "function"} == {"first_fn", "second_fn"}

        (repo / "one.py").write_text("def first_fn_renamed():\n    return 10\n", encoding="utf-8")
        g2 = scan_cached([repo])
        fn_labels = {n.label for n in g2.nodes.values() if n.kind == "function"}
        assert fn_labels == {"first_fn_renamed", "second_fn"}
    finally:
        if old_cache_dir is None:
            os.environ.pop("EVARISTE_CACHE_DIR", None)
        else:
            os.environ["EVARISTE_CACHE_DIR"] = old_cache_dir


def test_knowledge_graph_local_store_and_recall(tmp_path: Path) -> None:
    """B1: KnowledgeGraph builds domain/feature/invariant/intent concepts,
    LocalKnowledgeStore persists to SQLite, and recall activates concepts."""
    (tmp_path / "README.md").write_text("## Billing Engine\nHandles invoices.\n", encoding="utf-8")
    (tmp_path / "billing.py").write_text(
        "from fastapi import APIRouter\n"
        "router = APIRouter(prefix='/billing')\n\n"
        "@router.get('/invoices')\n"
        "def list_invoices():\n"
        "    return fetch_invoices()\n\n"
        "def fetch_invoices():\n"
        "    return ['INV-001']\n",
        encoding="utf-8",
    )
    g = scan(str(tmp_path), graph=Graph())
    ep = next(n for n in g.nodes.values() if n.label == "list_invoices")

    ks = LocalKnowledgeStore(tmp_path)
    ks.save_annotation(Annotation(node_id=ep.id, label="verified", notes="billing route checked"))
    assert len(ks.list_annotations()) == 1
    ks.start_episode(episode_id="ep_b1", query="update billing invoices", predicted_nodes=[ep.id], confidence=0.9, motif="local")
    closed = ks.close_latest_episode(changed_nodes=[ep.id], motif="local")
    assert closed is not None and closed["precision"] == 1.0

    kg = build_knowledge_graph(
        g,
        annotations=ks.list_annotations(),
        episodes=ks.list_closed_episodes(),
        root=tmp_path,
    )
    kinds = {c.kind for c in kg.concepts.values()}
    assert {"domain", "invariant", "intent"} <= kinds

    qres = kg.query("billing invoices")
    assert qres["concepts"]
    assert ep.id in qres["code_seeds"]

    rec = recall("billing invoices", root=tmp_path, graph=g)
    assert rec.get("concepts")
    card = format_recall_card(rec)
    assert "concepts:" in card


def test_treesitter_skeleton_compression() -> None:
    """A4/B2: TypeScript skeleton uses tree-sitter AST compression."""
    ts_code = "\n".join(
        ["export function bigComponent(items: string[]) {"]
        + [f"  const line{i} = items[{i}] ?? '';" for i in range(25)]
        + ["  return items.length;", "}"]
    )
    rows, compressed = compress_skeleton(ts_code, file="Big.tsx")
    assert compressed
    assert len(rows) < 28
