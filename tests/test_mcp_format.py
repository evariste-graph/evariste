"""Tests for compact, repetition-free MCP tool text rendering and wire framing."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from evariste.graph.model import Graph, reset_active_graph, set_active_graph
from evariste.mcp.context import Context
from evariste.mcp.dispatch import dispatch, wire_frame
from evariste.scanner.engine import scan


def _call_wire(g: Graph, name: str, arguments: dict) -> tuple[dict, str]:
    tok = set_active_graph(g)
    try:
        resp = dispatch(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            },
            Context(),
        )
        framed = wire_frame(resp)
    finally:
        reset_active_graph(tok)
    assert "structuredContent" not in framed["result"]
    assert framed["result"]["isError"] is False
    return resp["result"]["structuredContent"], framed["result"]["content"][0]["text"]


def _sample_repo(tmp_path: Path) -> Graph:
    pkg = tmp_path / "svc"
    tests = tmp_path / "tests"
    pkg.mkdir()
    tests.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "core.py").write_text(
        textwrap.dedent(
            """
            def source_text(path: str) -> str:
                return path.strip()

            def caller_a() -> str:
                source_text("b")
                return source_text("a")

            def caller_b() -> str:
                source_text("b")
                source_text("b")
                return "ok"
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    (pkg / "api.py").write_text(
        textwrap.dedent(
            """
            from fastapi import FastAPI
            from pydantic import BaseModel
            from svc.core import caller_a

            app = FastAPI()

            class ItemIn(BaseModel):
                name: str
                note: str | None = None

            class ItemOut(BaseModel):
                id: int
                name: str

            @app.post("/items")
            def create_item(body: ItemIn) -> ItemOut:
                caller_a()
                return ItemOut(id=1, name=body.name)
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    (tests / "test_core.py").write_text(
        textwrap.dedent(
            """
            from svc.core import caller_a, caller_b

            def test_one():
                assert caller_a() == "a"

            def test_two():
                assert caller_b() == "bb"

            def test_three():
                assert caller_a() != caller_b()
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    (tests / "test_other.py").write_text(
        textwrap.dedent(
            """
            from svc.core import source_text

            def test_direct():
                assert source_text(" hi ") == "hi"
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    g = Graph()
    scan(str(tmp_path), graph=g)
    return g


def test_inspect_renders_compact_table_without_workspace_prefix_or_zero_counts(
    tmp_path: Path,
) -> None:
    g = _sample_repo(tmp_path)
    structured, text = _call_wire(g, "inspect", {"id": "svc.core.source_text"})

    # No absolute tmp_path leakage in either structured payload or wire text.
    assert str(tmp_path) not in text
    assert str(tmp_path) not in json.dumps(structured)

    # Zero counts and redundant keys never appear in wire text.
    assert "short_label" not in text
    assert "callees_count" not in text
    assert "reads_count" not in text

    # Tests render as a compact pipe table with shared folder factored out and '"' ditto.
    assert "tests (4, under tests/):" in text
    assert "| file | line | test | hops |" in text
    assert '| " |' in text
    assert "test_one" in text and "svc.tests" not in text


def test_trace_collapses_duplicate_lines_and_dittos_repeated_snippets(
    tmp_path: Path,
) -> None:
    g = _sample_repo(tmp_path)
    _, text = _call_wire(g, "trace", {"id": "svc.core.source_text"})
    assert str(tmp_path) not in text
    # caller_b invokes source_text("b") on two consecutive lines with identical text.
    assert "| lines | snippet |" in text
    assert "," in text


def test_contracts_renders_route_and_schema_tables_much_smaller_than_openapi_json(
    tmp_path: Path,
) -> None:
    g = _sample_repo(tmp_path)
    structured, text = _call_wire(g, "contracts", {"scope": "svc.api"})
    raw_json = json.dumps(structured, separators=(",", ":"))
    assert "| method | path | handler | body | response |" in text
    assert "| POST | /items | svc.api.create_item | ItemIn | ItemOut |" in text
    assert "| ItemIn | name*: string" in text
    assert len(text) < len(raw_json) * 0.75


def test_seek_excerpt_anticipate_and_react_hooks_are_compact(tmp_path: Path) -> None:
    g = _sample_repo(tmp_path)
    _, seek_txt = _call_wire(g, "seek", {"query": "source_text caller"})
    assert "| score | kind | id |" in seek_txt
    assert str(tmp_path) not in seek_txt

    _, exc_txt = _call_wire(g, "excerpt", {"id": "svc.core.source_text"})
    assert exc_txt.startswith("function svc.core.source_text @ svc/core.py:")
    assert "def source_text" in exc_txt

    _, ant_txt = _call_wire(
        g, "anticipate", {"file": "svc/core.py", "name": "helper_fn"}
    )
    assert "svc.core.helper_fn" in ant_txt
    assert "null" not in ant_txt

    _, hooks_txt = _call_wire(g, "react_hooks", {})
    assert hooks_txt == "react_hooks: 0 findings."
