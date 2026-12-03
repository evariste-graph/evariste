"""
Tests for the C# scanner (:mod:`evariste.scanner.languages.csharp`).

Same philosophy as :mod:`tests.test_static_java` and
:mod:`tests.test_static_ts`: drive everything through the public
:func:`evariste.scanner.engine.scan` so the per-extension dispatch is also
exercised, and assert on the public :class:`Graph` shape rather than
tree-sitter internals.

What we're checking
-------------------
* namespace → class → method qname shape
* ``contains`` edges parent → child
* intra-class ``this.Foo()`` / sibling-class ``bar.Baz()`` call edges
* ``new Foo()`` constructor calls land as call edges
* ``[HttpGet("/users")]`` emits an ``endpoint`` with route ``"GET /users"``
* class-level ``[Route("api/[controller]")]`` prefixes method routes
  with the controller name expansion applied
* file-scoped namespace (``namespace Foo.Bar;``) picks up declarations
  that follow it
* ``interface`` / ``struct`` / ``record`` register as ``class`` nodes
  (the four type-container shapes C# uses)
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

pytest.importorskip("tree_sitter")
pytest.importorskip("tree_sitter_c_sharp")

from evariste.scanner.engine import Graph, scan


def _write(p: Path, content: str) -> None:
    p.write_text(textwrap.dedent(content).lstrip("\n"))


def test_class_with_methods_emits_contains_and_call_edges(tmp_path: Path) -> None:
    _write(tmp_path / "Counter.cs", """
        namespace Example
        {
            public class Counter
            {
                private int value;
                public Counter() { this.value = 0; }
                public void Inc()
                {
                    this.value += 1;
                    this.Log();
                }
                public void Log()
                {
                    System.Console.WriteLine(this.value);
                }
            }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("cs",), external=True)
    ids = set(g.nodes)
    assert "Example" in ids
    assert "Example.Counter" in ids
    assert "Example.Counter.Inc" in ids
    assert "Example.Counter.Log" in ids
    contains = {(e.source, e.target) for e in g.edges if e.kind == "contains"}
    assert ("Example", "Example.Counter") in contains
    assert ("Example.Counter", "Example.Counter.Inc") in contains
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("Example.Counter.Inc", "Example.Counter.Log") in calls


def test_file_scoped_namespace_captures_following_declarations(tmp_path: Path) -> None:
    _write(tmp_path / "Thing.cs", """
        namespace Modern.App;

        public class Thing
        {
            public void Do() {}
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("cs",), external=True)
    assert "Modern.App" in g.nodes
    assert "Modern.App.Thing" in g.nodes
    assert "Modern.App.Thing.Do" in g.nodes


def test_object_creation_emits_call_edge(tmp_path: Path) -> None:
    _write(tmp_path / "Foo.cs", """
        namespace X;
        public class Foo {}
    """)
    _write(tmp_path / "Caller.cs", """
        namespace X;
        public class Caller
        {
            public Foo Build() { return new Foo(); }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("cs",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("X.Caller.Build", "X.Foo") in calls


def test_httpget_attribute_emits_endpoint(tmp_path: Path) -> None:
    _write(tmp_path / "UsersController.cs", """
        namespace Api;

        public class UsersController
        {
            [HttpGet("/users")]
            public string ListUsers() { return "[]"; }

            [HttpPost("/users")]
            public void CreateUser() {}
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("cs",), external=True)
    lst = g.nodes.get("Api.UsersController.ListUsers")
    cre = g.nodes.get("Api.UsersController.CreateUser")
    assert lst is not None and lst.kind == "endpoint"
    assert lst.route == "GET /users"
    assert cre is not None and cre.kind == "endpoint"
    assert cre.route == "POST /users"


def test_class_level_route_prefixes_method_routes(tmp_path: Path) -> None:
    _write(tmp_path / "OrdersController.cs", """
        namespace Api;

        [Route("api/[controller]")]
        public class OrdersController
        {
            [HttpGet]
            public string List() { return "[]"; }

            [HttpGet("{id}")]
            public string Get(int id) { return id.ToString(); }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("cs",), external=True)
    lst = g.nodes.get("Api.OrdersController.List")
    one = g.nodes.get("Api.OrdersController.Get")
    assert lst is not None and lst.kind == "endpoint"
    assert lst.route == "GET /api/orders"
    assert one is not None and one.kind == "endpoint"
    assert one.route == "GET /api/orders/{id}"


def test_interface_struct_record_all_register_as_class(tmp_path: Path) -> None:
    _write(tmp_path / "Shapes.cs", """
        namespace G;

        public interface IShape { }
        public struct Point { public int X; public int Y; }
        public record Line(Point A, Point B);
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("cs",), external=True)
    for qid in ("G.IShape", "G.Point", "G.Line"):
        node = g.nodes.get(qid)
        assert node is not None, f"missing {qid}"
        assert node.kind == "class", f"{qid} should be a class node, got {node.kind}"


def test_mixed_language_repo_produces_unified_graph(tmp_path: Path) -> None:
    """A Python caller + a C# backend in the same repo both show up on
    the graph. The agent should be able to reach from one to the other
    even though the languages don't resolve to each other's
    namespaces yet (``external=False`` prunes unresolved external
    references, so we assert both inner shapes exist)."""
    (tmp_path / "py").mkdir()
    (tmp_path / "cs").mkdir()
    _write(tmp_path / "py" / "server.py", """
        def start():
            return 42
    """)
    _write(tmp_path / "cs" / "Program.cs", """
        namespace App;
        public class Program
        {
            public static void Main() {}
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, external=True)
    assert "App" in g.nodes
    assert "App.Program" in g.nodes
    assert "App.Program.Main" in g.nodes
    # Python side still works alongside.
    assert any(nid.endswith(".start") for nid in g.nodes)
