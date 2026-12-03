"""Smoke tests for the AST analyzer."""

import textwrap
from pathlib import Path

from evariste.scanner.engine import Graph, scan


def test_scan_detects_functions_and_calls(tmp_path: Path) -> None:
    pkg = tmp_path / "toy"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "mod.py").write_text(textwrap.dedent("""
        def a():
            return b()

        def b():
            return 1
    """).strip())

    g = Graph()
    scan(tmp_path, graph=g)

    ids = set(g.nodes.keys())
    # Module node + two functions should all be present.
    assert "toy.mod" in ids
    assert "toy.mod.a" in ids
    assert "toy.mod.b" in ids

    # And a call edge from a -> b must have been recorded.
    assert any(e.source == "toy.mod.a" and e.target == "toy.mod.b"
               and e.kind == "call" for e in g.edges)


def test_scan_detects_fastapi_endpoint(tmp_path: Path) -> None:
    (tmp_path / "api.py").write_text(textwrap.dedent("""
        from fastapi import FastAPI
        app = FastAPI()

        @app.get("/ping")
        def ping():
            return "pong"
    """).strip())

    g = Graph()
    scan(tmp_path, graph=g)

    ping = g.nodes.get("api.ping")
    assert ping is not None
    assert ping.kind == "endpoint"
    assert ping.route == "GET /ping"


def test_scan_detects_add_api_route_handlers(tmp_path: Path) -> None:
    """``app.add_api_route(PATH, handler, methods=[...])`` has no decorator;
    the handler is still the endpoint, with the path from a constant or
    the enclosing function's parameter default."""
    (tmp_path / "mount.py").write_text(textwrap.dedent("""
        MCP_HTTP_PATH = "/v1/mcp"

        def register(app, *, path: str = MCP_HTTP_PATH):
            async def mcp_http(request):
                return None

            async def mcp_delete(request):
                return None

            app.add_api_route(path, mcp_http, methods=["POST"], include_in_schema=False)
            app.add_api_route(path, mcp_delete, methods=["DELETE"])

        def spa(app, section):
            def to_spa():
                return None
            app.add_api_route(f"/{section}", to_spa, methods=["GET"])
    """).strip())

    g = Graph()
    scan(tmp_path, graph=g)

    post = g.nodes["mount.register.mcp_http"]
    assert post.kind == "endpoint" and post.route == "POST /v1/mcp"
    assert g.nodes["mount.register.mcp_delete"].route == "DELETE /v1/mcp"
    assert g.nodes["mount.spa.to_spa"].kind == "function"


def test_scan_prepends_apirouter_prefix_to_decorator_route(tmp_path: Path) -> None:
    """``APIRouter(prefix="/user")`` should be joined with each
    decorator path so the emitted route matches the eventual *mounted*
    URL — critical for the cross-service linker, which pairs
    frontend ``fetch("/user/me")`` sites with backend routes.
    """
    (tmp_path / "api.py").write_text(textwrap.dedent("""
        from fastapi import APIRouter
        router = APIRouter(prefix="/user", tags=["u"])

        @router.get("/me")
        def read_me():
            return {}

        @router.post("/keys/revoke")
        def revoke():
            return {}

        # Index route: decorator path is "", so result = just prefix.
        @router.get("")
        def root_of_user():
            return {}
    """).strip())

    g = Graph()
    scan(tmp_path, graph=g)

    me = g.nodes.get("api.read_me")
    assert me is not None and me.route == "GET /user/me"

    rv = g.nodes.get("api.revoke")
    assert rv is not None and rv.route == "POST /user/keys/revoke"

    root = g.nodes.get("api.root_of_user")
    assert root is not None and root.route == "GET /user"


def test_scan_prepends_prefix_inside_factory_function(tmp_path: Path) -> None:
    """The ``make_router()`` factory pattern — binding
    ``router = APIRouter(prefix="/x")`` inside a function body —
    must also carry the prefix through to decorators in the same
    scope.  This is how the real ``make_user_router`` is shaped in
    the Évariste backend.
    """
    (tmp_path / "api.py").write_text(textwrap.dedent("""
        from fastapi import APIRouter

        def make_user_router():
            router = APIRouter(prefix="/user")

            @router.get("/me")
            def me():
                return {}

            return router
    """).strip())

    g = Graph()
    scan(tmp_path, graph=g)

    me = g.nodes.get("api.make_user_router.me")
    assert me is not None
    assert me.route == "GET /user/me"


def test_scan_handles_flask_blueprint_url_prefix(tmp_path: Path) -> None:
    """Flask uses ``url_prefix=`` (not ``prefix=``).  The visitor
    should accept both so Flask apps don't regress to the pre-fix
    behaviour of dropping the mount prefix.
    """
    (tmp_path / "app.py").write_text(textwrap.dedent("""
        from flask import Blueprint
        bp = Blueprint("admin", __name__, url_prefix="/admin")

        @bp.route("/users")
        def list_users():
            return "[]"
    """).strip())

    g = Graph()
    scan(tmp_path, graph=g)

    node = g.nodes.get("app.list_users")
    assert node is not None
    # Flask uses the generic ROUTE marker since it doesn't bind
    # a method on the decorator itself (methods=[...] kwarg).
    assert node.route == "ROUTE /admin/users"


def test_scan_leaves_route_bare_when_router_has_no_prefix(tmp_path: Path) -> None:
    """Backward-compat: an ``APIRouter()`` without a ``prefix=`` kwarg
    must still produce the bare decorator path.  Guards against a
    future regression where the prefix-join accidentally emits an
    empty-string prefix as e.g. ``"/me"`` -> ``"me"`` or similar.
    """
    (tmp_path / "api.py").write_text(textwrap.dedent("""
        from fastapi import APIRouter
        router = APIRouter(tags=["x"])

        @router.get("/me")
        def me():
            return {}
    """).strip())

    g = Graph()
    scan(tmp_path, graph=g)

    me = g.nodes.get("api.me")
    assert me is not None and me.route == "GET /me"


def test_scan_detects_websocket_endpoint(tmp_path: Path) -> None:
    """Regression: WebSocket routes were silently dropped before 0.4.0
    because ``_HTTP_METHODS`` only listed plain HTTP verbs."""
    (tmp_path / "ws.py").write_text(textwrap.dedent("""
        from fastapi import FastAPI, WebSocket
        app = FastAPI()

        @app.websocket("/ws/runtime")
        async def runtime_ws(socket: WebSocket):
            await socket.accept()

        # Starlette-style alternative.
        @app.websocket_route("/ws/legacy")
        async def legacy_ws(socket):
            await socket.accept()
    """).strip())

    g = Graph()
    scan(tmp_path, graph=g)

    runtime = g.nodes.get("ws.runtime_ws")
    assert runtime is not None
    assert runtime.kind == "endpoint"
    assert runtime.route == "WEBSOCKET /ws/runtime"

    legacy = g.nodes.get("ws.legacy_ws")
    assert legacy is not None
    assert legacy.kind == "endpoint"
    assert legacy.route == "WEBSOCKET_ROUTE /ws/legacy"


def test_scan_registers_module_globals(tmp_path: Path) -> None:
    """Top-level assignments should appear as ``kind='global'`` nodes
    parented to the module, with a containment edge from the module."""
    (tmp_path / "state.py").write_text(textwrap.dedent("""
        CACHE = {}
        CONFIG: dict = {"ttl": 60}
        _EVENT_LOG: list = []

        def noop():
            pass
    """).strip())

    g = Graph()
    scan(tmp_path, graph=g)

    for short in ("CACHE", "CONFIG", "_EVENT_LOG"):
        node = g.nodes.get(f"state.{short}")
        assert node is not None and node.kind == "global"
        assert node.parent == "state"
        assert any(e.source == "state" and e.target == f"state.{short}"
                   and e.kind == "contains" for e in g.edges)
    # Dunders are skipped even if present.
    (tmp_path / "meta.py").write_text("__version__ = '1.0'\n")
    g2 = Graph(); scan(tmp_path, graph=g2)
    assert "meta.__version__" not in g2.nodes


def test_scan_emits_reads_and_writes_edges(tmp_path: Path) -> None:
    """Function that reads ``CONFIG`` and writes ``CACHE`` should get
    one ``reads`` edge and one ``writes`` edge — not a ``call`` edge."""
    (tmp_path / "m.py").write_text(textwrap.dedent("""
        CONFIG = {"x": 1}
        CACHE = {}

        def lookup(key):
            CACHE[key] = CONFIG.get(key)
            return CACHE.get(key)
    """).strip())

    g = Graph()
    scan(tmp_path, graph=g)

    kinds = {(e.source, e.target, e.kind) for e in g.edges}
    assert ("m.lookup", "m.CONFIG", "reads")  in kinds
    assert ("m.lookup", "m.CACHE",  "reads")  in kinds
    assert ("m.lookup", "m.CACHE",  "writes") in kinds
    # No spurious call edges to a global node.
    assert ("m.lookup", "m.CONFIG", "call") not in kinds


def test_scan_respects_local_shadow(tmp_path: Path) -> None:
    """If a function assigns to a name matching a module global without
    ``global NAME``, the name is a local — no global edges should fire."""
    (tmp_path / "s.py").write_text(textwrap.dedent("""
        COUNT = 0

        def bump():
            COUNT = 5
            return COUNT
    """).strip())

    g = Graph()
    scan(tmp_path, graph=g)

    kinds = {(e.source, e.target, e.kind) for e in g.edges}
    assert ("s.bump", "s.COUNT", "reads")  not in kinds
    assert ("s.bump", "s.COUNT", "writes") not in kinds


def test_scan_global_declaration_emits_write_edge(tmp_path: Path) -> None:
    """Explicit ``global NAME`` un-shadows: stores now count as writes."""
    (tmp_path / "g.py").write_text(textwrap.dedent("""
        COUNTER = 0

        def inc():
            global COUNTER
            COUNTER += 1
            return COUNTER
    """).strip())

    g = Graph()
    scan(tmp_path, graph=g)

    kinds = {(e.source, e.target, e.kind) for e in g.edges}
    assert ("g.inc", "g.COUNTER", "writes") in kinds
    # AugAssign also reads, so we expect both edges.
    assert ("g.inc", "g.COUNTER", "reads")  in kinds


def test_scan_ignores_nested_function_globals(tmp_path: Path) -> None:
    """A nested ``def`` inside ``outer`` that touches ``SEEN`` should
    produce edges from ``inner``, not from ``outer``."""
    (tmp_path / "n.py").write_text(textwrap.dedent("""
        SEEN = set()

        def outer(x):
            def inner(y):
                return SEEN
            return inner(x)
    """).strip())

    g = Graph()
    scan(tmp_path, graph=g)

    kinds = {(e.source, e.target, e.kind) for e in g.edges}
    # outer should NOT read SEEN directly — only inner does.
    assert ("n.outer", "n.SEEN", "reads") not in kinds
    assert ("n.outer.inner", "n.SEEN", "reads") in kinds


def test_scan_extracts_pydantic_fields(tmp_path: Path) -> None:
    """Classes that inherit ``BaseModel`` (by name) should carry a
    ``fields`` list with the top-level ``AnnAssign`` declarations."""
    (tmp_path / "models.py").write_text(textwrap.dedent("""
        from pydantic import BaseModel

        class User(BaseModel):
            id: int
            name: str
            email: str = None

        class NotAModel:
            '''Plain class — no fields metadata expected.'''
            x: int = 0
    """).strip())

    g = Graph()
    scan(tmp_path, graph=g)

    user = g.nodes["models.User"]
    assert user.fields is not None
    assert [f["name"] for f in user.fields] == ["id", "name", "email"]
    assert user.fields[0]["annotation"] == "int"
    assert user.fields[2]["default"] == "None"

    # Regular classes don't get fields metadata.
    plain = g.nodes["models.NotAModel"]
    assert plain.fields is None


def test_scan_detects_pydantic_via_attribute_base(tmp_path: Path) -> None:
    """``class X(pydantic.BaseModel)`` should match just like ``class X(BaseModel)``."""
    (tmp_path / "dot.py").write_text(textwrap.dedent("""
        import pydantic

        class Item(pydantic.BaseModel):
            sku: str
            qty: int = 1
    """).strip())

    g = Graph()
    scan(tmp_path, graph=g)

    item = g.nodes["dot.Item"]
    assert item.fields is not None
    assert [f["name"] for f in item.fields] == ["sku", "qty"]


def test_scan_qualifies_same_module_classmethod_calls(tmp_path: Path) -> None:
    """Regression: ``Pipeline.from_config(...)`` must resolve to
    ``module.Pipeline.from_config`` so call edges attach to the method
    node (classmethod roots were previously left unqualified)."""
    (tmp_path / "pipeline.py").write_text(textwrap.dedent("""
        class Pipeline:
            @classmethod
            def from_config(cls, source):
                return cls._normalize(source)

            @classmethod
            def _normalize(cls, source):
                return source

        def run_pipeline_from_config(source):
            return Pipeline.from_config(source)
    """).strip())

    g = Graph()
    scan(tmp_path, graph=g)

    method = "pipeline.Pipeline.from_config"
    assert method in g.nodes
    edges = {(e.source, e.target, e.kind) for e in g.edges}
    assert ("pipeline.run_pipeline_from_config", method, "call") in edges
    assert ("pipeline.Pipeline.from_config", "pipeline.Pipeline._normalize", "call") in edges


def test_scan_skips_frontend_build(tmp_path: Path) -> None:
    """Deploy copies Vite's dist into ``frontend-build``. Scanning that
    bundle duplicates every dashboard fetch and floods dust."""
    built = tmp_path / "deploy" / "fly" / "frontend-build" / "assets"
    built.mkdir(parents=True)
    (built / "index.js").write_text("export function minifiedBundle() { return 1 }\n")
    src = tmp_path / "src"
    src.mkdir()
    (src / "app.py").write_text("def hello():\n    return 1\n")
    g = Graph()
    scan(tmp_path, graph=g)
    ids = " ".join(g.nodes)
    assert "hello" in ids
    assert "frontend-build" not in ids
    assert "minifiedBundle" not in ids
