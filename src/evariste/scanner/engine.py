"""Static call-graph extraction via the ``ast`` module.

The idea: walk every ``.py`` file in the target path, and for each
function / method, collect the *names* it calls. Python is dynamic, so
we can't resolve every call perfectly — but for typical project code
(same module, ``from x import y`` imports, and decorator-based routes),
an AST pass gets us ~90% of the useful graph without ever importing a
single user module (zero side-effects, zero risk).

The result is exposed through :func:`scan`, which merges its output into
the module-level :data:`GRAPH` dict that :mod:`evariste.api` serves.
"""

from __future__ import annotations

import ast
import contextvars as _contextvars
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

# The dataclasses and the active-graph context var live in the leaf
# :mod:`evariste.graph.model`; import them from there, not from here.
from evariste.graph.model import (
    Edge,
    GRAPH,
    Graph,
    Node,
    REPO_ID_SEP,
)
from evariste.scanner import resolution
from evariste.scanner.patterns import detect_patterns

# FastAPI / Flask / Starlette decorator attrs we recognize as route endpoints.
# Includes WebSocket decorators (`@app.websocket("/ws")`,
# `@router.websocket_route("/ws")`) so live channels show up in the graph too.
# Keeping this as a plain tuple makes it trivial for contributors to extend.
_HTTP_METHODS = (
    "get", "post", "put", "patch", "delete", "options", "head",
    "websocket", "websocket_route",
    # FastAPI's catch-all verb decorator. The live preview proxy uses
    # this so one function can forward GET/POST/HMR through localhost.
    "api_route",
)




# --------------------------------------------------------------------------- #
# Per-request annotation index (petit poucet / Phase 1)                       #
# --------------------------------------------------------------------------- #
# Parallel to :data:`_active_graph`. The MCP WS handshake derives the
# label set once when the tenant's snapshot is loaded, drops the
# resulting ``{node_id: [Annotation, ...]}`` index into this contextvar,
# and tool handlers (``brief`` / ``inspect``) pick it up via
# :func:`current_annotations`. Doing the derivation at bind-time (one
# pass over the Graph) is cheap enough that we don't bother caching
# across reconnects; doing it at handler-time would either repeat work
# on every call or require an out-of-band cache keyed by graph identity.
#
# The default is an empty dict rather than ``None`` so handlers that
# query it never need a null-check — ``current_annotations().get(id, [])``
# always works.

_active_annotations: _contextvars.ContextVar[Dict[str, List["Annotation"]]] = (   # noqa: F821
    _contextvars.ContextVar("evariste_active_annotations", default={})
)


def current_annotations() -> Dict[str, List["Annotation"]]:                      # noqa: F821
    """Return the per-node annotation index bound to the current
    execution context, or an empty dict in single-tenant / un-bound
    deployments.

    The return value is the *same dict* that was passed to
    :func:`set_active_annotations` — callers must not mutate it.
    Reads (``.get(node_id, [])``) are safe.
    """
    return _active_annotations.get()


def set_active_annotations(
    index: Dict[str, List["Annotation"]],                                        # noqa: F821
) -> _contextvars.Token:
    """Bind ``index`` (typically the output of
    :func:`evariste.graph.annotations.index_by_node`) as the active per-node
    annotation lookup for the current execution context.

    Returns a token usable with :func:`reset_active_annotations`.
    Callers should always pair set/reset in a try/finally so an
    exception in tool dispatch can't leak labels across tenants.
    """
    return _active_annotations.set(index)


def reset_active_annotations(token: _contextvars.Token) -> None:
    _active_annotations.reset(token)


# --------------------------------------------------------------------------- #
# Per-request edge-annotation index                                           #
# --------------------------------------------------------------------------- #
# Parallel of the node index above, keyed by the composite edge
# identity ``(source_id, target_id, edge_kind)``. One per
# connection, bound at WS-handshake time, read by the ``trace`` /
# ``callers`` / ``callees`` tools when they want to attach
# ``annotations: [...]`` to each site.
#
# Keep the shape identical to the node-side one (``Dict[key, List[...]]``)
# so handlers can share the same "best-effort lookup, fall back to
# []" pattern. The key is a 3-tuple of strings; TypedDict would be
# tidier but requires 3.10+ typing imports and buys nothing at
# runtime (contextvars don't enforce the generic parameter).

_active_edge_annotations: _contextvars.ContextVar[
    Dict[tuple, List["EdgeAnnotation"]]                                          # noqa: F821
] = _contextvars.ContextVar(
    "evariste_active_edge_annotations", default={},
)


def current_edge_annotations() -> Dict[tuple, List["EdgeAnnotation"]]:          # noqa: F821
    """Return the per-edge annotation index bound to the current
    context, or an empty dict in un-bound deployments.

    Key: ``(source_id, target_id, edge_kind)`` — same tuple shape
    :func:`evariste.graph.annotations.index_edge_annotations_by_endpoint`
    produces. Callers that lookup should use
    ``.get((src, tgt, kind), [])`` so an un-annotated edge yields
    ``[]`` without a null-check.
    """
    return _active_edge_annotations.get()


def set_active_edge_annotations(
    index: Dict[tuple, List["EdgeAnnotation"]],                                 # noqa: F821
) -> _contextvars.Token:
    """Bind an edge-annotation index as the active lookup for the
    current execution context.  Returns a token to pair with
    :func:`reset_active_edge_annotations` in a try/finally."""
    return _active_edge_annotations.set(index)


def reset_active_edge_annotations(token: _contextvars.Token) -> None:
    _active_edge_annotations.reset(token)


# --------------------------------------------------------------------------- #
# AST visitor                                                                 #
# --------------------------------------------------------------------------- #


_DI_MARKERS = frozenset({"Depends", "Security"})
# Observation bucket holding one shape dict per call site.
_SITES = "__sites__"
_ROUTER_CTORS = frozenset({"APIRouter", "FastAPI", "Router"})


class _Visitor(ast.NodeVisitor):
    """Collects functions, classes, and their call sites for one file.

    The tricky part is *name resolution*: when we see ``foo(1)`` inside
    ``bar``, we want to turn ``foo`` into a fully-qualified target id. We
    do a best-effort pass by tracking ``import`` statements encountered
    earlier in the same module — good enough for a viz, and has zero
    runtime cost.
    """

    def __init__(self, module_qname: str, file_path: str, graph: Graph,
                 source_bytes: Optional[bytes] = None):
        from evariste.scanner.ast_utils import build_line_byte_offsets
        self.module = module_qname
        self.file = file_path
        self.graph = graph
        self._line_offsets = build_line_byte_offsets(source_bytes) if source_bytes is not None else None
        # Stack of enclosing scope ids (module.ClassName.method ...).
        self._scope: List[str] = [module_qname]
        # Local import map: "short name" -> "fully.qualified.name".
        self._imports: Dict[str, str] = {}
        # Module-level assigned names (``CONFIG = ...``, ``counter: int = 0``).
        # Populated by ``visit_Module``'s pre-pass so that per-function
        # read/write emission can match against it without needing a
        # second scan.
        self._globals: Set[str] = set()
        # FastAPI/Flask router variables → the URL prefix they mount at.
        # Populated by ``_register_router_bindings`` during the module
        # pre-pass.  Looked up in ``_extract_route`` so that a route
        # declared as ``@router.get("/me")`` on a ``router = APIRouter(
        # prefix="/user")`` is reported as ``GET /user/me`` — matching
        # the eventual mounted path and letting the cross-service
        # linker join it to a frontend ``fetch("/user/me")``.
        #
        # Scope is intentionally module-local: a nested ``make_router()``
        # function that returns an APIRouter is harder to track
        # statically and would need interprocedural analysis.  For the
        # ~95% case where the router is a module-level singleton the
        # simple mapping is enough.
        self._router_prefixes: Dict[str, str] = {}
        # ``router = APIRouter(dependencies=[Depends(x)])`` → providers
        # every endpoint on that router runs first.
        self._router_deps: Dict[str, List[str]] = {}
        # ``app.add_api_route(path, handler, methods=[...])`` → handler
        # name → ``"POST /v1/mcp"``. No decorator marks these handlers.
        self._imperative_routes: Dict[str, str] = {}
        self._local_strings: Dict[tuple, ast.AST] = {}
        # (function, name) → class the name holds, from a parameter
        # annotation or ``x = Cls(...)``, so ``store.repos.create()``
        # resolves to ``Store.create_repo``.
        self._local_types: Dict[tuple, str] = {}
        # ``id()`` of the AST nodes that name a callee, so the name in
        # ``f()`` is a call and not also a ``refs`` use of ``f``.
        self._callee_parts: Set[int] = set()
        # Register the module itself as a compound (container) node.
        graph.add_node(Node(id=module_qname, label=module_qname.split(".")[-1],
                            kind="module", file=file_path))
        # Module-level docstring is set later in ``visit_Module`` once we
        # have the parsed ``ast.Module`` node in hand.

    # ---- pre-pass: collect module-level globals ------------------------- #

    def visit_Module(self, node: ast.Module) -> None:
        # Capture the module docstring so the skeleton view can show
        # "what does this file do?" without anyone reading it.
        mod_node = self.graph.nodes.get(self.module)
        if mod_node is not None and mod_node.docstring is None:
            mod_node.docstring = _short_doc(node)
        # Two-phase visit: first harvest module-level assignments so they
        # exist as ``global`` nodes when we start walking function bodies.
        # Without this pre-pass, a function defined *before* the global
        # it reads (valid Python — module body runs top-to-bottom) would
        # miss the edge because ``self._globals`` would still be empty
        # at the point we visit the function.
        for stmt in node.body:
            if isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    self._register_global_target(tgt, stmt.lineno, annotation=None)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                self._register_global(stmt.target.id, stmt.lineno,
                                      annotation=unparse_safe(stmt.annotation))
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                # ``counter += 1`` at module level — rare, but still a global.
                self._register_global(stmt.target.id, stmt.lineno, annotation=None)
        # Record ``router = APIRouter(prefix="/x")`` and
        # ``bp = Blueprint(…, url_prefix="/x")`` *inside* module-level
        # function bodies too — ``make_user_router()`` is a very common
        # FastAPI pattern.  The pre-pass runs before ``generic_visit``
        # descends into function bodies, so the mapping is in place by
        # the time ``visit_FunctionDef`` reads it.
        self._register_router_bindings(node.body)
        self._imperative_routes = _imperative_routes(node)
        self.generic_visit(node)

    def _register_router_bindings(self, body: List[ast.stmt]) -> None:
        """Walk ``body`` looking for router-construction assignments.

        Matches both module-level ``router = APIRouter(prefix="/x")``
        and the ``make_router()`` factory pattern where the assignment
        lives inside a function body:

        .. code-block:: python

            def make_user_router():
                router = APIRouter(prefix="/user")   # ← we want this
                @router.get("/me")
                def me(): ...
                return router

        Nested-function bodies are walked recursively because that's
        where the common FastAPI factory pattern puts the binding; we
        stop at ``ClassDef`` boundaries (a class body with a method
        that re-uses the name ``router`` is a different scope).
        """
        for stmt in body:
            # ``name = APIRouter(prefix="/x", …)``
            if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)):
                prefix = _router_prefix_from_call(stmt.value)
                if prefix is not None:
                    self._router_prefixes[stmt.targets[0].id] = prefix
            # ``name: APIRouter = APIRouter(prefix="/x")``
            elif (isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.value is not None):
                prefix = _router_prefix_from_call(stmt.value)
                if prefix is not None:
                    self._router_prefixes[stmt.target.id] = prefix
            # Recurse into function bodies (the ``make_user_router()``
            # case).  ``If`` / ``Try`` / ``With`` are also legitimate
            # containers in some codebases — the extra walk cost is
            # trivial compared to the AST traversal we're already doing.
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef,
                                   ast.If, ast.Try, ast.With, ast.AsyncWith,
                                   ast.For, ast.AsyncFor, ast.While)):
                self._register_router_bindings(stmt.body)
                # ``If`` carries an ``orelse`` arm too.
                orelse = getattr(stmt, "orelse", None)
                if orelse:
                    self._register_router_bindings(orelse)

    def _register_global_target(self, tgt: ast.AST, line: int,
                                annotation: Optional[str]) -> None:
        """Handle the various Assign LHS shapes: ``x = ...``, ``x, y = ...``,
        ``[x, y] = ...``. Only ``Name`` targets qualify as globals;
        subscript / attribute writes (``OBJ.x = ...``) are ignored."""
        if isinstance(tgt, ast.Name):
            self._register_global(tgt.id, line, annotation=annotation)
        elif isinstance(tgt, (ast.Tuple, ast.List)):
            for elt in tgt.elts:
                self._register_global_target(elt, line, annotation=None)

    def _register_global(self, name: str, line: int, *,
                         annotation: Optional[str]) -> None:
        # Dunders (``__all__``, ``__version__``) are almost always noise
        # for code-graph purposes — they're rarely read from inside
        # functions, and when they are it's usually plumbing. Skip them.
        if name.startswith("__") and name.endswith("__"):
            return
        qname = f"{self.module}.{name}"
        # Name already claimed by an import / function / class at this
        # scope — don't create a global node that shadows it.
        if qname in self.graph.nodes:
            return
        if name in self._imports:
            return
        self.graph.add_node(Node(
            id=qname, label=name, kind="global",
            file=self.file, line=line, parent=self.module,
            annotation=annotation,
        ))
        self.graph.add_edge(Edge(source=self.module, target=qname, kind="contains"))
        self._globals.add(name)

    # ---- scope helper ----------------------------------------------------- #

    @property
    def _current(self) -> str:
        return self._scope[-1]

    # ---- imports ---------------------------------------------------------- #

    def visit_Import(self, node: ast.Import) -> None:
        # ``import foo.bar as baz`` -> {"baz": "foo.bar"} (or "foo.bar": "foo.bar")
        for alias in node.names:
            self._imports[alias.asname or alias.name.split(".")[0]] = alias.name
            if self._current == self.module and alias.asname:
                self.graph._reexports.setdefault(self.module, {})[alias.asname] = alias.name
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        # ``from foo.bar import baz`` -> {"baz": "foo.bar.baz"}
        base = node.module or ""
        if node.level:
            # ``from ..pkg import x`` is relative to this module's package:
            # a module ``a.b.c`` drops ``level`` parts, a package
            # ``__init__`` one fewer (it already is the package).
            parts = self.module.split(".")
            drop = node.level - (1 if str(self.file).endswith("__init__.py") else 0)
            anchor = ".".join(parts[: len(parts) - drop]) if drop else self.module
            base = ".".join(p for p in (anchor, base) if p)
        for alias in node.names:
            local = alias.asname or alias.name
            self._imports[local] = f"{base}.{alias.name}" if base else alias.name
            if self._current == self.module and alias.name != "*":
                self.graph._reexports.setdefault(self.module, {})[local] = self._imports[local]
        self.generic_visit(node)

    # ---- definitions ------------------------------------------------------ #

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        qname = f"{self._current}.{node.name}"
        # Pydantic v1/v2 detection by *name* — zero-import, fragile only
        # if someone aliases ``BaseModel`` (rare in practice). When we
        # find a match we extract the class body's ``AnnAssign`` lines
        # as model fields so the inspector can show the full shape
        # (``event: Literal['login']``, ``user_id: int``, ...).
        pydantic_fields: Optional[List[dict]] = None
        if _inherits_basemodel(node):
            pydantic_fields = _extract_model_fields(node)
        from evariste.scanner.ast_utils import (
            build_ast_path,
            extract_python_literals,
            python_byte_span,
        )
        start_b, end_b = python_byte_span(node, self._line_offsets)
        ast_kind = type(node).__name__
        self.graph.add_node(Node(
            id=qname, label=node.name, kind="class",
            file=self.file, line=node.lineno,
            end_line=getattr(node, "end_lineno", None),
            parent=self._current,
            fields=pydantic_fields,
            signature=_class_bases(node),
            docstring=_short_doc(node),
            decorators=_decorator_names(node),
            start_byte=start_b,
            end_byte=end_b,
            ast_kind=ast_kind,
            ast_path=build_ast_path(self._scope, ast_kind, node.name),
            literals=extract_python_literals(node),
        ))
        self.graph.add_edge(Edge(source=self._current, target=qname, kind="contains"))
        self._scope.append(qname)
        try:
            self.generic_visit(node)
        finally:
            self._scope.pop()

    # Both ``def`` and ``async def`` funnel through this same handler to
    # avoid duplicating 25 lines of logic.
    def _handle_function(self, node: ast.AST, is_async: bool) -> None:
        name = node.name                                # type: ignore[attr-defined]
        qname = f"{self._current}.{name}"
        kind = "function"
        route: Optional[str] = None

        # Detect "@app.get('/path')" style decorators -> mark as endpoint.
        # Pass the router-prefix map so decorators of the form
        # ``@router.get("/me")`` on a router bound with
        # ``APIRouter(prefix="/user")`` produce ``GET /user/me``, which
        # is the path the frontend actually fetches.
        for deco in getattr(node, "decorator_list", []):
            route_info = _extract_route(deco, self._router_prefixes)
            if route_info is not None:
                kind = "endpoint"
                route = route_info
                break
        if route is None and name in self._imperative_routes:
            kind = "endpoint"
            route = self._imperative_routes[name]

        # Walk the function body once to collect log-call sites + the
        # except-block map used by the ``logs`` MCP tool.  We do this
        # *before* ``generic_visit`` descends because the sub-walk
        # ignores nested defs (which get visited independently and
        # record their own log calls), while a shared walk would
        # mis-attribute a nested helper's logs to its enclosing fn.
        from evariste.scanner.ast_utils import (
            build_ast_path,
            extract_python_literals,
            python_byte_span,
        )
        log_calls, except_blocks = _scan_log_sites(node)
        start_b, end_b = python_byte_span(node, self._line_offsets)
        ast_kind = type(node).__name__
        self.graph.add_node(Node(id=qname, label=name, kind=kind,
                                 file=self.file, line=node.lineno,
                                 end_line=getattr(node, "end_lineno", None),
                                 parent=self._current, route=route,
                                 signature=_function_signature(node),
                                 docstring=_short_doc(node),
                                 decorators=_decorator_names(node),
                                 params=_extract_params(node),
                                 log_calls=log_calls,
                                 except_blocks=except_blocks,
                                 start_byte=start_b,
                                 end_byte=end_b,
                                 ast_kind=ast_kind,
                                 ast_path=build_ast_path(self._scope, ast_kind, name),
                                 literals=extract_python_literals(node)))
        self.graph.add_edge(Edge(source=self._current, target=qname, kind="contains"))
        self._note_dependencies(node, qname)
        # Side-effect edges: every read/write of a module global inside
        # this function's body shows up as a coloured edge on the graph
        # (``reads`` / ``writes``). Users asked for a visible cue that
        # ``log_event`` in handler X mutates the ``_event_log`` list —
        # this is it. Done *before* ``generic_visit`` so the walk below
        # still sees the function body naturally.
        self._emit_global_refs(node, qname)
        args = node.args  # type: ignore[attr-defined]
        for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
            cls = self._class_ref(a.annotation)
            if cls:
                self._local_types[(qname, a.arg)] = cls
        self._scope.append(qname)
        try:
            self.generic_visit(node)
        finally:
            self._scope.pop()

    # ---- FastAPI dependency injection ------------------------------------ #

    def _di_provider(self, call: ast.Call) -> Optional[str]:
        """``Depends(get_db)`` / ``fastapi.Security(auth)`` → the provider id.

        ``Depends()`` with no argument (class-as-dependency) returns None:
        the provider is the annotation's type, which is already a plain
        reference elsewhere.
        """
        f = call.func
        marker = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
        if marker not in _DI_MARKERS:
            return None
        arg = call.args[0] if call.args else next(
            (k.value for k in call.keywords if k.arg == "dependency"), None)
        if not isinstance(arg, (ast.Name, ast.Attribute)):
            return None
        target = self._resolve_call(arg)
        return self._qualify_call_target(target) if target else None

    def _providers_in(self, expr: Optional[ast.AST]) -> List[str]:
        if expr is None:
            return []
        found = [self._di_provider(c) for c in ast.walk(expr) if isinstance(c, ast.Call)]
        return [p for p in dict.fromkeys(found) if p]

    def _add_di_edge(self, source: str, provider: str, line: int) -> None:
        self.graph.add_edge(Edge(source=source, target=provider, kind="call",
                                 call_lines=[line]))
        if provider not in self.graph.nodes:
            self.graph.add_node(Node(id=provider, label=provider.split(".")[-1],
                                     kind="function"))

    def _note_dependencies(self, fn: ast.AST, qname: str) -> None:
        """Link a function to what FastAPI injects into it.

        Inline ``Depends(x)`` in defaults, annotations and decorators is
        caught by :meth:`visit_Call`. Two shapes need help here: endpoints
        on a router built with ``dependencies=[...]``, and parameters typed
        with a module-level alias (``user: AdminUser``), which may live in
        another file and are resolved after the scan.
        """
        for deco in getattr(fn, "decorator_list", []):
            f = deco.func if isinstance(deco, ast.Call) else None
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                for p in self._router_deps.get(f.value.id, []):
                    self._add_di_edge(qname, p, deco.lineno)
        args = fn.args  # type: ignore[attr-defined]
        for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
            if a.annotation is None:
                continue
            for sub in ast.walk(a.annotation):
                if isinstance(sub, (ast.Name, ast.Attribute)):
                    ref = self._resolve_call(sub)
                    if ref:
                        self.graph._di_uses.append((qname, ref, a.lineno))

    def _note_module_assign(self, target: ast.AST, value: Optional[ast.AST]) -> None:
        if self._current != self.module or not isinstance(target, ast.Name):
            return
        providers = self._providers_in(value)
        if not providers:
            return
        f = value.func if isinstance(value, ast.Call) else None
        ctor = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
        if ctor in _ROUTER_CTORS:
            self._router_deps[target.id] = providers
        else:
            self.graph._di_aliases[f"{self.module}.{target.id}"] = providers

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) == 1:
            self._note_module_assign(node.targets[0], node.value)
            self._note_local_string(node.targets[0], node.value)
            value = node.value
            if (isinstance(value, ast.IfExp) and isinstance(value.body, ast.Call)
                    and isinstance(value.orelse, ast.Call)
                    and ast.dump(value.body.func) == ast.dump(value.orelse.func)):
                value = value.body  # ``Store(p) if p else Store()``
            if isinstance(value, ast.Call):
                self._note_local_type(node.targets[0], value.func)
                self._note_field_type(node.targets[0], value.func)
        self.generic_visit(node)

    def _note_field_type(self, target: ast.AST, type_ref: ast.AST) -> None:
        """``self.users = UserRepository(db)`` in a method, or ``users: UserRepository``
        in a class body: remember the field's class for chained calls."""
        if isinstance(target, ast.Attribute) and getattr(target.value, "id", None) == "self":
            owner, name = self._enclosing_class_qname(), target.attr
        elif isinstance(target, ast.Name) and getattr(
                self.graph.nodes.get(self._current), "kind", None) in ("class", "module"):
            # A module's ``BUS = ActivityBus()`` is a field of the module.
            owner, name = self._current, target.id
        else:
            return
        cls = self._class_ref(type_ref)
        if owner and cls:
            self.graph._field_types.setdefault(owner, {})[name] = self._qualify_call_target(cls)

    def _class_ref(self, ann: Optional[ast.AST]) -> Optional[str]:
        """The class an annotation names: ``Store``, ``Optional[Store]``,
        ``Store | None``, ``Annotated[Store, Depends(...)]``. Only
        capitalised names count, so ``str`` and ``dict`` never do."""
        if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
            try:
                ann = ast.parse(ann.value, mode="eval").body
            except SyntaxError:
                return None
        if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
            sides = [s for s in (ann.left, ann.right)
                     if not (isinstance(s, ast.Constant) and s.value is None)]
            return self._class_ref(sides[0]) if len(sides) == 1 else None
        if isinstance(ann, ast.Subscript):
            outer = ann.value.attr if isinstance(ann.value, ast.Attribute) else getattr(ann.value, "id", None)
            if outer not in ("Optional", "Annotated"):
                return None
            inner = ann.slice
            if isinstance(inner, ast.Tuple) and inner.elts:
                inner = inner.elts[0]
            return self._class_ref(inner)
        if isinstance(ann, (ast.Name, ast.Attribute)):
            last = ann.id if isinstance(ann, ast.Name) else ann.attr
            if last.lstrip("_")[:1].isupper():
                return self._resolve_call(ann)
        return None

    def _note_local_type(self, target: ast.AST, ctor: ast.AST) -> None:
        if self._current == self.module or not isinstance(target, ast.Name):
            return
        key = (self._current, target.id)
        cls = self._class_ref(ctor)
        if cls:
            self._local_types[key] = cls
        else:
            self._local_types.pop(key, None)

    def _note_local_string(self, target: ast.AST, value: Optional[ast.AST]) -> None:
        """``url = f"{base}/v1/scan"`` inside a function, kept so a later
        ``client.post(url)`` can be read as an HTTP call."""
        if self._current == self.module or not isinstance(target, ast.Name):
            return
        key = (self._current, target.id)
        if isinstance(value, (ast.Constant, ast.JoinedStr)) and (
                not isinstance(value, ast.Constant) or isinstance(value.value, str)):
            self._local_strings[key] = value
        else:
            self._local_strings.pop(key, None)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._note_module_assign(node.target, node.value)
        self._note_field_type(node.target, node.annotation)
        if self._current != self.module and isinstance(node.target, ast.Name):
            cls = self._class_ref(node.annotation)
            if cls:
                self._local_types[(self._current, node.target.id)] = cls
        self.generic_visit(node)

    # ---- global reads / writes inside a function ------------------------- #

    def _emit_global_refs(self, fn: ast.AST, fn_qname: str) -> None:
        """Walk ``fn``'s body once and emit a ``reads``/``writes`` edge
        for each Name that refers to a module-level global.

        Python's scoping rule: assigning to a bare name inside a function
        makes it a local for the *whole* function unless ``global NAME``
        is declared. So a function that assigns ``counter = 5`` locally
        isn't writing to ``counter`` — it's shadowing it. We respect
        that: any name locally stored in the function body is excluded
        from global-edge emission, except when explicitly re-exposed
        with ``global NAME``.
        """
        if not self._globals:
            return
        body = fn.body  # type: ignore[attr-defined]
        args = fn.args  # type: ignore[attr-defined]

        # Locals: params + anything assigned somewhere inside the body.
        local_stores: Set[str] = set()
        for a in list(args.args) + list(args.kwonlyargs) + list(args.posonlyargs):
            local_stores.add(a.arg)
        local_stores.update(a.arg for a in (args.vararg, args.kwarg) if a)
        globals_declared: Set[str] = set()
        # Collect stores + ``global`` declarations without descending
        # into nested ``def``/``class`` — those have their own scopes
        # and will be visited as independent functions later.
        for sub in _iter_same_scope(body):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                local_stores.add(sub.id)
            elif isinstance(sub, ast.Global):
                globals_declared.update(sub.names)
            elif isinstance(sub, ast.arg):
                local_stores.add(sub.arg)
        effective_locals = local_stores - globals_declared

        # Emit edges. De-dup (function, target, kind) but accumulate
        # line numbers so the inspector can list every reference site.
        #
        # Subtle: Python's AST treats ``CACHE[key] = value`` as a Load
        # on ``CACHE`` (to fetch the dict) + an implicit ``__setitem__``
        # call. Users intuitively read that as a *write* — the global's
        # state is mutating, which is exactly the side-effect we want
        # to surface. So we scan separately for ``Subscript``/
        # ``Attribute`` nodes in Store context and promote their
        # innermost Name read to a write edge.
        read_lines:  Dict[str, List[int]] = {}
        write_lines: Dict[str, List[int]] = {}
        mutated_name_ids: Set[int] = set()
        for sub in _iter_same_scope(body):
            if isinstance(sub, (ast.Subscript, ast.Attribute)) \
                    and isinstance(sub.ctx, ast.Store):
                root = _innermost_name(sub)
                if (root is not None and root.id in self._globals
                        and root.id not in effective_locals):
                    write_lines.setdefault(root.id, []).append(sub.lineno)
                    # Remember this Name instance so we don't also log
                    # it as a plain "reads" below.
                    mutated_name_ids.add(id(root))
        for sub in _iter_same_scope(body):
            if not isinstance(sub, ast.Name):
                continue
            name = sub.id
            if name not in self._globals:
                continue
            if name in effective_locals:
                # Shadowed — references in this function are to a local.
                continue
            if id(sub) in mutated_name_ids:
                continue  # already attributed as a write via subscript
            if isinstance(sub.ctx, ast.Load):
                read_lines.setdefault(name, []).append(sub.lineno)
            elif isinstance(sub.ctx, ast.Store):
                write_lines.setdefault(name, []).append(sub.lineno)

        for name, lines in read_lines.items():
            self.graph.add_edge(Edge(
                source=fn_qname, target=f"{self.module}.{name}",
                kind="reads", call_lines=lines,
            ))
        for name, lines in write_lines.items():
            self.graph.add_edge(Edge(
                source=fn_qname, target=f"{self.module}.{name}",
                kind="writes", call_lines=lines,
            ))

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._handle_function(node, is_async=False)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._handle_function(node, is_async=True)

    # ---- call sites ------------------------------------------------------- #

    def _typed_name(self, name: str) -> Optional[str]:
        """Class of ``name`` in this scope or, as a closure, an enclosing function's."""
        typed = self._local_types.get((self._current, name))
        for s in reversed(self._scope[:-1]):
            if typed or s == self.module:
                break
            n = self.graph.nodes.get(s)
            if n is None or n.kind != "class":
                typed = self._local_types.get((s, name))
        return typed

    def _enclosing_class_qname(self) -> Optional[str]:
        """Innermost enclosing class for the current scope (for ``cls.``)."""
        for s in reversed(self._scope[:-1]):
            n = self.graph.nodes.get(s)
            if n is not None and n.kind == "class":
                return s
        return None

    def _qualify_call_target(self, target: str) -> str:
        """Turn same-module ``Class.method`` into ``module.Class.method``.

        :meth:`_resolve_call` leaves the root unqualified on attribute
        chains (``Pipeline.from_config``) while definitions are stored as
        ``module.Class.method`` — without this, callers/callees edges miss.
        """
        if not target or target in self.graph.nodes:
            return target
        if "." not in target:
            return target
        head, rest = target.split(".", 1)
        local = f"{self.module}.{head}"
        n = self.graph.nodes.get(local)
        if n is not None and (n.kind == "class" or (
                n.kind == "global" and head in self.graph._field_types.get(self.module, {}))):
            return f"{local}.{rest}"
        return target

    def _local_url_args(self, call: ast.Call) -> Dict[int, ast.AST]:
        """Positional args of ``call`` that name a local string."""
        out: Dict[int, ast.AST] = {}
        for i, a in enumerate(call.args[:2]):
            if isinstance(a, ast.Name):
                v = self._local_strings.get((self._current, a.id))
                if v is not None:
                    out[i] = v
        return out

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            from evariste.scanner.extras import note_string
            note_string(self.graph, self._current, node.value, node.lineno)

    def visit_Call(self, node: ast.Call) -> None:
        if self._current != self.module:
            from evariste.graph.annotations import is_test_file
            from evariste.scanner.extras import runtime_http_call, test_http_call
            hc = (test_http_call(node) if is_test_file(self.file)
                  else runtime_http_call(node, self._local_url_args(node)))
            if hc:
                owner = self.graph.nodes.get(self._current)
                if owner is not None:
                    owner.http_calls = (owner.http_calls or []) + [hc]
        if self._current != self.module:
            provider = self._di_provider(node)
            if provider:
                self._add_di_edge(self._current, provider, node.lineno)
        target = self._resolve_call(node.func)
        if target and target.startswith("cls."):
            enc = self._enclosing_class_qname()
            if enc:
                target = f"{enc}.{target[4:]}"
        if target:
            target = self._qualify_call_target(target)
        if target and self._current != self.module:
            # Only record calls that happen inside a function/method, not
            # top-level module code (too noisy, rarely interesting).
            self.graph.add_edge(Edge(
                source=self._current, target=target, kind="call",
                call_lines=[node.lineno],
            ))
            # Ensure the target exists in the graph even if we never see its
            # definition (external libs, dynamically-imported names, ...).
            if target not in self.graph.nodes:
                self.graph.add_node(Node(id=target, label=target.split(".")[-1],
                                         kind="function"))
            # Capture literal arguments at this call site so a post-scan
            # pass can fold them into the callee's ``params.observed``
            # set. We only stash *literal* values — expressions are
            # tossed because their runtime value depends on state we
            # can't reason about statically. Positional args land
            # under their positional index (``"#0"``, ``"#1"``, ...);
            # the post-pass resolves them to parameter names by looking
            # at the callee's declared signature.
            obs = self.graph._observations.setdefault(target, {})
            # The shape of this call, so a parameter can tell "every
            # caller passes True" apart from "one caller passes True and
            # three rely on the default".
            site: Dict[str, Any] = {"pos": 0, "kw": [], "star": False, "dynamic": []}
            for i, a in enumerate(node.args):
                if isinstance(a, ast.Starred):
                    site["star"] = True
                    break
                site["pos"] = i + 1
                lit = _literal_repr(a)
                if lit is not None:
                    obs.setdefault(f"#{i}", []).append(lit)
                else:
                    site["dynamic"].append(f"#{i}")
            for kw in node.keywords:
                if kw.arg is None:
                    # ``f(**kwargs)`` — can't attribute to a named param.
                    site["star"] = True
                    continue
                site["kw"].append(kw.arg)
                lit = _literal_repr(kw.value)
                if lit is not None:
                    obs.setdefault(kw.arg, []).append(lit)
                else:
                    site["dynamic"].append(kw.arg)
            obs.setdefault(_SITES, []).append(site)  # type: ignore[arg-type]
        elif target:
            # Module-level code runs on import (``main()`` under ``__main__``).
            self.graph.add_edge(Edge(source=self._current, target=target,
                                     kind="refs", call_lines=[node.lineno]))
        part: ast.AST = node.func
        while isinstance(part, ast.Attribute):
            self._callee_parts.add(id(part))
            part = part.value
        self._callee_parts.add(id(part))
        self.generic_visit(node)

    # ---- functions used as values ---------------------------------------- #

    def _note_ref(self, node: ast.AST) -> None:
        """``handler=tool_x``, ``Depends(get_db)``, ``main()`` under
        ``if __name__ == "__main__"``: a ``refs`` edge keeps them off ``dust``.
        Edges to anything but a scanned function or class are dropped after
        the scan (:func:`_keep_resolved_refs`)."""
        if id(node) in self._callee_parts or not isinstance(
                getattr(node, "ctx", None), ast.Load):
            return
        target = self._resolve_call(node)
        if target:
            self.graph.add_edge(Edge(source=self._current, target=self._qualify_call_target(target),
                                     kind="refs", call_lines=[node.lineno]))

    def visit_Name(self, node: ast.Name) -> None:
        self._note_ref(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._note_ref(node)
        root: ast.AST = node
        while isinstance(root, ast.Attribute):
            root = root.value
        if not isinstance(root, ast.Name):
            self.generic_visit(node)

    # ---- name-resolution helper ------------------------------------------ #

    def _resolve_call(self, func: ast.AST) -> Optional[str]:
        """Best-effort conversion of an AST callee into a qualified id."""
        if isinstance(func, ast.Name):
            # ``foo()`` — check imports, else assume same module.
            return self._imports.get(func.id, f"{self.module}.{func.id}")
        if isinstance(func, ast.Attribute):
            # ``a.b.c()`` — walk the attribute chain left-to-right.
            parts: List[str] = []
            cur: ast.AST = func
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                typed = self._typed_name(cur.id)
                if cur.id == "self":
                    typed = self._enclosing_class_qname()
                if typed:
                    # ``store.users.get`` → ``<Store>.users.get``; the field
                    # hops are resolved after the scan (_resolve_inherited_methods).
                    return ".".join([self._qualify_call_target(typed)] + list(reversed(parts)))
                root = self._imports.get(cur.id, cur.id)
                return ".".join([root] + list(reversed(parts)))
        return None


def _innermost_name(node: ast.AST) -> Optional[ast.Name]:
    """Peel off ``Subscript``/``Attribute`` wrappers to find the root
    ``Name``. ``CACHE[key].state`` → the ``CACHE`` Name node. Returns
    None if the root isn't a bare name (e.g. ``get_cache()[key]``)."""
    cur: ast.AST = node
    while isinstance(cur, (ast.Subscript, ast.Attribute)):
        cur = cur.value
    return cur if isinstance(cur, ast.Name) else None


# --------------------------------------------------------------------------- #
# Log-call detection (feeds the ``logs`` MCP tool via Node.log_calls /        #
# Node.except_blocks — logic layer in :mod:`evariste.analysis.log_coverage`).          #
# --------------------------------------------------------------------------- #

# Methods we recognise on a logger-like receiver.  ``exception`` is
# included because ``logger.exception(...)`` is the stdlib convention
# for logging an active exception from inside an ``except:`` block —
# the single most useful signal when hunting swallowed errors.
_LOG_METHOD_NAMES: frozenset = frozenset({
    "debug", "info", "warning", "warn", "error", "exception",
    "critical", "fatal", "log",
})

# Names that strongly suggest the receiver is a logger.  Match is on
# the leftmost ``Name`` of a dotted chain so ``self.logger.info(...)``
# resolves (left = ``self``, hop over to the ``.logger`` attribute).
_LOGGER_RECEIVER_NAMES: frozenset = frozenset({
    "logger", "log", "logging", "LOG", "LOGGER", "_log", "_logger",
})

# Bare function names that count as "output goes somewhere observable".
# ``print``/``pprint`` are not real logs, but they *are* better than
# silent — the detector treats them as "weak coverage": they prevent
# the ``silent_hot_path`` gap but trigger a note in the summary.
_LOG_FUNCTION_NAMES: frozenset = frozenset({
    "print", "pprint",
})


def _classify_log_call(call: ast.Call) -> Optional[str]:
    """Return the normalised log level if ``call`` is a logging call.

    Three accepted shapes:

    1. ``logger.info(...)`` / ``log.error(...)`` / ``LOGGER.debug(...)``
       — ``func`` is an :class:`ast.Attribute` whose leftmost ``Name``
       is in :data:`_LOGGER_RECEIVER_NAMES`.
    2. ``self.log.warning(...)`` / ``self._logger.info(...)`` —
       receiver chain starts with ``self`` and the next hop is a
       conventional logger name.
    3. ``print(...)`` / ``pprint(...)`` — bare ``Name`` call.

    Returns None for everything else so a stray ``user.info(...)``
    on a model object doesn't inflate the coverage number.
    """
    func = call.func
    if isinstance(func, ast.Attribute) and func.attr in _LOG_METHOD_NAMES:
        root: ast.AST = func.value
        # Walk the attribute chain to its leftmost Name.
        while isinstance(root, ast.Attribute):
            root = root.value
        if isinstance(root, ast.Name) and root.id in _LOGGER_RECEIVER_NAMES:
            return "warning" if func.attr == "warn" else func.attr
        # ``self.<logger>.<method>`` — only accept when the parent
        # attribute (``self.<X>``) is a conventional logger name.
        if isinstance(root, ast.Name) and root.id == "self":
            parent = func.value
            if (isinstance(parent, ast.Attribute)
                    and parent.attr in _LOGGER_RECEIVER_NAMES):
                return "warning" if func.attr == "warn" else func.attr
    if isinstance(func, ast.Name) and func.id in _LOG_FUNCTION_NAMES:
        return "print"
    return None


class _LogWalker(ast.NodeVisitor):
    """Collect log-call sites + except-block coverage for ONE function.

    Scoping: refuses to descend into nested ``def``/``class``/
    ``lambda`` so a helper closure's logs don't get attributed to its
    enclosing function.  Those nested nodes will be visited
    independently by :class:`_Visitor` and keep their own
    ``log_calls`` list.
    """

    def __init__(self) -> None:
        self.log_calls: List[Dict[str, Any]] = []
        self.except_blocks: List[Dict[str, Any]] = []
        self._except_depth = 0

    # Boundary — nested scopes own their own log sites.
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:        # noqa: N802
        return

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        return

    def visit_ClassDef(self, node: ast.ClassDef) -> None:              # noqa: N802
        return

    def visit_Lambda(self, node: ast.Lambda) -> None:                  # noqa: N802
        return

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:    # noqa: N802
        """Record whether any log call fired inside this handler.

        We count ``has_log`` by snapshotting the running log-call
        total before/after the recursive visit — simpler than carrying
        a per-handler set and robust to nested ``try:`` inside the
        handler body (those count because they're still "within" the
        outer except).
        """
        start = len(self.log_calls)
        self._except_depth += 1
        try:
            self.generic_visit(node)
        finally:
            self._except_depth -= 1
        self.except_blocks.append({
            "line": node.lineno,
            "end_line": getattr(node, "end_lineno", node.lineno),
            "has_log": len(self.log_calls) > start,
        })

    def visit_Call(self, node: ast.Call) -> None:                      # noqa: N802
        level = _classify_log_call(node)
        if level is not None:
            self.log_calls.append({
                "line": node.lineno,
                "level": level,
                "in_except": self._except_depth > 0,
            })
        self.generic_visit(node)


def _scan_log_sites(
    fn: ast.AST,
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[List[Dict[str, Any]]]]:
    """Walk one function's body and return ``(log_calls, except_blocks)``.

    Returns ``(None, None)`` for functions with no logs *and* no
    excepts — keeps serialized ``Node`` dicts small (the common case
    is a leaf helper with neither).
    """
    walker = _LogWalker()
    for stmt in getattr(fn, "body", []):
        walker.visit(stmt)
    log_calls = walker.log_calls or None
    except_blocks = walker.except_blocks or None
    return log_calls, except_blocks


def _iter_same_scope(body: List[ast.AST]) -> Iterable[ast.AST]:
    """Yield every node reachable from ``body`` that belongs to the
    *same* function scope — i.e. don't descend into nested ``def``,
    ``async def``, ``class``, or ``lambda`` bodies.

    We need this for global-reference analysis: if ``foo`` has a nested
    ``bar`` that reads ``CONFIG``, that's bar's edge, not foo's. A plain
    ``ast.walk`` would attribute bar's globals to foo. Hence the manual
    traversal with a boundary check at the node level — hitting a new
    scope means we neither yield it nor walk into its children.
    """
    stack: List[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef, ast.Lambda)):
            # Nested scope: its variable references belong to *it*, not
            # to the enclosing function. Skip the whole subtree.
            continue
        yield node
        for child in ast.iter_child_nodes(node):
            stack.append(child)


# --------------------------------------------------------------------------- #
# Pydantic model detection                                                    #
# --------------------------------------------------------------------------- #

# Bases we recognise as "this class is a Pydantic model" without ever
# importing the user's code. Keeping it a frozenset makes the check
# O(1) and trivial to extend (e.g. if someone wires in dataclass-like
# names, they can add them here).
_BASEMODEL_NAMES = frozenset({"BaseModel", "RootModel", "GenericModel"})


def _inherits_basemodel(cls: ast.ClassDef) -> bool:
    """Return True if ``cls`` names BaseModel in its bases.

    Heuristic by *name only* — we can't (and don't want to) import to
    resolve ``from pydantic import BaseModel``. Matches both
    ``class X(BaseModel)`` and ``class X(pydantic.BaseModel)``.
    False positives are vanishingly rare and harmless: the worst case
    is we surface fields for a class whose base happens to share the
    name.
    """
    for base in cls.bases:
        if isinstance(base, ast.Name) and base.id in _BASEMODEL_NAMES:
            return True
        if isinstance(base, ast.Attribute) and base.attr in _BASEMODEL_NAMES:
            return True
    return False


def _extract_model_fields(cls: ast.ClassDef) -> List[dict]:
    """Collect top-level ``AnnAssign`` lines as Pydantic fields.

    Returns ``[{"name": ..., "annotation": ..., "default": ...}]``. We
    skip entries that look like nested ``Config`` classes or
    ``model_config = ...`` plumbing — users care about the data shape,
    not the framework switches.
    """
    fields: List[dict] = []
    skip_names = {"model_config", "Config", "__abstract__"}
    for stmt in cls.body:
        if not isinstance(stmt, ast.AnnAssign):
            continue
        if not isinstance(stmt.target, ast.Name):
            continue
        name = stmt.target.id
        if name in skip_names or name.startswith("_"):
            continue
        fields.append({
            "name": name,
            "annotation": unparse_safe(stmt.annotation),
            "default": unparse_safe(stmt.value),
            "line": stmt.lineno,
        })
    return fields


def _short_doc(node: ast.AST, max_chars: int = 200) -> Optional[str]:
    """Return the first paragraph of ``ast.get_docstring(node)``, truncated.

    The skeleton view shows one line per symbol, so we only need the
    first useful sentence/clause. ``ast.get_docstring`` already strips
    the surrounding indent. We collapse internal whitespace runs to
    single spaces so a 5-line docstring still fits in ~200 chars."""
    raw = ast.get_docstring(node, clean=True) if hasattr(node, "body") else None
    if not raw:
        return None
    # Take the first paragraph (split on blank lines), then squeeze ws.
    first = raw.split("\n\n", 1)[0].strip()
    first = " ".join(first.split())
    if len(first) > max_chars:
        first = first[: max_chars - 1] + "…"
    return first


def _function_signature(node: ast.AST) -> Optional[str]:
    """Format a function's argument list + return annotation as text.

    Uses ``ast.unparse`` on the args node when available — produces
    ``(self, x: int = 5, *, flag: bool = False) -> str`` style
    output. Falls back to ``None`` on any failure (we never want a
    skeleton tool to crash because one weird AST shape couldn't
    unparse).
    """
    try:
        args = node.args                                  # type: ignore[attr-defined]
        sig = "(" + ast.unparse(args) + ")"
        ret = getattr(node, "returns", None)
        if ret is not None:
            sig += " -> " + ast.unparse(ret)
        return sig
    except Exception:
        return None


def _literal_repr(node: ast.AST) -> Optional[str]:
    """Return ``repr(value)`` if ``node`` is a Python literal AST node,
    else ``None``. We only capture literals — expressions like ``foo()``
    or ``CONFIG["k"]`` are skipped because their *value* depends on
    runtime state and there's no honest answer for the static graph.

    Handles: numbers, strings, booleans, None, simple lists/tuples/sets/
    dicts of literals, and ``ast.Constant`` (which 3.8+ uses for all
    primitive constants). The recursion is bounded by the AST depth, so
    a deeply-nested literal (rare in real code) won't blow the stack.
    """
    if isinstance(node, ast.Constant):
        return repr(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        # ``-5`` parses as ``UnaryOp(USub, Constant(5))``; treat as literal.
        inner = _literal_repr(node.operand)
        if inner is None:
            return None
        # ``-(-5)`` and similar weirdness still serialize correctly via
        # eval-able prefix; we don't need to be smart about double-neg.
        return f"-{inner}"
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        items = [_literal_repr(e) for e in node.elts]
        if any(it is None for it in items):
            return None
        joined = ", ".join(items)  # type: ignore[arg-type]
        if isinstance(node, ast.List):
            return f"[{joined}]"
        if isinstance(node, ast.Set):
            return "{" + joined + "}" if items else "set()"
        return f"({joined},)" if len(items) == 1 else f"({joined})"
    if isinstance(node, ast.Dict):
        keys = [_literal_repr(k) for k in node.keys if k is not None]
        vals = [_literal_repr(v) for v in node.values]
        if any(k is None for k in keys) or any(v is None for v in vals):
            return None
        return "{" + ", ".join(f"{k}: {v}" for k, v in zip(keys, vals)) + "}"
    return None


def _extract_params(fn: ast.AST) -> Dict[str, dict]:
    """Pull every parameter's ``annotation`` + literal ``default`` from
    a function/method AST. ``observed`` starts empty and gets merged
    in by ``_merge_observations`` after the whole scan finishes."""
    args = fn.args  # type: ignore[attr-defined]
    out: Dict[str, dict] = {}

    # ``args.defaults`` aligns with the *trailing* positional args
    # (``args.args[-len(defaults):]``); ``kwonlyargs`` use
    # ``kw_defaults`` slot-for-slot, where ``None`` means "no default".
    pos_args = list(args.posonlyargs) + list(args.args)
    n_defaults = len(args.defaults)
    pos_default_start = len(pos_args) - n_defaults
    for i, a in enumerate(pos_args):
        default_repr: Optional[str] = None
        if i >= pos_default_start:
            default_repr = _literal_repr(args.defaults[i - pos_default_start])
        out[a.arg] = {
            "annotation": unparse_safe(a.annotation) if a.annotation else None,
            "default": default_repr,
            "observed": [],
        }
    for a, d in zip(args.kwonlyargs, args.kw_defaults):
        default_repr = _literal_repr(d) if d is not None else None
        out[a.arg] = {
            "annotation": unparse_safe(a.annotation) if a.annotation else None,
            "default": default_repr,
            "observed": [],
        }
    # vararg / kwarg are unusual call shapes we don't try to track —
    # ``*args`` and ``**kwargs`` rarely have one canonical literal value.
    return out


def _decorator_names(node: ast.AST) -> List[str]:
    """Return decorator strings, e.g. ``["dataclass",
    "app.get('/path')", "abstractmethod"]``. Falls back to ``""`` for
    decorators that fail to unparse."""
    out: List[str] = []
    for d in getattr(node, "decorator_list", []):
        try:
            out.append(ast.unparse(d))
        except Exception:
            out.append("")
    return out


def _class_bases(node: ast.ClassDef) -> Optional[str]:
    """``(BaseFilter, Mixin)`` — the bases as written, then class keywords
    (``table=True``, ``metaclass=M``) that change what the class is. ``None``
    for ``object``-only inheritance so the skeleton stays short."""
    if not node.bases and not node.keywords:
        return None
    try:
        parts = [ast.unparse(b) for b in node.bases]
        parts += [f"{k.arg}={ast.unparse(k.value)}" for k in node.keywords if k.arg]
    except Exception:
        return None
    return "(" + ", ".join(parts) + ")"


def unparse_safe(node: Optional[ast.AST]) -> Optional[str]:
    """``ast.unparse`` with a swallow-everything guard. Only used for
    presentation — a None return just means "we couldn't reconstitute
    the source text", not a real error."""
    if node is None:
        return None
    try:
        return ast.unparse(node)
    except Exception:
        return None


def _extract_route(
    deco: ast.AST,
    router_prefixes: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Return a label like ``"GET /users"`` for FastAPI/Flask-style decorators.

    When ``router_prefixes`` is provided and the decorator's receiver
    (the thing before the ``.get``/``.post``/…) is a bound router with
    a known prefix, the prefix is prepended so the emitted route
    matches the mounted URL — essential for cross-repo linking.

    Example: ``router = APIRouter(prefix="/user")`` + ``@router.get("/me")``
    emits ``GET /user/me``, not ``GET /me``.
    """
    prefix = _lookup_router_prefix(deco, router_prefixes)
    # FastAPI: @app.get("/foo"), @router.post("/foo"), @router.websocket("/ws")
    if isinstance(deco, ast.Call) and isinstance(deco.func, ast.Attribute):
        method = deco.func.attr.lower()
        if method in _HTTP_METHODS:
            path = _first_string_arg(deco) or ""
            full = _join_route(prefix, path)
            return f"{method.upper()} {full}".strip()
    # Flask-style: @app.route("/foo", methods=["GET"])
    if isinstance(deco, ast.Call) and isinstance(deco.func, ast.Attribute) \
            and deco.func.attr == "route":
        path = _first_string_arg(deco) or ""
        full = _join_route(prefix, path)
        return f"ROUTE {full}".strip()
    return None


_IMPERATIVE_ROUTE_CALLS = {"add_api_route": None, "add_api_websocket_route": "WEBSOCKET",
                           "add_websocket_route": "WEBSOCKET", "add_route": None}


def _imperative_routes(module: ast.Module) -> Dict[str, str]:
    """``app.add_api_route(PATH, handler, methods=["POST"])`` → ``{"handler": "POST /x"}``.

    The path resolves when it is a literal, a module-level string
    constant, or a parameter of the enclosing function whose default is
    one of those. f-strings and computed paths are skipped.
    """
    consts: Dict[str, str] = {}
    for stmt in module.body:
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)):
            consts[stmt.targets[0].id] = stmt.value.value
    out: Dict[str, str] = {}

    def resolve(expr: Optional[ast.AST], params: Dict[str, str]) -> Optional[str]:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return expr.value
        if isinstance(expr, ast.Name):
            return params.get(expr.id) or consts.get(expr.id)
        return None

    def param_defaults(fn: ast.AST) -> Dict[str, str]:
        args = fn.args  # type: ignore[attr-defined]
        found: Dict[str, str] = {}
        pos = list(args.posonlyargs) + list(args.args)
        for a, d in zip(pos[len(pos) - len(args.defaults):], args.defaults):
            v = resolve(d, {})
            if v:
                found[a.arg] = v
        for a, d in zip(args.kwonlyargs, args.kw_defaults):
            v = resolve(d, {}) if d is not None else None
            if v:
                found[a.arg] = v
        return found

    def walk(node: ast.AST, params: Dict[str, str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                walk(child, {**params, **param_defaults(child)})
                continue
            if (isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute)
                    and child.func.attr in _IMPERATIVE_ROUTE_CALLS):
                kw = {k.arg: k.value for k in child.keywords if k.arg}
                path = resolve(child.args[0] if child.args else kw.get("path"), params)
                handler = child.args[1] if len(child.args) > 1 else kw.get("endpoint")
                if path and isinstance(handler, ast.Name):
                    verb = _IMPERATIVE_ROUTE_CALLS[child.func.attr]
                    if verb is None:
                        methods = kw.get("methods")
                        names = [e.value for e in getattr(methods, "elts", [])
                                 if isinstance(e, ast.Constant) and isinstance(e.value, str)]
                        verb = names[0].upper() if names else "GET"
                    out.setdefault(handler.id, f"{verb} {path}")
            walk(child, params)

    walk(module, {})
    return out


def _lookup_router_prefix(
    deco: ast.AST,
    router_prefixes: Optional[Dict[str, str]],
) -> str:
    """Return the URL prefix bound to the decorator's receiver, or ``""``.

    Walks the decorator's AST looking for a receiver of shape
    ``Name("router").attr``; that ``router`` is looked up in
    ``router_prefixes``.  Any other receiver shape (``self.router``,
    ``a.b.router``, computed attribute) returns ``""`` so the caller
    falls back to emitting the un-prefixed route.
    """
    if not router_prefixes:
        return ""
    if not (isinstance(deco, ast.Call) and isinstance(deco.func, ast.Attribute)):
        return ""
    recv = deco.func.value
    if isinstance(recv, ast.Name):
        return router_prefixes.get(recv.id, "")
    return ""


def _join_route(prefix: str, path: str) -> str:
    """Concatenate ``prefix`` + ``path`` into one normalised URL fragment.

    Rules:
      * Trailing slashes on ``prefix`` are stripped so ``"/user/" + "/me"``
        doesn't become ``/user//me``.
      * A ``path`` missing its leading ``"/"`` gets one inserted so
        ``prefix="/user" + path="me"`` still becomes ``/user/me``
        (shouldn't happen with FastAPI but defensive).
      * Empty ``path`` falls back to just the prefix — covers index
        routes where the decorator is ``@router.get("")``.
    """
    p = prefix.rstrip("/")
    if not path:
        return p
    if not path.startswith("/"):
        path = "/" + path
    return p + path


def _router_prefix_from_call(value: ast.AST) -> Optional[str]:
    """Pull the URL prefix out of an ``APIRouter(…)`` / ``Blueprint(…)`` call.

    Returns the literal string prefix if ``value`` is a Call whose
    trailing attribute name is one of the recognised router
    constructors AND the relevant ``prefix=`` / ``url_prefix=`` kwarg
    is bound to a string literal.  Returns ``None`` for every other
    shape — including a prefix passed as a non-literal expression
    (``APIRouter(prefix=some_var)``), because the visitor has no
    reliable way to evaluate the expression at scan time.

    Supported constructors (matched by the trailing attribute name,
    so both ``APIRouter(…)`` and ``fastapi.APIRouter(…)`` work):

      * ``APIRouter`` (FastAPI)         — ``prefix=…``
      * ``Blueprint`` (Flask)           — ``url_prefix=…``
      * ``Router`` (Starlette / aiohttp variants) — ``prefix=…``
    """
    if not isinstance(value, ast.Call):
        return None
    if isinstance(value.func, ast.Name):
        callee = value.func.id
    elif isinstance(value.func, ast.Attribute):
        callee = value.func.attr
    else:
        return None
    kwarg_name = {
        "APIRouter": "prefix",
        "Blueprint": "url_prefix",
        "Router": "prefix",
    }.get(callee)
    if kwarg_name is None:
        return None
    for kw in value.keywords:
        if kw.arg == kwarg_name \
                and isinstance(kw.value, ast.Constant) \
                and isinstance(kw.value.value, str):
            return kw.value.value
    return None


def _first_string_arg(call: ast.Call) -> Optional[str]:
    if call.args and isinstance(call.args[0], ast.Constant) \
            and isinstance(call.args[0].value, str):
        return call.args[0].value
    return None


# --------------------------------------------------------------------------- #
# Public entry point                                                          #
# --------------------------------------------------------------------------- #


# File extensions we know how to parse, mapped to a language tag the
# scan dispatcher uses to pick the right visitor. Adding a new language
# is a two-line change here plus a per-language ``static_<lang>.py``
# module that exposes ``scan_file(path, root, graph)``.
_LANG_FOR_EXT: Dict[str, str] = {
    ".py":  "python",
    # JS family — handled by tree-sitter-javascript / -typescript.
    ".js":  "ts", ".jsx": "ts", ".mjs": "ts", ".cjs": "ts",
    ".ts":  "ts", ".tsx": "ts", ".cts": "ts", ".mts": "ts",
    # JVM
    ".java": "java",
    # .NET — handled by :mod:`evariste.scanner.languages.csharp` (tree-sitter-c-sharp).
    ".cs":  "cs",
    # Dart / Flutter — handled by :mod:`evariste.scanner.languages.dart`.
    ".dart": "dart",
}

# Conservative default skip list. Everything below would either flood
# the graph with vendor / generated / build noise or actively crash
# tree-sitter (binary blobs in node_modules / target/). The rule is:
# skip if dir name matches exactly OR starts with ``venv`` / ``env`` /
# ``.``. The Python visitor used to be tighter (no ``venv*`` prefix
# match) but we hit a legacy "5 timestamped venvs" repo and
# prefer broad-stroke skipping.
_SKIP_DIRS = {
    "__pycache__", ".git", "node_modules", "dist", "build",
    ".tox", ".mypy_cache", ".pytest_cache",
    "target",            # Maven / Gradle output
    "out",               # IntelliJ output
    "bin", "obj",        # .NET / Eclipse output (also used by Java)
    "vendor",            # Go / PHP / some Java projects
    ".gradle", ".idea", ".vscode", ".settings",
    "coverage", "htmlcov",
    "site-packages",     # a venv that wasn't named .venv
    "frontend-build",    # Vite dist copied for the container image
    "frontend_dist",     # Bundled SPA assets inside the Python package
}


def _should_skip_dir(name: str) -> bool:
    if name in _SKIP_DIRS:
        return True
    if name.startswith("."):
        return True
    if name.startswith("venv") or name.startswith(".venv"):
        return True
    return False


IGNORE_FILE = ".evaristeignore"


def _ignored(root: Path) -> Tuple[Set[str], Set[str]]:
    """Folders ``root/.evaristeignore`` leaves out: a bare name anywhere,
    a path with a slash from ``root``. ``#`` starts a comment."""
    try:
        text = (root / IGNORE_FILE).read_text(encoding="utf-8")
    except OSError:
        return set(), set()
    names: Set[str] = set()
    paths: Set[str] = set()
    for raw in text.splitlines():
        entry = raw.split("#", 1)[0].strip().strip("/")
        if "/" in entry:
            paths.add(os.path.normpath(entry))
        elif entry:
            names.add(entry)
    return names, paths


def _iter_source_files(root: Path) -> Iterable[Path]:
    """Yield every source file (Python, JS/TS, Java) under ``root``.

    Replaces the old Python-only ``_iter_py_files``. We dispatch by
    extension downstream — see :data:`_LANG_FOR_EXT` and :func:`scan`.
    Skip rules are inclusive of the original Python venv rejection plus
    common JVM build dirs (``target``, ``.gradle``, …) and JS dirs
    (``node_modules``, ``dist``, ``build``).
    """
    if root.is_file():
        if root.suffix.lower() in _LANG_FOR_EXT:
            yield root
        return
    names, paths = _ignored(root)
    for dirpath, dirnames, filenames in os.walk(root):
        rel = os.path.relpath(dirpath, root)
        dirnames[:] = [d for d in dirnames if not _should_skip_dir(d) and d not in names
                       and os.path.normpath(os.path.join(rel, d)) not in paths]
        for fn in filenames:
            ext = Path(fn).suffix.lower()
            if ext in _LANG_FOR_EXT:
                yield Path(dirpath) / fn


# Back-compat alias: a few code paths (cache fingerprinting, the bench
# harness, third-party callers) imported the old name. Keep it around
# but route to the new (multi-language) iterator.
_iter_py_files = _iter_source_files


def _module_qname(file: Path, root: Path) -> str:
    # Turn "pkg/sub/mod.py" (relative to root) into "pkg.sub.mod".
    rel = file.relative_to(root).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts) or file.stem


# ``REPO_ID_SEP`` and :func:`strip_repo` live in :mod:`.graph` and are
# re-exported above; :func:`_apply_repo_namespace` stays here because
# it uses the ``_merge_observations`` layout which is a scan-time
# concern, not a dataclass concern.
def _apply_repo_namespace(graph: Graph, repo: str) -> None:
    """Rewrite ``graph`` in place so every node id / edge endpoint is
    prefixed with ``{repo}::`` and every node carries ``repo=repo``.

    Rationale: :func:`scan` runs the visitors unchanged and lets them
    emit legacy qname ids.  We prefix *after* the scan so:

    * the visitors stay language-agnostic and don't need to know
      about workspaces,
    * a single-repo scan (``repo=None``) is byte-identical to the
      pre-refactor version — critical because any change to the
      persisted node-id shape would invalidate every cached snapshot
      in the wild,
    * two repos that happen to share a module (``utils.helper``) can
      coexist in one graph without collision.

    Idempotent: nodes / edges that already carry the same prefix are
    left alone, so re-running the pass on an already-namespaced graph
    (e.g. merged workspace load) is a no-op.
    """
    if not repo:
        return
    prefix = f"{repo}{REPO_ID_SEP}"

    def _prefix(nid: str) -> str:
        # Preserve idempotency: already-tagged for this repo → no-op.
        # A different repo prefix is treated as opaque (we don't
        # try to re-namespace someone else's nodes; that's the merged
        # graph's problem, not ours).
        if REPO_ID_SEP in nid:
            return nid
        return prefix + nid

    # Nodes first: rebuild the dict with new keys so downstream edge
    # rewrites can still look up by the *old* id via a captured map.
    remap: Dict[str, str] = {}
    new_nodes: Dict[str, Node] = {}
    for old_id, node in graph.nodes.items():
        new_id = _prefix(old_id)
        remap[old_id] = new_id
        if node.repo is None:
            node.repo = repo
        if node.parent is not None:
            node.parent = _prefix(node.parent)
        node.id = new_id
        new_nodes[new_id] = node
    graph.nodes = new_nodes

    # Edges: rewrite endpoints and re-key the (source, target, kind) index.
    new_index: Dict[tuple, Edge] = {}
    for edge in graph.edges:
        edge.source = remap.get(edge.source, _prefix(edge.source))
        edge.target = remap.get(edge.target, _prefix(edge.target))
        new_index[(edge.source, edge.target, edge.kind)] = edge
    graph._edges_by_key = new_index

    # Observation buckets are keyed by callee id — rewrite them too so
    # ``_merge_observations`` folds them into the (prefixed) node.
    graph._observations = {
        remap.get(callee, _prefix(callee)): buckets
        for callee, buckets in graph._observations.items()
    }


def _strip_repo_namespace(graph: Graph, repo: str) -> None:
    """Undo :func:`_apply_repo_namespace` in place so single-file visitors
    and resolvers can run against un-prefixed qnames."""
    if not repo:
        return
    prefix = f"{repo}{REPO_ID_SEP}"

    def _strip(nid: str) -> str:
        return nid[len(prefix):] if nid.startswith(prefix) else nid

    new_nodes: Dict[str, Node] = {}
    for old_id, node in graph.nodes.items():
        new_id = _strip(old_id)
        if node.parent is not None:
            node.parent = _strip(node.parent)
        node.id = new_id
        new_nodes[new_id] = node
    graph.nodes = new_nodes
    new_index: Dict[tuple, Edge] = {}
    for edge in graph.edges:
        edge.source = _strip(edge.source)
        edge.target = _strip(edge.target)
        new_index[(edge.source, edge.target, edge.kind)] = edge
    graph._edges_by_key = new_index


def _scan_one_file(file: Path, base: Path, graph: Graph, module: Optional[str] = None) -> None:
    """Parse one source file into ``graph`` by extension."""
    ext = file.suffix.lower()
    lang = _LANG_FOR_EXT.get(ext)
    if lang is None:
        return
    if lang == "python":
        try:
            source = file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(file))
        except (SyntaxError, UnicodeDecodeError, OSError):
            return
        qname = module if module else _module_qname(file, base)
        _Visitor(qname, str(file), graph, source_bytes=source.encode("utf-8")).visit(tree)
    elif lang == "ts":
        from evariste.scanner.languages import typescript as static_ts
        try:
            static_ts.scan_file(file, base, graph)
        except RuntimeError:
            return
    elif lang == "java":
        from evariste.scanner.languages import java as static_java
        try:
            static_java.scan_file(file, base, graph)
        except RuntimeError:
            return
    elif lang == "cs":
        from evariste.scanner.languages import csharp as static_cs
        try:
            static_cs.scan_file(file, base, graph)
        except RuntimeError:
            return
    elif lang == "dart":
        from evariste.scanner.languages import dart as static_dart
        try:
            static_dart.scan_file(file, base, graph)
        except RuntimeError:
            return


def scan_files_incremental(
    root: str | os.PathLike,
    rel_paths: Iterable[str],
    *,
    before: Graph,
    target_graph: Graph,
    repo: Optional[str] = None,
) -> Graph:
    """Re-parse only ``rel_paths`` inside ``root``, keeping all untouched
    files of ``repo`` from ``before``."""
    base = Path(root).resolve()
    rels: List[str] = []
    for raw in rel_paths:
        norm = str(raw or "").replace("\\", "/").lstrip("./")
        if norm and norm not in rels:
            rels.append(norm)
    if not rels:
        return target_graph

    sub = Graph()
    drop_files: set = set()
    abs_files: List[Path] = []
    for r in rels:
        abs_p = (base / r).resolve()
        abs_files.append(abs_p)
        drop_files.add(str(abs_p))

    for node in before.nodes.values():
        if repo is not None and node.repo != repo:
            continue
        nf = (node.file or "").replace("\\", "/")
        if nf in drop_files or any(nf.endswith("/" + r) or nf == r for r in rels):
            drop_files.add(node.file or "")
            continue
        import copy
        sub.add_node(copy.copy(node))

    kept_ids = set(sub.nodes)
    for edge in before.edges:
        if edge.kind == "calls_http":
            continue
        if edge.source in kept_ids and edge.target in kept_ids:
            import copy
            sub.add_edge(copy.copy(edge))

    for k, v in before.sources.items():
        nk = k.replace("\\", "/")
        if k not in drop_files and not any(nk.endswith("/" + r) or nk == r for r in rels):
            sub.sources[k] = v

    if repo is not None:
        _strip_repo_namespace(sub, repo)

    for abs_p in abs_files:
        if abs_p.is_file():
            _scan_one_file(abs_p, base, sub)

    try:
        from evariste.scanner.languages import dart as static_dart
        static_dart.resolve_pending(sub)
    except Exception:
        pass
    try:
        from evariste.scanner.languages import typescript as static_ts
        static_ts.resolve_pending(sub)
    except Exception:
        pass
    try:
        from evariste.scanner.languages import java as static_java
        static_java.resolve_pending(sub)
    except Exception:
        pass
    try:
        from evariste.scanner.languages import csharp as static_cs
        static_cs.resolve_pending(sub)
    except Exception:
        pass

    resolution.link_di_aliases(sub, resolution.enclosing_import_prefixes(base))
    resolution.resolve_import_roots(sub, base)
    resolution.resolve_reexports(sub, base)
    resolution.resolve_inherited_methods(sub)
    resolution.link_protocol_implementations(sub)
    resolution.link_entry_points(sub, base)
    resolution.keep_resolved_refs(sub)
    resolution.prune_external(sub)
    detect_patterns(sub)
    _merge_observations(sub)
    from evariste.scanner import extras as scan_extras
    scan_extras.link_sql_tables(sub)
    scan_extras.link_fixtures(sub)

    if repo is not None:
        _apply_repo_namespace(sub, repo)
    for node in sub.nodes.values():
        target_graph.add_node(node)
    for edge in sub.edges:
        target_graph.add_edge(edge)
    hook_calls = getattr(sub, "_ts_hook_calls", None)
    if hook_calls:
        target_graph.__dict__.setdefault("_ts_hook_calls", []).extend(hook_calls)
    if getattr(sub, "sources", None):
        target_graph.sources.update(sub.sources)
    link_frontend_to_backend(target_graph)
    _capture_sources(target_graph)
    return target_graph


def _capture_sources(graph: Graph) -> None:
    """Copy scanned file text onto ``graph.sources``.

    Imported lazily: :mod:`evariste.scanner.source` imports :class:`Graph`
    from this module, so a top-level import would cycle.
    """
    from evariste.scanner.source import capture_sources
    capture_sources(graph)


def scan(
    path: str | os.PathLike = ".",
    *,
    graph: Graph = GRAPH,
    module: Optional[str] = None,
    external: bool = False,
    languages: Optional[Iterable[str]] = None,
    repo: Optional[str] = None,
) -> Graph:
    """Parse ``path`` and merge its structure into ``graph``.

    Multi-language: dispatches by file extension. Python files go through
    the in-tree :class:`_Visitor` (``ast``-based). JS/TS/JSX/TSX route to
    :mod:`evariste.scanner.languages.typescript`. Java routes to :mod:`evariste.scanner.languages.java`.
    Both lazy-import their tree-sitter dependencies so a Python-only
    install pays nothing extra.

    Args:
        path:      A file or directory to parse.
        module:    Override the auto-derived module qname for the *single*
                   file at ``path``. Essential when your runtime module
                   name (what ``@trace`` sees via ``fn.__module__``) is
                   different from the file-relative one.  When running
                   a Python file directly as a script (``python
                   my_script.py``), ``__name__`` is ``"__main__"`` — pass
                   ``module="__main__"`` so static and runtime ids line
                   up.  Python-only knob.
        external:  Keep placeholder nodes for calls we couldn't resolve
                   to a scanned function (e.g. ``time.sleep``, ``print``,
                   decorators, methods on local vars). Off by default so
                   the graph stays focused on *your* code.
        languages: Optional set of language tags (``"python"`` /
                   ``"ts"`` / ``"java"``) to restrict the scan to. ``None``
                   = all supported. Use this when your repo mixes
                   languages but you only want to graph one of them
                   (e.g. analyse the JS frontend separately from the
                   Java backend in a polyglot monorepo).
        repo:      Multi-repo workspace tag. When set, every node
                   emitted by this scan is prefixed ``{repo}::`` and
                   tagged ``node.repo = repo``. Combined with a
                   shared ``graph=`` argument this lets you merge
                   many repos into one workspace graph without id
                   collisions. Left ``None`` (the default) the scan
                   behaves exactly like the single-repo pre-refactor
                   path — same node ids, same wire format, same
                   cache keys.
    """
    # Multi-repo mode: scan into a private sub-graph first so the
    # visitors / resolve-pending passes see the *un-namespaced* qnames
    # they were written against; then apply the ``{repo}::`` prefix in
    # one place; then merge the tagged sub-graph into the caller's
    # target graph.  This lets us add multi-repo support without
    # touching every visitor and without paying any runtime cost when
    # ``repo=None`` (the common case).
    if repo is not None:
        target_graph = graph
        graph = Graph()

    root = Path(path).resolve()
    if not root.exists():
        raise FileNotFoundError(root)
    base = root if root.is_dir() else root.parent

    if module is not None and not root.is_file():
        raise ValueError("module= only makes sense when path is a single file")

    allowed = set(languages) if languages is not None else None

    for file in _iter_source_files(root):
        ext = file.suffix.lower()
        lang = _LANG_FOR_EXT.get(ext)
        if lang is None:
            continue
        if allowed is not None and lang not in allowed:
            continue

        if lang == "python":
            try:
                source = file.read_text(encoding="utf-8")
                tree = ast.parse(source, filename=str(file))
            except (SyntaxError, UnicodeDecodeError):
                # A broken file should not break the whole scan — just skip it.
                continue
            qname = (
                module if (module and root.is_file())
                else _module_qname(file, base)
            )
            _Visitor(qname, str(file), graph, source_bytes=source.encode("utf-8")).visit(tree)

        elif lang == "ts":
            # Lazy import so a Python-only env without tree-sitter
            # installed still works — :mod:`static_ts` raises a clean
            # error message at use-time.
            from evariste.scanner.languages import typescript as static_ts
            try:
                static_ts.scan_file(file, base, graph)
            except RuntimeError:
                # tree-sitter not installed — skip JS/TS silently rather
                # than aborting a mixed-language scan; the rest of the
                # graph is still useful.
                continue

        elif lang == "java":
            from evariste.scanner.languages import java as static_java
            try:
                static_java.scan_file(file, base, graph)
            except RuntimeError:
                continue

        elif lang == "cs":
            # Same lazy-import pattern as JS/Java: a Python-only env
            # without tree-sitter-c-sharp still succeeds, just skips
            # the ``.cs`` files silently rather than aborting a
            # mixed-language scan.
            from evariste.scanner.languages import csharp as static_cs
            try:
                static_cs.scan_file(file, base, graph)
            except RuntimeError:
                continue

        elif lang == "dart":
            from evariste.scanner.languages import dart as static_dart
            try:
                static_dart.scan_file(file, base, graph)
            except RuntimeError:
                continue

    # Multi-language post-pass: resolve queued JS/TS and Java call
    # edges now that *every* file has been visited. Per-file resolution
    # would only see an arbitrary subset of the graph (depends on
    # filesystem iteration order), giving us non-deterministic
    # sibling-class lookups across runs. Doing it here once is both
    # cheaper (one pass) and stable. The resolvers are no-ops if
    # nothing was queued (e.g. Python-only scan).
    try:
        from evariste.scanner.languages import dart as static_dart
        static_dart.resolve_pending(graph)
    except Exception:
        pass
    try:
        from evariste.scanner.languages import typescript as static_ts
        static_ts.resolve_pending(graph)
    except Exception:
        # Same defensive posture as the per-file scan above — a missing
        # tree-sitter package or a corrupt pending list shouldn't break
        # an otherwise-good Python scan.
        pass
    try:
        from evariste.scanner.languages import java as static_java
        static_java.resolve_pending(graph)
    except Exception:
        pass
    try:
        from evariste.scanner.languages import csharp as static_cs
        static_cs.resolve_pending(graph)
    except Exception:
        # Same defensive posture as JS/Java — a missing grammar or a
        # corrupt pending list shouldn't nuke an otherwise-good scan.
        pass

    resolution.link_di_aliases(graph, resolution.enclosing_import_prefixes(base))
    resolution.resolve_import_roots(graph, base)
    resolution.resolve_reexports(graph, base)
    resolution.warn_on_scan_root(graph, base)
    resolution.resolve_inherited_methods(graph)
    resolution.link_protocol_implementations(graph)
    resolution.link_entry_points(graph, base)
    resolution.keep_resolved_refs(graph)
    if not external:
        resolution.prune_external(graph)

    detect_patterns(graph)
    _merge_observations(graph)
    from evariste.scanner import extras as scan_extras
    scan_extras.link_sql_tables(graph)
    scan_extras.link_fixtures(graph)
    if allowed is None or "ts" in allowed:
        scan_extras.index_styles(graph, root, _module_qname)

    # Multi-repo tail: apply the prefix and merge into the caller's
    # target.  Order matters — pattern detection and observation
    # merging above key off the raw qnames the visitors emitted, so we
    # only rewrite ids once every pass has run.
    if repo is not None:
        _apply_repo_namespace(graph, repo)
        for node in graph.nodes.values():
            target_graph.add_node(node)
        for edge in graph.edges:
            target_graph.add_edge(edge)
        for message in graph.warnings:
            target_graph.warn(f"[{repo}] {message}")
        # Read by ``react_hooks`` after the scan, so it has to outlive the sub-graph.
        hook_calls = getattr(graph, "_ts_hook_calls", None)
        if hook_calls:
            target_graph.__dict__.setdefault("_ts_hook_calls", []).extend(hook_calls)
        # Linker runs on the *merged* graph so a frontend scan
        # followed by a backend scan (the product-manager workspace
        # path) actually produces FE→BE edges.
        link_frontend_to_backend(target_graph)
        _capture_sources(target_graph)
        return target_graph

    link_frontend_to_backend(graph)
    _capture_sources(graph)
    return graph


# --------------------------------------------------------------------------- #
# Front → back HTTP linker                                                    #
# --------------------------------------------------------------------------- #
# Frontend visitors (``static_ts``) stash ``fetch`` / ``axios`` /
# ``$http`` sites, and calls through inferred wrapper functions, on
# ``Node.http_calls``. Backend visitors tag route
# handlers ``kind="endpoint"`` with ``route="GET /api/users"``.
# This pass emits ``calls_http`` edges between them so MCP tools
# (``survey``, ``surface``, ``links``) can show front-to-back synergy
# without the agent grepping two repos by hand.


def _http_path_segments(url: str) -> List[str]:
    """Turn a URL or route path into comparable segments.

    ``/api/users/${id}`` was already normalised to ``/api/users/{}``
    at capture time; FastAPI ``{id}`` and Express ``:id`` become
    the same ``{}`` wildcard here so they match.
    """
    raw = (url or "").strip()
    if "://" in raw:
        rest = raw.split("://", 1)[1]
        slash = rest.find("/")
        raw = rest[slash:] if slash >= 0 else "/"
    raw = raw.split("?", 1)[0].split("#", 1)[0]
    if not raw.startswith("/"):
        raw = "/" + raw
    segs: List[str] = []
    for part in raw.strip("/").split("/"):
        if not part:
            continue
        if (
            part == "{}"
            or part == "*"
            or part.startswith(":")
            or (part.startswith("{") and part.endswith("}"))
        ):
            segs.append("{}")
        else:
            segs.append(part.lower())
    return segs


def _route_method_and_path(route: str) -> Tuple[str, List[str]]:
    text = (route or "").strip()
    parts = text.split(None, 1)
    if len(parts) == 2:
        maybe = parts[0].upper()
        if maybe.isalpha() or maybe == "*":
            method, path = maybe, parts[1]
        else:
            method, path = "*", text
    else:
        method, path = "*", text
    if method == "WEBSOCKET":
        method = "GET"
    return method, _http_path_segments(path)


def _segs_equal(call_segs: List[str], route_segs: List[str]) -> bool:
    if len(call_segs) != len(route_segs):
        return False
    for a, b in zip(call_segs, route_segs):
        if a == "{}" or b == "{}":
            continue
        if a != b:
            return False
    return True


def _http_paths_match(call_segs: List[str], route_segs: List[str]) -> bool:
    if _segs_equal(call_segs, route_segs):
        return True
    # Vite / Nginx dev proxies often strip a leading ``/api`` before forwarding.
    if len(call_segs) > 1 and call_segs[0] == "api" and route_segs[:1] != ["api"]:
        return _segs_equal(call_segs[1:], route_segs)
    return False


def _http_methods_match(call_method: str, route_method: str) -> bool:
    cm = (call_method or "*").upper()
    rm = (route_method or "*").upper()
    if cm in {"", "*"} or rm in {"", "*"}:
        return True
    return cm == rm


def _most_specific(hits: List[Tuple[Node, str]], call_segs: List[str],
                   ep_segs_by_id: Dict[str, List[str]]) -> List[Tuple[Node, str]]:
    """Keep the routes whose segments line up exactly with the call's
    (literal↔literal, wildcard↔wildcard), the way a router prefers
    ``/Payment/profiles`` over ``/Payment/{id}`` for that URL."""
    if len(hits) < 2:
        return hits

    def score(ep: Node) -> int:
        return sum(a == b for a, b in zip(call_segs, ep_segs_by_id[ep.id]))

    best = max(score(ep) for ep, _ in hits)
    return [(ep, m) for ep, m in hits if score(ep) == best]


_BODY_METHODS = frozenset({"POST", "PUT", "PATCH"})


def _narrow_by_body(hits: List[Tuple[Node, str]], call_method: str,
                    has_body: Any) -> List[Tuple[Node, str]]:
    """An unknown-verb call that does / doesn't send a body prefers the
    same-path routes that do / don't take one. Falls back to every hit
    when the hint rules them all out."""
    if call_method not in {"", "*"} or has_body is None or len(hits) < 2:
        return hits
    kept = [
        (ep, m) for ep, m in hits
        if m in {"", "*"} or (m in _BODY_METHODS) == bool(has_body)
    ]
    return kept or hits


def link_frontend_to_backend(graph: Graph) -> int:
    """Emit ``calls_http`` edges from captured FE calls to BE endpoints.

    Idempotent: re-running on an already-linked graph just merges
    ``call_lines`` on existing edges (see :meth:`Graph.add_edge`).
    Returns the number of matching (call-site, endpoint) pairs found
    this pass — useful for tests, not a unique-edge count.
    """
    endpoints: List[Tuple[Node, str, List[str]]] = []
    for node in graph.nodes.values():
        if node.kind == "endpoint" and node.route:
            method, segs = _route_method_and_path(node.route)
            endpoints.append((node, method, segs))
    if not endpoints:
        return 0
    ep_segs_by_id = {ep.id: segs for ep, _, segs in endpoints}

    matched = 0
    for node in graph.nodes.values():
        if not node.http_calls:
            continue
        for hc in node.http_calls:
            call_method = str(hc.get("method") or "*")
            segs = _http_path_segments(str(hc.get("url") or ""))
            if not segs:
                continue
            line = hc.get("line")
            lines = [int(line)] if isinstance(line, int) else []
            hits = [
                (ep, ep_method) for ep, ep_method, ep_segs in endpoints
                if ep.id != node.id
                and _http_methods_match(call_method, ep_method)
                and _http_paths_match(segs, ep_segs)
            ]
            hits = _most_specific(hits, segs, ep_segs_by_id)
            hits = _narrow_by_body(hits, call_method, hc.get("has_body"))
            for ep, _ in hits:
                graph.add_edge(Edge(
                    source=node.id,
                    target=ep.id,
                    kind="calls_http",
                    call_lines=lines,
                ))
                matched += 1
    return matched


def _merge_observations(graph: Graph) -> None:
    """Fold ``graph._observations`` (raw call-site literals collected by
    the visitor) into each callee's ``Node.params``. Resolves positional
    indices (``"#0"``) to parameter names by walking the callee's
    declared signature; unresolved positions are dropped (typically
    means the callee uses ``*args`` or we mis-tracked the signature).

    After this pass, ``graph._observations`` is cleared — the same data
    now lives in a node-attached, persistable form, so the transient
    accumulator no longer has a reason to exist.
    """
    pos_args_by_callee: Dict[str, List[str]] = {}
    for callee_id, n in graph.nodes.items():
        if not n.params:
            continue
        # Preserve insertion order: dict preserves order in 3.7+, and
        # ``_extract_params`` walks ``posonlyargs + args + kwonlyargs``
        # in declaration order. So ``#0`` -> first declared param, etc.
        pos_args_by_callee[callee_id] = list(n.params.keys())

    for callee_id, by_param in graph._observations.items():
        node = graph.nodes.get(callee_id)
        if node is None or not node.params:
            continue
        params = node.params
        pos_names = pos_args_by_callee.get(callee_id, [])
        _fold_call_sites(params, pos_names, by_param.get(_SITES) or [])
        for k, lits in by_param.items():
            if k == _SITES:
                continue
            if k.startswith("#"):
                try:
                    idx = int(k[1:])
                except ValueError:
                    continue
                # ``self`` / ``cls`` is param 0 for bound calls but
                # callers don't pass it explicitly; if the callee's
                # first param is ``self`` we shift indices by one so
                # ``#0`` from the call site lines up with the first
                # *non-self* param.
                shift = 1 if pos_names[:1] in (["self"], ["cls"]) else 0
                idx += shift
                if 0 <= idx < len(pos_names):
                    name = pos_names[idx]
                else:
                    continue
            else:
                name = k
            entry = params.get(name)
            if entry is None:
                continue
            seen = set(entry.get("observed") or [])
            seen.update(lits)
            # Sorted list: stable representation for the cache + the
            # skeleton render. Sorting on the ``repr`` string is fine
            # for our use (``'"a"'`` < ``'"b"'`` < ``"5"``) since the
            # downstream consumer doesn't care about numeric ordering,
            # only set membership.
            entry["observed"] = sorted(seen)

    graph._observations.clear()


def _fold_call_sites(params: Dict[str, dict], pos_names: List[str],
                     sites: List[Dict[str, Any]]) -> None:
    """Count, per parameter, the known call sites that leave it to its
    default (``omitted``) or pass a non-literal (``dynamic``).

    ``observed`` alone only lists literals, so ``mismatch`` needs these to
    know whether a single observed value really is what every caller
    passes. Sites using ``*args`` / ``**kwargs`` count as passing
    everything, but dynamically.
    """
    if not sites:
        return
    shift = 1 if pos_names[:1] in (["self"], ["cls"]) else 0
    for idx, name in enumerate(pos_names):
        entry = params.get(name)
        if entry is None or idx < shift:
            continue
        omitted = dynamic = 0
        for site in sites:
            if site["star"]:
                dynamic += 1
            elif idx - shift < site["pos"]:
                dynamic += f"#{idx - shift}" in site["dynamic"]
            elif name in site["kw"]:
                dynamic += name in site["dynamic"]
            else:
                omitted += 1
        entry["calls"] = entry.get("calls", 0) + len(sites)
        entry["omitted"] = entry.get("omitted", 0) + omitted
        entry["dynamic"] = entry.get("dynamic", 0) + dynamic
