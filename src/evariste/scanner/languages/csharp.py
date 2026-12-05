"""
Tree-sitter–based C# scanner.

Same shape as :mod:`evariste.scanner.languages.typescript` and :mod:`evariste.scanner.languages.java`:
walk a tree-sitter parse tree, emit :class:`Node` / :class:`Edge`
instances into a shared :class:`Graph`, let every downstream tool
(``dust``, ``seek``, ``inspect``, ``trace``, ``surface``, …) keep
working without changes.

Why C# in v0.6
==============
The user asked for it, and C# is the dominant language in Microsoft
shops that haven't been covered by Évariste so far. The structural
shape (namespaces → classes → methods, attribute-based routing on
ASP.NET Core controllers) maps cleanly onto what the graph already
expresses — a thin visitor is all that's needed to light up those
repos.

Coverage (v0)
=============
* one ``module`` node per ``namespace`` declaration (deduplicated
  across files),
* ``class`` nodes for ``class_declaration``, ``interface_declaration``,
  ``struct_declaration``, ``record_declaration`` (the four
  type-container shapes C# uses),
* ``function`` nodes for ``method_declaration`` and
  ``constructor_declaration`` (constructors are labelled with the
  owning class name so ``seek Foo`` finds them),
* ``contains`` edges parent → child,
* ``call`` edges for ``invocation_expression`` and
  ``object_creation_expression`` (``new Foo(...)`` is a call to
  ``Foo``'s constructor — materially the same information as a
  method call for refactor-impact questions),
* ``endpoint`` nodes for ASP.NET Core / MVC attribute routing:
  class-level ``[Route("api/[controller]")]`` combines with
  method-level ``[HttpGet("{id}")]`` / ``[HttpPost]`` / ``[HttpPut]``
  / ``[HttpPatch]`` / ``[HttpDelete]`` to form the final route string.

Out of scope for v0 (deliberate; same pattern as the Java visitor):

* Generic-type-aware call-target resolution (``List<T>`` resolution),
* Lambda / local-function bodies as separate nodes (the enclosing
  method stays the call's source),
* Dependency-injection graph (``services.AddScoped<IFoo, Foo>()``),
* Minimal-API endpoint registration
  (``app.MapGet("/x", () => ...)``) — handled as a plain call-edge
  for now; a follow-up detector will promote it to an ``endpoint``
  node once we parse the lambda cleanly.

The trade-off is the same one every analyzer here makes: emit a
useful *structural* graph fast, leave semantic follow-ups to
detectors that read the graph rather than the AST.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:                                                                   # pragma: no cover
    from tree_sitter import Language, Node as TSNode, Parser
    import tree_sitter_c_sharp
    _IMPORT_ERROR: Optional[str] = None
except Exception as e:                                                 # pragma: no cover
    Language = Parser = TSNode = object  # type: ignore[misc,assignment]
    tree_sitter_c_sharp = None  # type: ignore[assignment]
    _IMPORT_ERROR = f"{type(e).__name__}: {e}"

from evariste.graph.model import Edge, Graph, Node


SUPPORTED_EXTS = {".cs"}

_PARSER: Optional[Parser] = None


def _parser() -> Parser:
    """Return a process-wide cached C# parser.

    Lazily materialised on first call so a Python-only environment
    without ``tree-sitter-c-sharp`` installed pays zero import cost.
    Raises :class:`RuntimeError` with install hint when the grammar
    is missing — the per-file :func:`scan_file` catches this and
    continues the scan silently for the ``.cs`` files it skips.
    """
    global _PARSER
    if _PARSER is not None:
        return _PARSER
    if _IMPORT_ERROR:
        raise RuntimeError(
            f"tree-sitter-c-sharp not importable: {_IMPORT_ERROR}. "
            "Install with: pip install tree-sitter tree-sitter-c-sharp"
        )
    _PARSER = Parser(Language(tree_sitter_c_sharp.language()))
    return _PARSER


# --------------------------------------------------------------------------- #
# ASP.NET Core attribute routing                                              #
# --------------------------------------------------------------------------- #
# ``[HttpGet]``, ``[HttpPost("x")]``, etc. map to a verb. Class-level
# ``[Route("api/[controller]")]`` sets a prefix. The ``[controller]``
# and ``[action]`` tokens are magic placeholders expanded at runtime:
# ``[controller]`` becomes the controller class name minus the trailing
# ``Controller`` suffix; ``[action]`` becomes the method name. We
# materialise both so routes look like the real HTTP endpoint strings
# a developer would curl.
#
# ``[Route]`` on its own (no verb attribute) is also legal — it means
# "accept any verb, path lives here". We emit "*" like we do for Java's
# @RequestMapping.

_HTTP_ATTRS: Dict[str, str] = {
    "HttpGet":    "GET",
    "HttpPost":   "POST",
    "HttpPut":    "PUT",
    "HttpPatch":  "PATCH",
    "HttpDelete": "DELETE",
    "HttpHead":   "HEAD",
    "HttpOptions": "OPTIONS",
    # Verb-agnostic — present on class-level routes OR on methods that
    # should accept every verb. Mirrors Java's @RequestMapping.
    "Route":      "*",
}

# Minimal-API route-mapping method names (``app.MapGet("/x", ...)``).
# Captured as *call targets* via :func:`_h_invocation_expression`; a
# follow-up detector will promote them to endpoint nodes once we parse
# the lambda handler cleanly.
_MINIMAL_API_METHODS = {
    "MapGet", "MapPost", "MapPut", "MapPatch",
    "MapDelete", "MapHead", "MapMethods",
}


# --------------------------------------------------------------------------- #
# Visitor                                                                     #
# --------------------------------------------------------------------------- #


class _CsVisitor:
    """Recursive-descent walker over a C# parse tree.

    C# namespacing is similar to Java's: a file declares a
    ``namespace`` block, and classes inside it have fully-qualified
    names of the form ``Namespace.ClassName``. Unlike Java, a single
    file can declare *multiple* namespaces (and C# 10 added the
    "file-scoped namespace" form ``namespace X;`` which applies to
    the rest of the file). We handle both.

    Scope stack semantics:

      * Push the namespace name when entering a ``namespace_declaration``
        or ``file_scoped_namespace_declaration``.
      * Push the class qname when entering a class/interface/struct/record.
      * Push the method qname when entering a method/constructor.
      * ``_current`` is always the innermost non-None entry; ``None``
        at file root for files with no namespace declaration (legal
        in modern C# — top-level programs omit the namespace).
    """

    def __init__(self, file: str, graph: Graph, source: bytes) -> None:
        self.file = file
        self.graph = graph
        self.source = source
        self._scope: List[str] = []
        # Per-class stack of attribute route prefixes. ``""`` at the
        # bottom so method handlers that pre-join to ``self._current_prefix``
        # never see an IndexError.
        self._route_prefix: List[str] = [""]
        # Pending call edges — resolved at end-of-scan via
        # :func:`resolve_pending`. Keeps the API aligned with the Java
        # and TS visitors so :func:`static.scan` can post-pass all
        # three uniformly.
        self._pending_calls: List[Tuple[str, List[str], int]] = []
        # using-directive map (``using Foo = Bar.Baz;`` aliases plus
        # the plain ``using Foo.Bar;`` namespace imports). Not used
        # by the v0 resolver — captured for the follow-up that walks
        # qualified-name chains across files.
        self._usings: List[str] = []
        self._using_aliases: Dict[str, str] = {}

    # ----- helpers --------------------------------------------------------- #

    @property
    def _current(self) -> Optional[str]:
        return self._scope[-1] if self._scope else None

    @property
    def _current_prefix(self) -> str:
        return self._route_prefix[-1]

    def _text(self, node: TSNode) -> str:
        return self.source[node.start_byte:node.end_byte].decode(
            "utf-8", errors="replace"
        )

    def _line(self, node: TSNode) -> int:
        return node.start_point[0] + 1

    def _end_line(self, node: TSNode) -> int:
        return node.end_point[0] + 1

    def _qname(self, name: str) -> str:
        """Compose a qname using the innermost scope as prefix.

        Returns the bare ``name`` when the scope stack is empty — the
        top-level-program case where no namespace was declared.
        """
        return f"{self._current}.{name}" if self._scope else name

    def _push(self, qname: str) -> None:
        self._scope.append(qname)

    def _pop(self) -> None:
        self._scope.pop()

    def _push_prefix(self, prefix: str, controller_name: str) -> None:
        """Push a class-level route prefix.

        Expands the ASP.NET magic ``[controller]`` placeholder with
        the controller class name minus a trailing ``Controller``
        suffix (``UsersController`` → ``users``, lowercase to match
        the Microsoft docs). ``[action]`` is left for the method
        handler to expand, since that's where the method name is
        in scope.
        """
        bare = controller_name
        if bare.endswith("Controller"):
            bare = bare[:-len("Controller")]
        expanded = prefix.replace("[controller]", bare.lower())
        base = self._route_prefix[-1].rstrip("/")
        nxt = expanded if expanded.startswith("/") else f"/{expanded}"
        self._route_prefix.append(f"{base}{nxt}".rstrip("/") or "/")

    def _pop_prefix(self) -> None:
        self._route_prefix.pop()

    def _walk(self, node: TSNode) -> None:
        h = _DISPATCH.get(node.type)
        if h is not None:
            h(self, node)
        else:
            for c in node.children:
                self._walk(c)

    # ----- emit -----------------------------------------------------------  #

    def _add_module_for_namespace(self, qname: str, node: TSNode) -> None:
        """Register a namespace as a module node.

        ``add_node`` dedupes by id so the same namespace declared in
        multiple files only registers once. ``file`` points at the
        file that first registered it — informational only; the
        namespace is a *namespace*, not a file.
        """
        if qname in self.graph.nodes:
            return
        label = qname.rsplit(".", 1)[-1]
        self.graph.add_node(Node(
            id=qname, label=label, kind="module",
            file=self.file, line=self._line(node),
        ))

    def _add_class(self, qname: str, name: str, node: TSNode,
                   *, decorators: Optional[List[str]] = None,
                   signature: Optional[str] = None) -> None:
        from evariste.scanner.ast_utils import build_ast_path, extract_ts_literals
        self.graph.add_node(Node(
            id=qname, label=name, kind="class",
            file=self.file, line=self._line(node),
            end_line=self._end_line(node), parent=self._current,
            signature=signature, decorators=decorators or [],
            start_byte=node.start_byte,
            end_byte=node.end_byte,
            ast_kind=node.type,
            ast_path=build_ast_path(self._scope, node.type, name),
            literals=extract_ts_literals(node, self.source),
        ))
        if self._current is not None:
            self.graph.add_edge(Edge(
                source=self._current, target=qname, kind="contains",
            ))

    def _add_method(self, qname: str, name: str, node: TSNode, *,
                    signature: Optional[str],
                    decorators: List[str],
                    route: Optional[str]) -> None:
        from evariste.scanner.ast_utils import build_ast_path, extract_ts_literals
        kind = "endpoint" if route else "function"
        self.graph.add_node(Node(
            id=qname, label=name, kind=kind,
            file=self.file, line=self._line(node),
            end_line=self._end_line(node), parent=self._current,
            signature=signature, decorators=decorators, route=route,
            start_byte=node.start_byte,
            end_byte=node.end_byte,
            ast_kind=node.type,
            ast_path=build_ast_path(self._scope, node.type, name),
            literals=extract_ts_literals(node, self.source),
        ))
        if self._current is not None:
            self.graph.add_edge(Edge(
                source=self._current, target=qname, kind="contains",
            ))

    def _add_call_edge(self, target_name: str, line: int) -> None:
        """Queue a call edge for end-of-scan resolution.

        Mirrors the Java/TS pattern: we don't know the target's qname
        yet (it may be in another file), so we stash the bare name +
        current scope and resolve in :func:`resolve_pending` once the
        whole project has been walked.
        """
        if not target_name or not self._scope:
            return
        self._pending_calls.append(
            (target_name, list(self._scope), line),
        )

    def hand_off_pending(self, sink: List["_PendingCallCS"]) -> None:
        for target_name, scope, line in self._pending_calls:
            sink.append((target_name, scope, line))


# --------------------------------------------------------------------------- #
# Attribute parsing                                                           #
# --------------------------------------------------------------------------- #


def _attributes_on(v: _CsVisitor, node: TSNode) -> List[Tuple[str, Optional[str]]]:
    """Collect ``[Attr]`` / ``[Attr("x")]`` pairs that *precede* ``node``.

    C#'s tree-sitter grammar attaches ``attribute_list`` children
    directly on the declaration (``class_declaration``,
    ``method_declaration``, etc.) rather than keeping them in a
    sibling ``modifiers`` block the way Java does. We scan the
    declaration's children for ``attribute_list`` nodes and pull the
    attribute names + their first string-literal argument.

    Returns a flat list of ``(name, string_arg_or_None)`` pairs.
    """
    out: List[Tuple[str, Optional[str]]] = []
    for child in node.children:
        if child.type != "attribute_list":
            continue
        for attr in child.named_children:
            if attr.type != "attribute":
                continue
            # ``attribute`` has a ``name`` field + an optional
            # ``attribute_argument_list``. The name may be an
            # identifier (``HttpGet``) or a qualified name
            # (``Microsoft.AspNetCore.Mvc.HttpGet``) — we take the
            # tail segment in either case so our dispatch stays
            # unqualified.
            name_node = attr.child_by_field_name("name")
            if name_node is None:
                # Older grammar versions use ``qualified_name`` as the
                # first child without a field name — fall back.
                name_node = attr.named_children[0] if attr.named_children else None
            if name_node is None:
                continue
            raw_name = v._text(name_node)
            tail = raw_name.rsplit(".", 1)[-1]
            # Strip generic suffix (``[HttpGet<string>]`` is rare but legal).
            tail = tail.split("<", 1)[0].strip()

            arg: Optional[str] = None
            args_node = None
            for c in attr.children:
                if c.type == "attribute_argument_list":
                    args_node = c
                    break
            if args_node is not None:
                for arg_child in args_node.named_children:
                    if arg_child.type != "attribute_argument":
                        continue
                    # First positional string literal wins.
                    for cc in arg_child.named_children:
                        if cc.type == "string_literal":
                            arg = _strip_quotes(v._text(cc))
                            break
                    if arg is not None:
                        break
            out.append((tail, arg))
    return out


_QUOTE_RE = re.compile(r'^[@$]*"(.*)"$|^@?"(.*)"$', re.DOTALL)


def _strip_quotes(s: str) -> str:
    """Strip C#'s string-literal quoting.

    C# supports regular ``"..."``, verbatim ``@"..."``, interpolated
    ``$"..."``, and interpolated-verbatim ``$@"..."``. For our purposes
    (recovering the literal path for a route attribute) we only care
    about the *content* between the outer double quotes. Interpolation
    holes (``{expr}``) survive untouched — our route handling leaves
    the hole in place so it's visible in the ``route`` string on the
    endpoint node (e.g. ``/users/{id}`` reads the same as it would in
    JAX-RS / Flask / FastAPI).
    """
    s = s.strip()
    for prefix in ('$@"', '@$"', '$"', '@"'):
        if s.startswith(prefix) and s.endswith('"'):
            return s[len(prefix):-1]
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1]
    return s


def _compose_route(verb: str, path: Optional[str], prefix: str,
                   method_name: str) -> str:
    """Compose the full HTTP route string.

    ``[action]`` placeholder is expanded here using the method name
    (lowercased). Path is slash-normalised; empty path falls back to
    the prefix alone. The verb is always kept — ``*`` for
    ``[Route]`` without an http-verb attribute.
    """
    expanded_path = (path or "").replace("[action]", method_name.lower())
    base = prefix.rstrip("/")
    if not expanded_path:
        return f"{verb} {base or '/'}".strip()
    tail = expanded_path if expanded_path.startswith("/") else f"/{expanded_path}"
    full = f"{base}{tail}".rstrip("/") or "/"
    return f"{verb} {full}"


# --------------------------------------------------------------------------- #
# Handlers                                                                    #
# --------------------------------------------------------------------------- #


def _h_using_directive(v: _CsVisitor, node: TSNode) -> None:
    """Capture ``using Foo.Bar;`` and ``using Alias = Foo.Bar.Baz;``.

    Stored on the visitor but not yet used by resolution — the v0
    resolver is scope-walk only. Kept so a follow-up pass that does
    cross-file qname lookup has the data available.
    """
    # Alias form: has a ``name_equals`` child.
    alias_node = None
    for c in node.children:
        if c.type == "name_equals":
            alias_node = c
            break
    if alias_node is not None:
        # ``name_equals`` wraps the alias identifier.
        alias_id = None
        for c in alias_node.children:
            if c.type == "identifier":
                alias_id = v._text(c)
                break
        # Target is the thing after the ``=``.
        target = None
        for c in node.named_children:
            if c.type in {"qualified_name", "identifier"}:
                target = v._text(c)
        if alias_id and target:
            v._using_aliases[alias_id] = target
        return

    # Plain namespace import.
    for c in node.named_children:
        if c.type in {"qualified_name", "identifier"}:
            v._usings.append(v._text(c))
            return


def _h_namespace_declaration(v: _CsVisitor, node: TSNode) -> None:
    """``namespace Foo.Bar { ... }`` — the traditional block form.

    The tree-sitter-c-sharp grammar does NOT expose a ``body`` field
    on this node — the member declarations live inside a child
    ``declaration_list``. So we locate the body by node type rather
    than by field name.
    """
    name_node = node.child_by_field_name("name")
    if name_node is None:
        for c in node.named_children:
            if c.type in {"qualified_name", "identifier"}:
                name_node = c
                break
    if name_node is None:
        for c in node.children:
            v._walk(c)
        return
    ns = v._text(name_node)
    qname = f"{v._current}.{ns}" if v._current else ns
    v._add_module_for_namespace(qname, node)
    v._push(qname)
    for c in node.children:
        if c is name_node:
            continue
        if c.type == "declaration_list":
            for inner in c.children:
                v._walk(inner)
        else:
            v._walk(c)
    v._pop()


def _h_file_scoped_namespace(v: _CsVisitor, node: TSNode) -> None:
    """``namespace Foo.Bar;`` — C# 10 file-scoped form.

    Applies to the rest of the file. Grammar-wise it's a sibling of
    the file-root ``compilation_unit``; we push the namespace scope
    once and walk every following sibling under it.
    """
    name_node = node.child_by_field_name("name")
    if name_node is None:
        for c in node.named_children:
            if c.type in {"qualified_name", "identifier"}:
                name_node = c
                break
    if name_node is None:
        return
    ns = v._text(name_node)
    qname = ns
    v._add_module_for_namespace(qname, node)
    v._push(qname)
    # Walk siblings — the file-scoped namespace is terminal; everything
    # declared below it is implicitly in-scope. In the parse tree,
    # file-scoped namespaces are usually children of ``compilation_unit``
    # with their member declarations as *siblings* following them. We
    # defensively walk any children of the namespace node itself first,
    # then let the compilation_unit walker continue (it iterates all
    # siblings).
    for c in node.children:
        if c is not name_node and c.type != "attribute_list":
            v._walk(c)
    # Note: we deliberately DO NOT pop here — the file-scoped namespace
    # covers the rest of the file. The visitor stack cleans up when the
    # top-level walk returns, which is fine because we only ever hold
    # one file at a time.


def _h_type_declaration(v: _CsVisitor, node: TSNode) -> None:
    """Handle class / interface / struct / record declarations uniformly.

    All four share the same shape in the grammar: an attribute list
    (optional), modifiers, the type kind keyword, a ``name`` field,
    an optional type-parameter list, an optional base-list, and a
    body (``declaration_list``). We only need the name + body for
    v0; attribute parsing feeds the class-level route prefix.
    """
    name_node = node.child_by_field_name("name")
    if name_node is None:
        for c in node.children:
            v._walk(c)
        return
    name = v._text(name_node)
    qname = v._qname(name)

    attrs = _attributes_on(v, node)
    decorators = [n for n, _ in attrs]

    # Class-level [Route(...)] feeds the route prefix stack.
    class_prefix: Optional[str] = None
    for aname, arg in attrs:
        if aname == "Route" and arg:
            class_prefix = arg
            break

    bases_node = node.child_by_field_name("bases")
    signature = v._text(bases_node) if bases_node else None

    v._add_class(qname, name, node, decorators=decorators, signature=signature)
    v._push(qname)
    if class_prefix:
        v._push_prefix(class_prefix, name)
    else:
        v._route_prefix.append(v._route_prefix[-1])  # inherit

    # Member declarations live in a child ``declaration_list`` — the
    # grammar doesn't expose it as a named field. Walk it by type.
    for c in node.children:
        if c is name_node:
            continue
        if c.type == "declaration_list":
            for inner in c.children:
                v._walk(inner)
        else:
            v._walk(c)

    v._pop_prefix()
    v._pop()


def _h_method_declaration(v: _CsVisitor, node: TSNode) -> None:
    """Methods + their routing attributes."""
    name_node = node.child_by_field_name("name")
    if name_node is None:
        for c in node.children:
            v._walk(c)
        return
    name = v._text(name_node)
    qname = v._qname(name)

    attrs = _attributes_on(v, node)
    decorators = [n for n, _ in attrs]

    route: Optional[str] = None
    for aname, arg in attrs:
        if aname in _HTTP_ATTRS:
            route = _compose_route(_HTTP_ATTRS[aname], arg,
                                   v._current_prefix, name)
            break

    params_node = node.child_by_field_name("parameters")
    signature = v._text(params_node) if params_node else None

    v._add_method(qname, name, node, signature=signature,
                  decorators=decorators, route=route)

    v._push(qname)
    # The grammar doesn't name the method body with a "body" field;
    # the body is a ``block`` child, and expression-bodied methods
    # use ``arrow_expression_clause`` instead. Walk whichever is
    # present (plus any following statements) so nested invocations
    # register as call edges.
    body = node.child_by_field_name("body")
    if body is None:
        for c in node.children:
            if c.type in {"block", "arrow_expression_clause"}:
                body = c
                break
    if body is not None:
        v._walk(body)
    v._pop()


def _h_constructor_declaration(v: _CsVisitor, node: TSNode) -> None:
    """Constructors: ``public Foo(IService s) { ... }``.

    The constructor's name in the AST is a bare ``identifier`` whose
    text matches the owning class. We register a method node named
    after the class so ``inspect Foo`` surfaces the ctor alongside
    other methods on the same class.
    """
    name_node = node.child_by_field_name("name")
    if name_node is None:
        for c in node.children:
            if c.type == "identifier":
                name_node = c
                break
    if name_node is None:
        for c in node.children:
            v._walk(c)
        return
    name = v._text(name_node)
    qname = v._qname(name)

    attrs = _attributes_on(v, node)
    decorators = [n for n, _ in attrs]

    params_node = node.child_by_field_name("parameters")
    signature = v._text(params_node) if params_node else None

    v._add_method(qname, name, node, signature=signature,
                  decorators=decorators, route=None)

    v._push(qname)
    body = node.child_by_field_name("body")
    if body is None:
        for c in node.children:
            if c.type in {"block", "arrow_expression_clause"}:
                body = c
                break
    if body is not None:
        v._walk(body)
    v._pop()


def _h_invocation_expression(v: _CsVisitor, node: TSNode) -> None:
    """``foo.Bar(...)`` and ``Bar(...)``.

    We extract the callee's *simple name* (the trailing segment of
    a member-access chain) and queue a pending call. The resolver
    performs scope-walk resolution at end of scan.
    """
    fn_node = node.child_by_field_name("function")
    if fn_node is None:
        # Walk children anyway so nested invocations in the args list
        # don't go unnoticed.
        for c in node.children:
            v._walk(c)
        return

    target = _extract_invocation_name(v, fn_node)
    if target:
        v._add_call_edge(target, v._line(node))

    # Walk args + nested calls.
    for c in node.children:
        if c is not fn_node:
            v._walk(c)


def _h_object_creation(v: _CsVisitor, node: TSNode) -> None:
    """``new Foo(...)``.

    Treated as a call to the ``Foo`` ctor. Target is the raw type
    name (post generic strip). Walked exactly like
    ``invocation_expression`` so nested ``new`` calls in args get
    counted too.
    """
    type_node = node.child_by_field_name("type")
    if type_node is None:
        for c in node.children:
            v._walk(c)
        return
    type_text = v._text(type_node)
    # Strip generics.
    bare = type_text.split("<", 1)[0]
    tail = bare.rsplit(".", 1)[-1].strip()
    if tail:
        v._add_call_edge(tail, v._line(node))
    for c in node.children:
        if c is not type_node:
            v._walk(c)


def _extract_invocation_name(v: _CsVisitor, fn_node: TSNode) -> Optional[str]:
    """Return the simple name of a call target.

    Cases:
      * identifier                 → the name
      * member_access_expression   → the trailing ``name`` field
      * generic_name               → the identifier (strip <T>)
      * invocation_expression      → recurse on the inner function
                                     (``getFoo()()`` style)
    """
    t = fn_node.type
    if t == "identifier":
        return v._text(fn_node)
    if t == "member_access_expression":
        name_node = fn_node.child_by_field_name("name")
        if name_node is not None:
            return _extract_invocation_name(v, name_node)
        # Fallback: last named child.
        if fn_node.named_children:
            return _extract_invocation_name(v, fn_node.named_children[-1])
        return None
    if t == "generic_name":
        for c in fn_node.children:
            if c.type == "identifier":
                return v._text(c)
        return None
    if t == "invocation_expression":
        inner = fn_node.child_by_field_name("function")
        return _extract_invocation_name(v, inner) if inner else None
    # ``qualified_name`` or anything else — take the trailing identifier.
    text = v._text(fn_node)
    tail = text.rsplit(".", 1)[-1]
    tail = tail.split("<", 1)[0].strip()
    return tail or None


# --------------------------------------------------------------------------- #
# Dispatch table                                                              #
# --------------------------------------------------------------------------- #
# Node-type → handler. Keeping this at module scope (rather than a
# class attribute) matches the Java and TS visitors and gives us one
# dict lookup per walked node instead of a dynamic attribute resolve.
# Any node not in this table has its children walked uniformly by
# :meth:`_CsVisitor._walk`'s else-branch.

_DISPATCH: Dict[str, Any] = {
    "using_directive":                 _h_using_directive,
    "namespace_declaration":           _h_namespace_declaration,
    "file_scoped_namespace_declaration": _h_file_scoped_namespace,
    "class_declaration":               _h_type_declaration,
    "interface_declaration":           _h_type_declaration,
    "struct_declaration":              _h_type_declaration,
    "record_declaration":              _h_type_declaration,
    "method_declaration":              _h_method_declaration,
    "constructor_declaration":         _h_constructor_declaration,
    "invocation_expression":           _h_invocation_expression,
    "object_creation_expression":      _h_object_creation,
}


# --------------------------------------------------------------------------- #
# Public entry point                                                          #
# --------------------------------------------------------------------------- #


# ``_PendingCallCS`` is the row shape stored on the graph until
# :func:`resolve_pending` runs. We type-alias it for readability.
_PendingCallCS = Tuple[str, List[str], int]  # (target_name, scope, line)


def scan_file(path: Path, root: Path, graph: Graph) -> None:  # noqa: ARG001
    """Parse a single ``.cs`` file and merge into ``graph``.

    ``root`` is accepted for parity with :func:`static_ts.scan_file`
    and :func:`static_java.scan_file`; it isn't used today because C#
    doesn't need the project-root path for qname composition (the
    namespace does that work).
    """
    if path.suffix.lower() not in SUPPORTED_EXTS:
        raise ValueError(f"unsupported extension: {path}")
    if _IMPORT_ERROR:
        raise RuntimeError(
            f"tree-sitter-c-sharp not importable: {_IMPORT_ERROR}. "
            "Install with: pip install tree-sitter tree-sitter-c-sharp"
        )
    try:
        source = path.read_bytes()
    except OSError:
        return
    try:
        tree = _parser().parse(source)
    except Exception:
        return

    visitor = _CsVisitor(file=str(path), graph=graph, source=source)
    visitor._walk(tree.root_node)

    sink = getattr(graph, "_cs_pending_calls", None)
    if sink is None:
        sink = []
        graph._cs_pending_calls = sink  # type: ignore[attr-defined]
    visitor.hand_off_pending(sink)


def resolve_pending(graph: Graph) -> None:
    """Resolve pending call edges after every file has been visited.

    v0 strategy: for each ``(target_name, scope, line)``, walk the
    scope outward and emit an edge to the first class/method/function
    whose simple label matches ``target_name``. Falls through
    silently when no match exists — matches the Java/TS visitors'
    "best-effort structural call graph" shape.
    """
    sink: Optional[List[_PendingCallCS]] = getattr(
        graph, "_cs_pending_calls", None,
    )
    if not sink:
        return

    # Build a fast reverse index: simple_label → list of candidate ids.
    # Keyed on label so we can resolve ``foo.Bar()`` → any class with
    # a ``Bar`` method / member. This matches the Java visitor's
    # "sibling-class first, then global" fallback shape.
    label_index: Dict[str, List[str]] = {}
    for node in graph.nodes.values():
        if node.kind in {"function", "class", "endpoint"}:
            label_index.setdefault(node.label, []).append(node.id)

    for target_name, scope, line in sink:
        if not scope:
            continue
        candidates = label_index.get(target_name)
        if not candidates:
            continue
        # Prefer the candidate whose qname shares the longest prefix
        # with the enclosing scope — that approximates "closest
        # sibling". For ties the first registered wins (file order).
        caller_qname = scope[-1]
        best_target: Optional[str] = None
        best_score = -1
        for cid in candidates:
            score = _longest_common_prefix(caller_qname, cid)
            if score > best_score:
                best_score = score
                best_target = cid
        if best_target is None:
            continue
        # :class:`Edge` tracks call sites as a list of lines on
        # ``call_lines``, not a single ``line`` field. Match the
        # existing Java / Python resolvers.
        existing = graph.find_edge(caller_qname, best_target, kind="call")
        if existing is None:
            graph.add_edge(Edge(
                source=caller_qname, target=best_target, kind="call",
                call_lines=[line] if line else [],
            ))
        elif line and line not in existing.call_lines:
            existing.call_lines.append(line)

    # Drain the sink so a subsequent :func:`scan` call doesn't
    # double-resolve. Follows the exact pattern of the Java visitor's
    # post-pass.
    sink.clear()


def _longest_common_prefix(a: str, b: str) -> int:
    """Count matching leading characters (same simple approximation
    used by the Java resolver). Cheap enough to run inside the inner
    resolver loop."""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i
