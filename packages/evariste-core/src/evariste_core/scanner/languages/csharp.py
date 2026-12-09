"""Tree-sitter–based C# scanner."""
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

from evariste_core.graph.model import Edge, Graph, Node
from evariste_core.scanner.languages._common import TSVisitorBase


SUPPORTED_EXTS = {".cs"}

_PARSER: Optional[Parser] = None


def _parser() -> Parser:
    """Return a process-wide cached C# parser."""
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


# ASP.NET Core attribute routing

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
_MINIMAL_API_METHODS = {
    "MapGet", "MapPost", "MapPut", "MapPatch",
    "MapDelete", "MapHead", "MapMethods",
}


# Visitor


class _CsVisitor(TSVisitorBase):
    """Recursive-descent walker over a C# parse tree."""

    def __init__(self, file: str, graph: Graph, source: bytes) -> None:
        self.file = file
        self.graph = graph
        self.source = source
        self._scope: List[str] = []
        self._route_prefix: List[str] = [""]
        self._pending_calls: List[Tuple[str, List[str], int]] = []
        self._usings: List[str] = []
        self._using_aliases: Dict[str, str] = {}

    @property
    def _current_prefix(self) -> str:
        return self._route_prefix[-1]

    def _push(self, qname: str) -> None:
        self._scope.append(qname)

    def _pop(self) -> None:
        self._scope.pop()

    def _push_prefix(self, prefix: str, controller_name: str) -> None:
        """Push a class-level route prefix."""
        bare = controller_name.removesuffix("Controller")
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

    def _add_module_for_namespace(self, qname: str, node: TSNode) -> None:
        """Register a namespace as a module node."""
        if qname not in self.graph.nodes:
            self.graph.add_node(Node(
                id=qname, label=qname.rsplit(".", 1)[-1], kind="module",
                file=self.file, line=self._line(node),
            ))

    def _add_class(self, qname: str, name: str, node: TSNode,
                   *, decorators: Optional[List[str]] = None,
                   signature: Optional[str] = None) -> None:
        self._emit_symbol(qname, name, "class", node, signature=signature, decorators=decorators)

    def _add_method(self, qname: str, name: str, node: TSNode, *,
                    signature: Optional[str],
                    decorators: List[str],
                    route: Optional[str]) -> None:
        kind = "endpoint" if route else "function"
        self._emit_symbol(qname, name, kind, node, signature=signature, decorators=decorators, route=route)

    def _add_call_edge(self, target_name: str, line: int) -> None:
        """Queue a call edge for end-of-scan resolution."""
        if not target_name or not self._scope:
            return
        self._pending_calls.append(
            (target_name, list(self._scope), line),
        )

    def hand_off_pending(self, sink: List["_PendingCallCS"]) -> None:
        for target_name, scope, line in self._pending_calls:
            sink.append((target_name, scope, line))


# Attribute parsing


def _attributes_on(v: _CsVisitor, node: TSNode) -> List[Tuple[str, Optional[str]]]:
    """Collect ``[Attr]`` / ``[Attr("x")]`` pairs that *precede* ``node``."""
    out: List[Tuple[str, Optional[str]]] = []
    for child in node.children:
        if child.type != "attribute_list":
            continue
        for attr in child.named_children:
            if attr.type != "attribute":
                continue
            # ``attribute`` has a ``name`` field + an optional ``attribute_argument_list``.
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
    """Strip C#'s string-literal quoting."""
    s = s.strip()
    for prefix in ('$@"', '@$"', '$"', '@"'):
        if s.startswith(prefix) and s.endswith('"'):
            return s[len(prefix):-1]
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1]
    return s


def _compose_route(verb: str, path: Optional[str], prefix: str,
                   method_name: str) -> str:
    """Compose the full HTTP route string."""
    expanded_path = (path or "").replace("[action]", method_name.lower())
    base = prefix.rstrip("/")
    if not expanded_path:
        return f"{verb} {base or '/'}".strip()
    tail = expanded_path if expanded_path.startswith("/") else f"/{expanded_path}"
    full = f"{base}{tail}".rstrip("/") or "/"
    return f"{verb} {full}"


# Handlers


def _h_using_directive(v: _CsVisitor, node: TSNode) -> None:
    """Capture ``using Foo.Bar;`` and ``using Alias = Foo.Bar.Baz;``."""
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
    """``namespace Foo.Bar { ... }`` — the traditional block form."""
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
    """``namespace Foo.Bar;`` — C# 10 file-scoped form."""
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
    # Walk siblings — the file-scoped namespace is terminal; everything declared below it is implicitly in-scope.
    for c in node.children:
        if c is not name_node and c.type != "attribute_list":
            v._walk(c)
    # Note: we deliberately DO NOT pop here — the file-scoped namespace covers the rest of the file.


def _h_type_declaration(v: _CsVisitor, node: TSNode) -> None:
    """Handle class / interface / struct / record declarations uniformly."""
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
    # The grammar doesn't name the method body with a "body" field; the body is a ``block`` child, and.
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
    """Constructors: ``public Foo(IService s) { ... }``."""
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
    """``foo.Bar(...)`` and ``Bar(...)``."""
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
    """``new Foo(...)``."""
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
    """Return the simple name of a call target."""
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


# Dispatch table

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


# Public entry point


# ``_PendingCallCS`` is the row shape stored on the graph until
# :func:`resolve_pending` runs. We type-alias it for readability.
_PendingCallCS = Tuple[str, List[str], int]  # (target_name, scope, line)


def scan_file(path: Path, root: Path, graph: Graph) -> None:  # noqa: ARG001
    """Parse a single ``.cs`` file and merge into ``graph``."""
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
    """Resolve pending call edges after every file has been visited."""
    sink: Optional[List[_PendingCallCS]] = getattr(graph, "_cs_pending_calls", None)
    if not sink:
        return

    label_index: Dict[str, List[str]] = {}
    for node in graph.nodes.values():
        if node.kind in {"function", "class", "endpoint"}:
            label_index.setdefault(node.label, []).append(node.id)

    for target_name, scope, line in sink:
        candidates = label_index.get(target_name) if scope else None
        if not candidates:
            continue
        caller_qname = scope[-1]
        best_target = max(candidates, key=lambda cid: _longest_common_prefix(caller_qname, cid))
        graph.add_edge(Edge(
            source=caller_qname, target=best_target, kind="call",
            call_lines=[line] if line else [],
        ))

    sink.clear()


def _longest_common_prefix(a: str, b: str) -> int:
    """Count matching leading characters."""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
