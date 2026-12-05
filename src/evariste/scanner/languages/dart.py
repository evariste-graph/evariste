"""
Tree-sitter–based Dart / Flutter scanner.

Same contract as :mod:`evariste.scanner.languages.csharp`: walk a parse tree, emit
:class:`Node` / :class:`Edge` into the shared :class:`Graph`, queue
cross-file work for :func:`resolve_pending`.

What the graph gets from a Flutter app
======================================
* ``module`` per ``.dart`` file, ``class`` for classes / mixins /
  extensions / enums, ``function`` for methods, constructors, getters,
  setters and top-level functions.
* ``call`` edges. Widget construction is a call (``ProfileCard(...)``,
  ``const Foo()``, ``new Foo()``), so ``build`` → child widgets is the
  widget tree, and ``createState`` → ``_FooState`` ties a
  ``StatefulWidget`` to its state class.
* Flutter roles in ``pattern``: ``flutter_widget`` (stateless /
  stateful / consumer / hook widgets), ``flutter_state``
  (``State<T>``), ``flutter_bloc`` / ``flutter_notifier`` for common
  state-management bases.
* Navigation: routes registered with ``GoRoute(path:, builder:)``,
  ``GetPage(name:, page:)`` or ``MaterialApp(routes: {'/x': …})`` tag
  the target widget with a ``route:/x`` decorator, and
  ``Navigator.pushNamed`` / ``context.go`` / ``context.push`` /
  ``Get.toNamed`` become ``navigates`` edges to that widget.
* HTTP: ``http.get(Uri.parse(...))``, ``dio.post('/x')``,
  ``client.get(Uri.https(host, '/x'))`` become ``http_calls`` on the
  enclosing function, so the front→back linker can join them to
  backend endpoints. Calls through app-level API wrappers and URL
  constants go through the same generic inference as JS/TS
  (:func:`evariste.scanner.languages.typescript._resolve_http_wrappers`).

Dart's grammar does not nest calls: ``api.send(url: x)`` is the run of
siblings ``identifier``, ``selector(.send)``, ``selector((url: x))``.
:meth:`_DartVisitor._walk_children` reads calls off those runs.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:                                                                   # pragma: no cover
    from tree_sitter import Language, Node as TSNode, Parser
    import tree_sitter_dart
    _IMPORT_ERROR: Optional[str] = None
except Exception as e:                                                 # pragma: no cover
    Language = Parser = TSNode = object  # type: ignore[misc,assignment]
    tree_sitter_dart = None  # type: ignore[assignment]
    _IMPORT_ERROR = f"{type(e).__name__}: {e}"

from evariste.graph.model import Edge, Graph, Node
from evariste.scanner.languages.typescript import (
    UrlPart,
    _BODY_KEYS,
    _HTTP_VERBS,
    _URL_KEYS,
    _UrlConstants,
    _coerce_http_path,
    _worth_recording,
)

SUPPORTED_EXTS = {".dart"}

_PARSER: Optional[Parser] = None


def _parser() -> Parser:
    global _PARSER
    if _PARSER is not None:
        return _PARSER
    if _IMPORT_ERROR:
        raise RuntimeError(
            f"tree-sitter-dart not importable: {_IMPORT_ERROR}. "
            "Install with: pip install tree-sitter tree-sitter-dart"
        )
    _PARSER = Parser(Language(tree_sitter_dart.language()))
    return _PARSER


# --------------------------------------------------------------------------- #
# Flutter vocabulary                                                          #
# --------------------------------------------------------------------------- #
_WIDGET_BASES = frozenset({
    "StatelessWidget", "StatefulWidget", "InheritedWidget",
    "ConsumerWidget", "ConsumerStatefulWidget", "HookWidget",
    "HookConsumerWidget", "StatelessHookWidget", "GetView", "GetWidget",
    "RenderObjectWidget", "LeafRenderObjectWidget",
    "SingleChildRenderObjectWidget", "ProxyWidget", "InheritedNotifier",
})
_STATE_BASES = frozenset({"State", "ConsumerState"})
_STATE_MGMT_BASES = {
    "Bloc": "flutter_bloc", "Cubit": "flutter_bloc",
    "ChangeNotifier": "flutter_notifier", "ValueNotifier": "flutter_notifier",
    "StateNotifier": "flutter_notifier", "Notifier": "flutter_notifier",
    "AsyncNotifier": "flutter_notifier", "GetxController": "flutter_notifier",
}
# Route registration: constructor → (path label, widget label).
_ROUTE_CTORS = {
    "GoRoute": ("path", "builder"),
    "GetPage": ("name", "page"),
    "AutoRoute": ("path", "page"),
}
_NAV_METHODS = frozenset({
    "pushNamed", "pushReplacementNamed", "popAndPushNamed",
    "pushNamedAndRemoveUntil", "restorablePushNamed",
    "go", "push", "pushReplacement", "replace",
    "toNamed", "offNamed", "offAllNamed",
})
# Receivers whose ``.get`` / ``.post`` / … is an HTTP request.
_HTTP_RECEIVERS = frozenset({"http", "dio", "client", "httpclient", "api", "apiclient"})


def _http_verb(target: str, n_positional: int) -> Tuple[Optional[str], int]:
    """``get`` → (get, 0); dart:io ``get(host, port, path)`` → (get, 2);
    ``getUrl(uri)`` → (get, 0)."""
    t = target.lower()
    if t.endswith("url") and t[:-3] in _HTTP_VERBS:
        return t[:-3], 0
    if t in _HTTP_VERBS:
        return t, 2 if n_positional >= 3 else 0
    return None, 0


_CORE_METHODS = frozenset({
    # Dart / Flutter SDK methods so common that a bare label match on
    # an app method with the same name would be noise.
    "add", "addAll", "remove", "clear", "contains", "map", "where",
    "forEach", "toList", "toSet", "then", "catchError", "listen",
    "cancel", "dispose", "close", "toString", "of", "maybeOf", "watch",
    "read", "select", "length", "isEmpty", "isNotEmpty", "first",
    "last", "join", "split", "trim", "parse", "tryParse", "format",
    "setState", "initState", "didChangeDependencies", "build",
    "jsonEncode", "jsonDecode", "print", "debugPrint",
})


# --------------------------------------------------------------------------- #
# Visitor                                                                     #
# --------------------------------------------------------------------------- #

# target, scope, line, receiver name, receiver's declared type
_PendingCall = Tuple[str, List[str], int, Optional[str], Optional[str]]


class _DartVisitor:
    def __init__(self, module: str, file: str, graph: Graph, source: bytes) -> None:
        self.module = module
        self.file = file
        self.graph = graph
        self.source = source
        self._scope: List[str] = [module]
        self._class: List[str] = []           # short class names
        self._params: List[set] = [set()]
        # Declared types: ``final Repo _repo;`` / ``final r = Repo();``.
        self.field_types: Dict[Tuple[str, str], str] = {}
        self._local_types: List[Dict[str, str]] = [{}]
        # Locals per function: name → URL parts of its initializer. A
        # local shadows any constant of the same name.
        self._locals: List[Dict[str, List[UrlPart]]] = [{}]
        self.pending: List[_PendingCall] = []
        # Route paths are URL parts so ``Routes.home`` constants resolve
        # later. Nested ``GoRoute``s push their path for children.
        self.routes: List[Tuple[List[List[UrlPart]], List[str]]] = []
        self._route_stack: List[List[UrlPart]] = []
        self._route_pushed = False
        self.navs: List[Tuple[str, List[List[UrlPart]], int]] = []
        self.url_constants: List[Tuple[str, str, str]] = []
        self.const_parts: List[Tuple[str, str, List[UrlPart]]] = []
        self.http_prims: List[Dict[str, Any]] = []
        self.call_sites: List[Dict[str, Any]] = []
        graph.add_node(Node(id=module, label=module.rsplit(".", 1)[-1],
                            kind="module", file=file, line=1))

    # ----- small helpers --------------------------------------------------- #

    def text(self, node: TSNode) -> str:
        return self.source[node.start_byte:node.end_byte].decode("utf-8", "replace")

    def line(self, node: TSNode) -> int:
        return node.start_point[0] + 1

    @property
    def scope(self) -> str:
        return self._scope[-1]

    def add_node(self, qname: str, label: str, kind: str, node: TSNode, *,
                 end: Optional[TSNode] = None, signature: Optional[str] = None,
                 decorators: Optional[List[str]] = None,
                 pattern: Optional[List[str]] = None) -> None:
        from evariste.scanner.ast_utils import build_ast_path, extract_ts_literals
        end_node = end or node
        self.graph.add_node(Node(
            id=qname, label=label, kind=kind, file=self.file,
            line=self.line(node), end_line=end_node.end_point[0] + 1,
            parent=self.scope, signature=signature,
            decorators=decorators or [], pattern=pattern or None,
            start_byte=node.start_byte,
            end_byte=end_node.end_byte,
            ast_kind=node.type,
            ast_path=build_ast_path(self._scope, node.type, label),
            literals=extract_ts_literals(end_node, self.source),
        ))
        self.graph.add_edge(Edge(source=self.scope, target=qname, kind="contains"))

    # ----- traversal ------------------------------------------------------- #

    def walk(self, node: TSNode) -> None:
        h = _DISPATCH.get(node.type)
        if h is not None:
            h(self, node)
        else:
            self._walk_children(node)

    def _walk_children(self, node: TSNode) -> None:
        """Walk children, reading call chains off sibling runs.

        ``chain`` holds the names seen so far in the current postfix
        run: ``api`` → ``api, send`` → call(send, receiver=api).
        """
        children = list(node.children)
        i = 0
        chain: List[Optional[str]] = []
        while i < len(children):
            c = children[i]
            if c.type in ("selector", "cascade_section", "argument_part"):
                arg_part = c if c.type == "argument_part" else _child(c, "argument_part")
                if c.type == "cascade_section":
                    sel = _child(c, "cascade_selector")
                    name = _ident(self, sel) if sel is not None else None
                    chain = [None, name]
                if arg_part is None:
                    chain.append(_selector_name(self, c))
                else:
                    target = chain[-1] if chain else None
                    receiver = [n for n in chain[:-1] if n]
                    self.on_call(target, receiver, _child(arg_part, "arguments"), c)
                    chain.append(None)
                pushed, self._route_pushed = self._route_pushed, False
                for cc in c.children:
                    if cc.type not in ("unconditional_assignable_selector",
                                       "conditional_assignable_selector",
                                       "cascade_selector"):
                        self.walk(cc)
                if pushed:
                    self._route_stack.pop()
            elif c.is_named:
                if c.type == "identifier":
                    chain = [self.text(c)]
                elif c.type in ("this", "super"):
                    chain = [c.type]
                else:
                    chain = [None]
                    self.walk(c)
            i += 1

    def push_fn(self, qname: str, params: set) -> None:
        self._scope.append(qname)
        self._params.append(params)
        self._local_types.append({})
        self._locals.append({})

    def pop_fn(self) -> None:
        self._scope.pop()
        self._params.pop()
        self._local_types.pop()
        self._locals.pop()

    def type_of(self, name: Optional[str]) -> Optional[str]:
        if not name:
            return None
        for frame in reversed(self._local_types):
            if name in frame:
                return frame[name]
        if self._class:
            return self.field_types.get((self._class[-1], name))
        return None

    def record_type(self, name: str, decl: TSNode, value: List[TSNode]) -> None:
        """Declared type, else the class of a ``Foo(...)`` initializer."""
        t = _child(decl, "type_identifier")
        typ = self.text(t) if t is not None else None
        if typ is None and len(value) >= 2 and value[0].type == "identifier" \
                and value[1].type == "selector":
            head = self.text(value[0])
            typ = head if head[:1].isupper() else None
        if typ is None and value and value[0].type in ("const_object_expression", "new_expression"):
            t = _child(value[0], "type_identifier")
            typ = self.text(t) if t is not None else None
        if not typ:
            return
        if len(self._scope) == 2 and self._class:
            self.field_types[(self._class[-1], name)] = typ
        else:
            self._local_types[-1][name] = typ

    # ----- calls ----------------------------------------------------------- #

    def on_call(self, target: Optional[str], receiver: List[str],
                arguments: Optional[TSNode], at: TSNode) -> None:
        if not target:
            return
        line = self.line(at)
        recv = receiver[-1] if receiver else None
        self.pending.append((target, list(self._scope), line, recv, self.type_of(recv)))
        positional, named = _split_args(self, arguments)

        if target in _ROUTE_CTORS:
            self._route_ctor(target, named)
        elif target in ("MaterialApp", "CupertinoApp", "GetMaterialApp") and "routes" in named:
            self._routes_map(named["routes"])
        if target in _NAV_METHODS and positional:
            params = self._params[-1]
            self.navs.append((self.scope,
                              [_expr_parts(self, a, params) for a in positional[:2]],
                              line))

        verb, url_index = _http_verb(target, len(positional))
        if verb and recv and recv.lstrip("_").lower() in _HTTP_RECEIVERS \
                and len(positional) > url_index:
            self._http_prim(verb, recv.lstrip("_"), positional[url_index], named, line)
            return
        self._call_site(target, positional, named, line)

    def _http_prim(self, verb: str, client: str, url_arg: List[TSNode],
                   named: Dict[str, List[TSNode]], line: int) -> None:
        parts = _expr_parts(self, url_arg, self._params[-1])
        method = _HTTP_VERBS[verb]
        lit = _literal_only(parts)
        if lit is not None and not lit.startswith("{}"):
            node = self.graph.nodes.get(self.scope)
            if node is not None:
                node.http_calls = (node.http_calls or []) + [{
                    "method": method, "url": _coerce_http_path(lit),
                    "line": line, "client": client,
                }]
            return
        has_body = bool(_BODY_KEYS & set(named)) if method in ("POST", "PUT", "PATCH") else None
        self.http_prims.append({
            "caller": self.scope, "line": line, "url": parts, "method": method,
            "client": client, "has_body": has_body,
            "has_params": bool(self._params[-1]),
        })

    def _call_site(self, target: str, positional: List[List[TSNode]],
                   named: Dict[str, List[TSNode]], line: int) -> None:
        params = self._params[-1]
        summaries: List[dict] = []
        url_key = next((k for k in _URL_KEYS if k in named), None)
        if url_key is not None:
            method = None
            if "method" in named:
                raw = _string_value(self, named["method"])
                if raw and raw.upper() in ("GET", "POST", "PUT", "PATCH", "DELETE"):
                    method = raw.upper()
            summaries.append({"kind": "obj", "index": 0, "keys": sorted(named),
                              "url": _expr_parts(self, named[url_key], params),
                              "method": method})
        for i, arg in enumerate(positional):
            parts = _expr_parts(self, arg, params)
            if _worth_recording(parts):
                summaries.append({"kind": "val", "index": i, "url": parts})
        if summaries:
            self.call_sites.append({"target": target, "caller": self.scope,
                                    "line": line, "args": summaries})

    def _route_ctor(self, ctor: str, named: Dict[str, List[TSNode]]) -> None:
        path_key, widget_key = _ROUTE_CTORS[ctor]
        if path_key not in named:
            return
        parts = _expr_parts(self, named[path_key], set())
        chain = self._route_stack + [parts]
        widgets = _constructed(self, named.get(widget_key) or [])
        if widget_key not in named:
            widgets = _constructed(self, named.get("pageBuilder") or [])
        if widgets:
            self.routes.append((chain, widgets))
        self._route_stack.append(parts)
        self._route_pushed = True

    def _routes_map(self, value: List[TSNode]) -> None:
        for node in value:
            if node.type != "set_or_map_literal":
                continue
            for pair in node.named_children:
                if pair.type != "pair":
                    continue
                kids = pair.named_children
                if not kids:
                    continue
                widgets = _constructed(self, kids[1:])
                if widgets:
                    self.routes.append(([_expr_parts(self, [kids[0]], set())], widgets))

    def on_constant(self, name: str, value: List[TSNode]) -> None:
        """Module-level and class-field strings only: a local inside one
        function must not resolve URLs in another."""
        if len(self._scope) == 1:
            owner = ""
        elif len(self._scope) == 2 and self._class:
            owner = self._class[-1]
        else:
            return
        parts = _expr_parts(self, value, set())
        if parts == [("dyn",)]:
            return
        lit = _literal_only(parts)
        if lit is not None:
            if lit:
                self.url_constants.append((name, owner, lit))
            return
        # ``'/$searchRelative'`` / ``Other.path``: resolved once every
        # file's constants are known. A bare name inside a class means
        # that class's own constant.
        self.const_parts.append((name, owner, [
            ("key", p[1], owner) if p[0] == "key" and not p[2] else p for p in parts
        ]))


# --------------------------------------------------------------------------- #
# Node helpers                                                                #
# --------------------------------------------------------------------------- #

def _child(node: Optional[TSNode], typ: str) -> Optional[TSNode]:
    if node is None:
        return None
    for c in node.children:
        if c.type == typ:
            return c
    return None


def _ident(v: _DartVisitor, node: TSNode) -> Optional[str]:
    for c in node.named_children:
        if c.type == "identifier":
            return v.text(c)
    return None


def _selector_name(v: _DartVisitor, sel: TSNode) -> Optional[str]:
    for c in sel.named_children:
        if c.type in ("unconditional_assignable_selector", "conditional_assignable_selector"):
            return _ident(v, c)
    return None


def _split_args(v: _DartVisitor, arguments: Optional[TSNode]
                ) -> Tuple[List[List[TSNode]], Dict[str, List[TSNode]]]:
    """``(a, b, url: x)`` → ``([[a], [b]], {"url": [x]})``.

    Each argument is a *list* of sibling nodes because Dart keeps a
    postfix chain (``Uri.parse('x')``) as siblings, not one node.
    """
    positional: List[List[TSNode]] = []
    named: Dict[str, List[TSNode]] = {}
    if arguments is None:
        return positional, named
    for a in arguments.named_children:
        if a.type == "argument":
            positional.append(list(a.named_children))
        elif a.type == "named_argument":
            label = _child(a, "label")
            name = _ident(v, label) if label is not None else None
            if name:
                named[name] = [c for c in a.named_children if c.type != "label"]
    return positional, named


def _string_pieces(v: _DartVisitor, node: TSNode) -> List[Tuple[str, Any]]:
    """Split a ``string_literal`` into ("lit", text) / ("sub", node) pieces."""
    raw = v.text(node)
    start = 0
    if raw[:1] in ("r", "R"):
        start = 1
    q = raw[start:start + 3]
    qlen = 3 if q in ("'''", '"""') else 1
    body_start = node.start_byte + start + qlen
    body_end = node.end_byte - qlen
    out: List[Tuple[str, Any]] = []
    cursor = body_start
    for c in node.children:
        if c.type != "template_substitution":
            continue
        if c.start_byte > cursor:
            out.append(("lit", v.source[cursor:c.start_byte].decode("utf-8", "replace")))
        out.append(("sub", c))
        cursor = c.end_byte
    if body_end > cursor:
        out.append(("lit", v.source[cursor:body_end].decode("utf-8", "replace")))
    return out


def _string_value(v: _DartVisitor, nodes: Sequence[TSNode]) -> Optional[str]:
    """Literal text of a lone string argument, ``{}`` for each ``$hole``."""
    if len(nodes) != 1 or nodes[0].type != "string_literal":
        return None
    return "".join(t if k == "lit" else "{}" for k, t in _string_pieces(v, nodes[0]))


def _constructed(v: _DartVisitor, nodes: Sequence[TSNode]) -> List[str]:
    """``Foo(...)`` / ``const Foo()`` / ``new Foo()`` under ``nodes``,
    breadth-first. The resolver keeps the first one that is a widget
    (a builder may construct a view model before the screen)."""
    out: List[str] = []
    stack = list(nodes)
    while stack:
        n = stack.pop(0)
        if n.type in ("const_object_expression", "new_expression"):
            t = _child(n, "type_identifier")
            if t is not None:
                out.append(v.text(t))
        kids = list(n.children)
        for a, b in zip(kids, kids[1:]):
            if a.type == "identifier" and b.type == "selector" and \
                    _child(b, "argument_part") is not None:
                name = v.text(a)
                if name[:1].isupper():
                    out.append(name)
        stack.extend(n.named_children)
    return out


def _expr_parts(v: _DartVisitor, nodes: Sequence[TSNode], params: set) -> List[UrlPart]:
    """Evaluate a URL expression (a run of sibling nodes) into URL parts."""
    nodes = [n for n in nodes if n.is_named and n.type != "label"]
    if not nodes:
        return [("dyn",)]
    if len(nodes) == 1:
        n = nodes[0]
        if n.type == "string_literal":
            parts: List[UrlPart] = []
            for kind, val in _string_pieces(v, n):
                if kind == "lit":
                    parts.append(("lit", val))
                else:
                    parts.extend(_expr_parts(v, list(val.named_children), params))
            return parts
        if n.type in ("identifier", "identifier_dollar_escaped"):
            name = v.text(n)
            if name in params:
                return [("param", name)]
            if len(v._scope) > 1 and name in v._locals[-1]:
                return v._locals[-1][name]
            return [("key", name, v._class[-1] if v._class else "")]
        if n.type == "additive_expression":
            out: List[UrlPart] = []
            group: List[TSNode] = []
            for c in n.named_children:
                if c.type == "additive_operator":
                    if v.text(c) != "+":
                        return [("dyn",)]
                    out.extend(_expr_parts(v, group, params))
                    group = []
                else:
                    group.append(c)
            out.extend(_expr_parts(v, group, params))
            return out
        if n.type == "parenthesized_expression":
            return _expr_parts(v, list(n.named_children), params)
        return [("dyn",)]
    head, sels = nodes[0], nodes[1:]
    if head.type != "identifier" or any(s.type != "selector" for s in sels):
        return [("dyn",)]
    root = v.text(head)
    names = [_selector_name(v, s) for s in sels]
    if root == "Uri" and len(sels) == 2 and names[0] in ("parse", "tryParse", "https", "http"):
        positional, _ = _split_args(v, _child(_child(sels[1], "argument_part"), "arguments"))
        idx = 0 if names[0] in ("parse", "tryParse") else 1
        if len(positional) > idx:
            return _expr_parts(v, positional[idx], params)
        return [("dyn",)]
    if any(n is None for n in names):
        return [("dyn",)]           # a call or index in the chain
    if root in params:
        return [("param", root)]
    owner = names[-2] if len(names) >= 2 else root
    return [("key", names[-1], owner)]


def _literal_only(parts: List[UrlPart]) -> Optional[str]:
    if all(p[0] == "lit" for p in parts):
        return "".join(p[1] for p in parts)
    return None


def _formal_params(v: _DartVisitor, plist: Optional[TSNode]) -> set:
    out: set = set()
    if plist is None:
        return out
    stack = [plist]
    while stack:
        n = stack.pop()
        if n.type == "formal_parameter":
            name = n.child_by_field_name("name")
            if name is None:
                ids = [c for c in n.named_children if c.type == "identifier"]
                if not ids:
                    for c in n.named_children:
                        ids.extend(x for x in c.named_children if x.type == "identifier")
                name = ids[-1] if ids else None
            if name is not None:
                out.add(v.text(name))
            continue
        stack.extend(n.named_children)
    return out


# --------------------------------------------------------------------------- #
# Declarations                                                                #
# --------------------------------------------------------------------------- #

def _supertypes(v: _DartVisitor, node: TSNode) -> List[str]:
    out: List[str] = []
    for c in node.named_children:
        if c.type in ("superclass", "mixins", "interfaces"):
            out.extend(v.text(t) for t in c.named_children if t.type == "type_identifier")
            for t in c.named_children:
                if t.type == "mixins":
                    out.extend(v.text(x) for x in t.named_children if x.type == "type_identifier")
    return out


def _flutter_roles(bases: List[str]) -> List[str]:
    roles: List[str] = []
    if any(b in _WIDGET_BASES for b in bases):
        roles.append("flutter_widget")
    if bases and bases[0] in _STATE_BASES:
        roles.append("flutter_state")
    for b in bases:
        tag = _STATE_MGMT_BASES.get(b)
        if tag and tag not in roles:
            roles.append(tag)
    return roles


def _h_class(v: _DartVisitor, node: TSNode) -> None:
    name_node = node.child_by_field_name("name") or _child(node, "identifier")
    if name_node is None:
        v._walk_children(node)
        return
    name = v.text(name_node)
    qname = f"{v.scope}.{name}"
    bases = _supertypes(v, node)
    sup = _child(node, "superclass")
    v.add_node(qname, name, "class", node,
               signature=v.text(sup) if sup is not None else None,
               decorators=_annotations_before(v, node),
               pattern=_flutter_roles(bases))
    body = node.child_by_field_name("body") or next(
        (c for c in node.named_children
         if c.type in ("class_body", "extension_body", "enum_body")), None)
    v._scope.append(qname)
    v._class.append(name)
    if body is not None:
        _walk_members(v, body)
    v._class.pop()
    v._scope.pop()


def _annotations_before(v: _DartVisitor, node: TSNode) -> List[str]:
    out: List[str] = []
    prev = node.prev_named_sibling
    while prev is not None and prev.type == "annotation":
        n = prev.child_by_field_name("name") or _child(prev, "identifier")
        if n is not None:
            out.insert(0, v.text(n))
        prev = prev.prev_named_sibling
    return out


_SIGNATURES = ("method_signature", "function_signature", "getter_signature",
               "setter_signature", "constructor_signature",
               "constant_constructor_signature", "factory_constructor_signature",
               "redirecting_factory_constructor_signature", "operator_signature")


def _walk_members(v: _DartVisitor, body: TSNode) -> None:
    """Pair each signature with the ``function_body`` sibling after it."""
    kids = list(body.named_children)
    i = 0
    while i < len(kids):
        c = kids[i]
        nxt = kids[i + 1] if i + 1 < len(kids) else None
        if c.type in _SIGNATURES:
            fn_body = nxt if nxt is not None and nxt.type == "function_body" else None
            _function(v, c, fn_body)
            i += 2 if fn_body is not None else 1
            continue
        if c.type == "declaration":
            sig = next((x for x in c.named_children if x.type in _SIGNATURES), None)
            if sig is not None:
                fn_body = nxt if nxt is not None and nxt.type == "function_body" else None
                _function(v, sig, fn_body, outer=c)
                i += 2 if fn_body is not None else 1
                continue
            _declaration(v, c)
        elif c.type != "annotation":
            v.walk(c)
        i += 1


def _function(v: _DartVisitor, sig: TSNode, body: Optional[TSNode],
              outer: Optional[TSNode] = None) -> None:
    inner = sig
    if sig.type == "method_signature" and sig.named_children:
        inner = sig.named_children[0]
    ids = [c for c in inner.named_children if c.type == "identifier"]
    name_node = inner.child_by_field_name("name")
    if inner.type in ("constructor_signature", "constant_constructor_signature",
                      "factory_constructor_signature",
                      "redirecting_factory_constructor_signature"):
        name = ".".join(v.text(x) for x in ids[:2]) if ids else None
        label = v.text(ids[-1]) if ids else None
    else:
        name = v.text(name_node) if name_node is not None else (v.text(ids[-1]) if ids else None)
        label = name
    if not name or not label:
        return
    qname = f"{v.scope}.{name}"
    plist = inner.child_by_field_name("parameters") or _child(inner, "formal_parameter_list")
    v.add_node(qname, label, "function", outer or sig, end=body or outer or sig,
               signature=v.text(plist) if plist is not None else None,
               decorators=_annotations_before(v, outer or sig))
    v.push_fn(qname, _formal_params(v, plist))
    if outer is not None:
        for c in outer.named_children:
            if c.type == "initializers":
                v.walk(c)
    if body is not None:
        v.walk(body)
    v.pop_fn()


def _declaration(v: _DartVisitor, node: TSNode) -> None:
    """Fields / top-level variables: record string constants, walk initializers."""
    for lst in node.named_children:
        if lst.type not in ("static_final_declaration_list", "initialized_identifier_list"):
            continue
        for decl in lst.named_children:
            kids = list(decl.named_children)
            if kids and kids[0].type == "identifier":
                v.on_constant(v.text(kids[0]), kids[1:])
                v.record_type(v.text(kids[0]), node, kids[1:])
            v._walk_children(decl)


def _h_program(v: _DartVisitor, node: TSNode) -> None:
    """Top level: functions (signature + body siblings) and variables."""
    kids = list(node.named_children)
    i = 0
    while i < len(kids):
        c = kids[i]
        nxt = kids[i + 1] if i + 1 < len(kids) else None
        if c.type in ("function_signature", "getter_signature", "setter_signature"):
            fn_body = nxt if nxt is not None and nxt.type == "function_body" else None
            _function(v, c, fn_body)
            i += 2 if fn_body is not None else 1
            continue
        if c.type in ("static_final_declaration_list", "initialized_identifier_list"):
            for decl in c.named_children:
                ks = list(decl.named_children)
                if ks and ks[0].type == "identifier":
                    v.on_constant(v.text(ks[0]), ks[1:])
                v._walk_children(decl)
        elif c.type in ("top_level_variable_declaration", "declaration"):
            _declaration(v, c)
        elif c.type not in ("annotation", "import_or_export", "library_name",
                            "part_directive", "part_of_directive"):
            v.walk(c)
        i += 1


def _h_function_expression(v: _DartVisitor, node: TSNode) -> None:
    """Lambdas keep the enclosing scope but see their own parameters."""
    params = _formal_params(v, node.child_by_field_name("parameters"))
    v._params.append(params)
    v._walk_children(node)
    v._params.pop()


def _h_object_expression(v: _DartVisitor, node: TSNode) -> None:
    """``const Foo(...)`` / ``new Foo.named(...)``."""
    t = _child(node, "type_identifier")
    if t is not None:
        v.on_call(v.text(t), [], _child(node, "arguments"), node)
    pushed, v._route_pushed = v._route_pushed, False
    v._walk_children(node)
    if pushed:
        v._route_stack.pop()


def _h_local_variable(v: _DartVisitor, node: TSNode) -> None:
    for d in node.named_children:
        if d.type == "initialized_variable_definition":
            ids = [c for c in d.named_children if c.type == "identifier"]
            if ids:
                rest = list(d.named_children)
                rest = rest[rest.index(ids[0]) + 1:]
                v.record_type(v.text(ids[0]), d, rest)
                if len(v._scope) > 1:
                    v._locals[-1][v.text(ids[0])] = _expr_parts(v, rest, v._params[-1])
    v._walk_children(node)


def _h_local_function(v: _DartVisitor, node: TSNode) -> None:
    sig = _child(node, "function_signature")
    body = _child(node, "function_body")
    if sig is not None:
        _function(v, sig, body)
    else:
        v._walk_children(node)


_DISPATCH: Dict[str, Any] = {
    "program": _h_program,
    "class_definition": _h_class,
    "mixin_declaration": _h_class,
    "extension_declaration": _h_class,
    "enum_declaration": _h_class,
    "function_expression": _h_function_expression,
    "const_object_expression": _h_object_expression,
    "new_expression": _h_object_expression,
    "local_function_declaration": _h_local_function,
    "local_variable_declaration": _h_local_variable,
}


# --------------------------------------------------------------------------- #
# Entry points                                                                #
# --------------------------------------------------------------------------- #

def _module_qname(path: Path, root: Path) -> str:
    try:
        rel = path.relative_to(root).with_suffix("")
    except ValueError:
        rel = Path(path.stem)
    return ".".join(rel.parts) or path.stem


def scan_file(path: Path, root: Path, graph: Graph) -> None:
    if path.suffix.lower() not in SUPPORTED_EXTS:
        raise ValueError(f"unsupported extension: {path}")
    parser = _parser()
    try:
        source = path.read_bytes()
        tree = parser.parse(source)
    except Exception:
        return
    v = _DartVisitor(_module_qname(path, root), str(path), graph, source)
    v.walk(tree.root_node)

    def sink(attr: str) -> list:
        s = getattr(graph, attr, None)
        if s is None:
            s = []
            setattr(graph, attr, s)
        return s

    sink("_dart_pending_calls").extend(v.pending)
    sink("_dart_routes").extend(v.routes)
    sink("_dart_navs").extend(v.navs)
    # Shared with JS/TS so wrapper inference sees every language.
    sink("_ts_url_constants").extend(v.url_constants)
    sink("_dart_const_parts").extend(v.const_parts)
    sink("_ts_http_prims").extend(v.http_prims)
    sink("_ts_call_sites").extend(v.call_sites)


def resolve_pending(graph: Graph) -> None:
    """Constants, call edges, then route tags and ``navigates`` edges.

    Runs before the JS/TS post-pass so constants built from other
    constants (``'/$searchRelative'``) are known to HTTP-wrapper
    inference too.
    """
    from evariste.scanner.engine import _http_path_segments, _http_paths_match

    pending: List[_PendingCall] = _drain(graph, "_dart_pending_calls")
    routes = _drain(graph, "_dart_routes")
    navs = _drain(graph, "_dart_navs")
    consts = _resolve_constants(graph, _drain(graph, "_dart_const_parts"))
    if not (pending or routes or navs):
        return

    by_label: Dict[str, List[str]] = {}
    classes: Dict[str, List[str]] = {}
    for n in graph.nodes.values():
        if not (n.file or "").endswith(".dart"):
            continue
        if n.kind == "class":
            classes.setdefault(n.label, []).append(n.id)
        if n.kind in ("function", "class"):
            by_label.setdefault(n.label, []).append(n.id)

    for target, scope, line, recv, recv_type in pending:
        dst = _resolve(graph, target, scope, recv, by_label, classes, recv_type)
        if dst is None or dst == scope[-1]:
            continue
        _add_edge(graph, scope[-1], dst, "call", line)

    route_widget: List[Tuple[List[str], str]] = []
    for chain, widgets in routes:
        path = _join_route(chain, consts)
        dst = _pick_widget(graph, widgets, classes)
        if path is None or dst is None:
            continue
        route_widget.append((_http_path_segments(path), dst))
        node = graph.nodes[dst]
        tag = f"route:{path}"
        if tag not in (node.decorators or []):
            node.decorators = (node.decorators or []) + [tag]
    for caller, candidates, line in navs:
        if caller not in graph.nodes:
            continue
        for parts in candidates:
            path = _join_parts(parts, consts, allow_dyn=True)
            if not path or not path.startswith("/"):
                continue
            segs = _http_path_segments(path)
            for route_segs, dst in route_widget:
                if _http_paths_match(segs, route_segs):
                    _add_edge(graph, caller, dst, "navigates", line)
                    break
            break


def _drain(graph: Graph, attr: str) -> list:
    items = getattr(graph, attr, None) or []
    setattr(graph, attr, [])
    return items


def _resolve_constants(graph: Graph, parts_list: list) -> "_UrlConstants":
    """Fold constants that reference other constants into plain strings,
    shared with the JS/TS constant table."""
    known = getattr(graph, "_ts_url_constants", None)
    if known is None:
        known = []
        graph._ts_url_constants = known  # type: ignore[attr-defined]
    remaining = list(parts_list)
    for _ in range(4):
        consts = _UrlConstants(known)
        left = []
        for name, owner, parts in remaining:
            val = _join_parts(parts, consts)
            if val is None:
                left.append((name, owner, parts))
            else:
                known.append((name, owner, val))
        if len(left) == len(remaining):
            break
        remaining = left
    return _UrlConstants(known)


def _join_parts(parts: List[UrlPart], consts: "_UrlConstants",
                allow_dyn: bool = False) -> Optional[str]:
    out: List[str] = []
    for p in parts:
        if p[0] == "lit":
            out.append(p[1])
        elif p[0] == "key":
            val = consts.get(p[1], p[2])
            if val is None:
                if not allow_dyn:
                    return None
                val = "{}"
            out.append(val)
        elif allow_dyn:
            out.append("{}")
        else:
            return None
    return "".join(out)


def _join_route(chain: List[List[UrlPart]], consts: "_UrlConstants") -> Optional[str]:
    """Nested go_router paths: a child without a leading ``/`` is
    relative to its parent."""
    path = ""
    for parts in chain:
        seg = _join_parts(parts, consts)
        if seg is None:
            return None
        if seg.startswith("/") or not path:
            path = seg if seg.startswith("/") else "/" + seg
        else:
            path = path.rstrip("/") + "/" + seg
    return path or None


def _pick_widget(graph: Graph, widgets: List[str],
                 classes: Dict[str, List[str]]) -> Optional[str]:
    fallback = None
    for w in widgets:
        for cid in classes.get(w, []):
            if "flutter_widget" in (graph.nodes[cid].pattern or []):
                return cid
            fallback = fallback or cid
    return fallback


def _resolve(graph: Graph, target: str, scope: List[str], recv: Optional[str],
             by_label: Dict[str, List[str]], classes: Dict[str, List[str]],
             recv_type: Optional[str] = None) -> Optional[str]:
    if target[:1].isupper():
        ids = classes.get(target)
        return _closest(scope[-1], ids) if ids else None
    if recv_type:
        for cls in classes.get(recv_type, []):
            cand = f"{cls}.{target}"
            if cand in graph.nodes:
                return cand
    if recv and recv[:1].isupper():
        for cls in classes.get(recv, []):          # static: ``Routes.x()``
            cand = f"{cls}.{target}"
            if cand in graph.nodes:
                return cand
    if recv in (None, "this", "super"):
        for s in reversed(scope):
            cand = f"{s}.{target}"
            if cand in graph.nodes:
                return cand
    if target in _CORE_METHODS:
        return None
    ids = by_label.get(target)
    if not ids:
        return None
    if recv not in (None, "this", "super") and len(ids) > 1:
        return None
    return _closest(scope[-1], ids)


def _closest(caller: str, ids: List[str]) -> str:
    def common(a: str, b: str) -> int:
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return n
    return max(ids, key=lambda i: common(caller, i))


def _add_edge(graph: Graph, src: str, dst: str, kind: str, line: int) -> None:
    existing = graph.find_edge(src, dst, kind=kind)
    if existing is None:
        graph.add_edge(Edge(source=src, target=dst, kind=kind,
                            call_lines=[line] if line else []))
    elif line and line not in existing.call_lines:
        existing.call_lines.append(line)
