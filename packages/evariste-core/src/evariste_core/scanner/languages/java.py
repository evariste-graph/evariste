"""Tree-sitter–based Java scanner."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:                                                                   # pragma: no cover
    from tree_sitter import Language, Node as TSNode, Parser
    import tree_sitter_java
    _IMPORT_ERROR: Optional[str] = None
except Exception as e:                                                 # pragma: no cover
    Language = Parser = TSNode = object  # type: ignore[misc,assignment]
    tree_sitter_java = None  # type: ignore[assignment]
    _IMPORT_ERROR = f"{type(e).__name__}: {e}"

from evariste_core.graph.model import Edge, Graph, Node
from evariste_core.scanner.languages._common import TypedScopeVisitor, resolve_typed_pending


SUPPORTED_EXTS = {".java"}

_PARSER: Optional[Parser] = None


def _parser() -> Parser:
    """Return a process-wide cached Java parser."""
    global _PARSER
    if _PARSER is not None:
        return _PARSER
    if _IMPORT_ERROR:
        raise RuntimeError(
            f"tree-sitter-java not importable: {_IMPORT_ERROR}. "
            "Install with: pip install tree-sitter tree-sitter-java"
        )
    _PARSER = Parser(Language(tree_sitter_java.language()))
    return _PARSER


# Routing — Spring + JAX-RS

_VERB_MAP_SPRING: dict[str, str] = {
    "GetMapping":     "GET",
    "PostMapping":    "POST",
    "PutMapping":     "PUT",
    "PatchMapping":   "PATCH",
    "DeleteMapping":  "DELETE",
    "RequestMapping": "*",   # verb-agnostic; method= attribute would refine
}

# JAX-RS verb annotations are markers (no arguments).
_VERB_MAP_JAXRS: dict[str, str] = {
    "GET":     "GET",
    "POST":    "POST",
    "PUT":     "PUT",
    "DELETE":  "DELETE",
    "PATCH":   "PATCH",  # not in the original JAX-RS but RESTeasy/Quarkus add it
    "HEAD":    "HEAD",
    "OPTIONS": "OPTIONS",
}

# Combined view used by handlers.
_VERB_MAP: dict[str, str] = {**_VERB_MAP_SPRING, **_VERB_MAP_JAXRS}

# Lombok annotations that synthesize getter/setter methods at compile time.
_LOMBOK_ANNS = {"Data", "Value", "Getter", "Setter", "Builder",
                "AllArgsConstructor", "NoArgsConstructor",
                "RequiredArgsConstructor"}

# Generic wrappers we automatically unwrap when extracting variable types.
_GENERIC_WRAPPERS = {
    # Standard library — Optional, single-element wrappers.
    "Optional", "OptionalInt", "OptionalLong", "OptionalDouble",
    # Reactive / async wrappers.
    "Future", "CompletableFuture", "Mono", "Flux", "Single", "Maybe",
    "Observable", "Publisher",
    # Sometimes you call methods on the inner element of a single-typed collection (rare but legal —.
}


# Visitor


class _JavaVisitor(TypedScopeVisitor):
    """Recursive-descent walker over a Java parse tree."""

    def __init__(self, package: Optional[str], file: str, graph: Graph,
                 source: bytes) -> None:
        self.package = package
        self.file = file
        self.graph = graph
        self.source = source
        # Scope stack.
        self._scope: List[str] = [package] if package else []
        # Per-class stack of HTTP path prefixes from a class-level @RequestMapping.
        self._route_prefix: List[str] = [""]
        # Import map: local-name → fully-qualified target qname.
        self._imports: Dict[str, str] = {}
        self._wildcard_packages: List[str] = []
        # Variable-type stack.
        self._var_types: List[Dict[str, str]] = (
            [{}] if package is None else [{}]
        )
        # Pending call edges.
        self._pending_calls: List[
            Tuple[str, List[str], int, Optional[str], List[str]]
        ] = []
        # Lombok field-collection stack.
        self._lombok_field_stack: List[List[Tuple[str, Optional[str], List[str]]]] = []
        # Class field-type registry: ``class_qname → {field_name: type_local}``.
        self._field_types_by_class: Dict[str, Dict[str, str]] = {}
        # Add a module-equivalent node for the package.
        if package:
            graph.add_node(Node(
                id=package, label=package.rsplit(".", 1)[-1],
                kind="module", file=file, line=1,
            ))

    # ----- entry ----------------------------------------------------------- #

    def visit(self, root: TSNode) -> None:
        self._walk(root)

    def _walk(self, node: TSNode) -> None:
        h = _DISPATCH.get(node.type)
        if h is not None:
            h(self, node)
        else:
            for c in node.children:
                self._walk(c)

    @property
    def _current_prefix(self) -> str:
        return self._route_prefix[-1]

    @staticmethod
    def _find_modifiers(node: TSNode) -> Optional[TSNode]:
        """Return the ``modifiers`` child by type."""
        for c in node.children:
            if c.type == "modifiers":
                return c
            if c.type in {"identifier", "type_identifier", "class",
                          "interface", "enum", "record",
                          "void_type", "integral_type", "floating_point_type"}:
                return None
        return None

    def _push_prefix(self, prefix: str) -> None:
        base = self._route_prefix[-1].rstrip("/")
        nxt = prefix if prefix.startswith("/") else f"/{prefix}"
        self._route_prefix.append(f"{base}{nxt}".rstrip("/") or "/")

    def _pop_prefix(self) -> None:
        self._route_prefix.pop()

    def _add_class(self, qname: str, name: str, node: TSNode,
                   bases: Optional[str] = None,
                   decorators: Optional[List[str]] = None) -> None:
        self._emit_symbol(qname, name, "class", node, signature=bases, decorators=decorators)

    def _add_method(self, qname: str, name: str, node: TSNode, *,
                    signature: Optional[str], decorators: List[str],
                    route: Optional[str]) -> None:
        kind = "endpoint" if route else "function"
        self._emit_symbol(qname, name, kind, node, signature=signature, decorators=decorators, route=route)

    def _add_call_edge(self, target_name: str, line: int,
                       receiver: Optional[str] = None,
                       chain: Optional[List[str]] = None) -> None:
        """Queue a call edge for end-of-file resolution."""
        if not target_name or not self._scope:
            return
        if self._current == self.package:
            return
        type_local = (
            self._resolve_var_type(receiver)
            if receiver and receiver not in {"this", "super"} else None
        )
        self._pending_calls.append(
            (target_name, list(self._scope), line, type_local, chain or [])
        )

    def hand_off_pending(self, sink: List["_PendingCallJ"],
                         field_types_sink: Dict[str, Dict[str, str]]) -> None:
        """Push pending calls into a graph-level sink list."""
        prefix = (self.package + ".") if self.package else ""
        imports_snapshot = dict(self._imports)
        wildcards_snapshot = list(self._wildcard_packages)
        for target_name, scope, line, type_local, chain in self._pending_calls:
            sink.append((
                prefix, target_name, scope, line, type_local,
                imports_snapshot, wildcards_snapshot,
                self.package or "", list(chain),
            ))
        # Merge per-class field-type maps.
        for class_qname, fmap in self._field_types_by_class.items():
            existing = field_types_sink.setdefault(class_qname, {})
            existing.update(fmap)


# Annotation parsing


def _annotations_on(v: _JavaVisitor, modifiers: Optional[TSNode]) -> List[Tuple[str, Optional[str]]]:
    """Return a list of (annotation_name, primary_string_literal_or_None) pairs found on a ``modifiers`` node."""
    out: List[Tuple[str, Optional[str]]] = []
    if modifiers is None:
        return out
    for child in modifiers.named_children:
        if child.type == "marker_annotation":
            name_node = child.child_by_field_name("name")
            if name_node is not None:
                out.append((v._text(name_node), None))
            continue
        if child.type in {"annotation", "single_element_annotation"}:
            name_node = child.child_by_field_name("name")
            if name_node is None:
                continue
            name = v._text(name_node)
            literal = _first_string_in_args(v, child)
            out.append((name, literal))
    return out


def _first_string_in_args(v: _JavaVisitor, ann: TSNode) -> Optional[str]:
    """Return the first ``"..."`` literal inside an annotation argument list."""
    args = ann.child_by_field_name("arguments")
    if args is None:
        return None
    # Walk one level deep looking for string literals (or
    # element_value_pair "string"s). Stop at the first match.
    for child in args.named_children:
        if child.type == "string_literal":
            return _strip_quotes(v._text(child))
        if child.type == "element_value_pair":
            key_node = child.child_by_field_name("key")
            val_node = child.child_by_field_name("value")
            if key_node is None or val_node is None:
                continue
            key = v._text(key_node)
            if key in {"value", "path"} and val_node.type == "string_literal":
                return _strip_quotes(v._text(val_node))
    return None


def _strip_quotes(s: str) -> str:
    if len(s) >= 2 and s[0] == s[-1] and s[0] in {"'", '"'}:
        return s[1:-1]
    return s


# Per-node handlers


def _h_package_declaration(v: _JavaVisitor, node: TSNode) -> None:
    """``package com.foo.bar;`` — currently informational; module qname is derived from the file path + package, but we."""
    return  # no-op; module already added


def _h_import_declaration(v: _JavaVisitor, node: TSNode) -> None:
    """Parse a single ``import ...;`` into the visitor's import maps."""
    is_static = False
    has_asterisk = False
    fqn_node: Optional[TSNode] = None
    for c in node.children:
        # ``static`` and ``*`` aren't always exposed as fields, so match by type.
        if c.type == "static":
            is_static = True
        elif c.type == "asterisk":
            has_asterisk = True
        elif c.type in {"scoped_identifier", "identifier"}:
            fqn_node = c
    if fqn_node is None:
        return
    fqn = v._text(fqn_node).strip()
    if has_asterisk:
        # ``import com.bar.*;`` — wildcard package.
        if is_static:
            # ``import static com.foo.Bar.*;`` is a wildcard *static* import — every static method on ``com.foo.Bar`` is.
            v._wildcard_packages.append(fqn)
        else:
            v._wildcard_packages.append(fqn)
        return
    # Regular import — local name is the last segment of the FQN.
    local = fqn.rsplit(".", 1)[-1]
    if not local:
        return
    v._imports[local] = fqn


def _extract_type_local(v: _JavaVisitor, type_node: TSNode) -> Optional[str]:
    """Pull a single local class identifier out of a Java type node, unwrapping generics and arrays where possible."""
    t = type_node.type
    if t == "type_identifier":
        return v._text(type_node)
    if t == "generic_type":
        # ``Foo<T>`` — head is ``Foo``. If ``Foo`` is a known wrapper,
        # drill into the type argument and return *its* head.
        head = type_node.child_by_field_name("type")
        if head is None and type_node.named_children:
            head = type_node.named_children[0]
        if head is None or head.type != "type_identifier":
            return None
        head_name = v._text(head)
        if head_name not in _GENERIC_WRAPPERS:
            return head_name
        # Unwrap: find the type argument list and recurse on the first.
        for c in type_node.named_children:
            if c.type == "type_arguments":
                for tc in c.named_children:
                    inner = _extract_type_local(v, tc)
                    if inner is not None:
                        return inner
                break
        return head_name  # no arg found — fall back to wrapper itself
    if t == "array_type":
        # ``User[] users`` — the *element* type is the relevant one for the rare ``users[0].method()`` shape.
        elem = type_node.child_by_field_name("element")
        if elem is None and type_node.named_children:
            elem = type_node.named_children[0]
        if elem is not None:
            return _extract_type_local(v, elem)
    return None


def _h_local_variable_declaration(v: _JavaVisitor, node: TSNode) -> None:
    """``Foo x = new Foo();`` / ``Service s = makeIt();`` — record the var-name → type binding, then walk the initializer."""
    type_node: Optional[TSNode] = None
    for c in node.named_children:
        if c.type in {"type_identifier", "generic_type", "array_type"}:
            type_node = c
            break
    type_local: Optional[str] = (
        _extract_type_local(v, type_node) if type_node is not None else None
    )
    if type_local:
        for c in node.named_children:
            if c.type != "variable_declarator":
                continue
            name_node = c.child_by_field_name("name")
            if name_node is None:
                for nc in c.named_children:
                    if nc.type == "identifier":
                        name_node = nc
                        break
            if name_node is None:
                continue
            v._record_var_type(v._text(name_node), type_local)
    for c in node.children:
        v._walk(c)


def _h_field_declaration(v: _JavaVisitor, node: TSNode) -> None:
    """``private Service service = new Service();`` at class scope."""
    type_node: Optional[TSNode] = None
    for c in node.named_children:
        if c.type in {"type_identifier", "generic_type", "array_type"}:
            type_node = c
            break
    type_local: Optional[str] = (
        _extract_type_local(v, type_node) if type_node is not None else None
    )
    field_anns_set: List[str] = []
    if v._lombok_field_stack:
        modifiers = v._find_modifiers(node)
        field_anns_set = [n for n, _ in _annotations_on(v, modifiers)]
    if type_local:
        # Identify the enclosing class qname (the innermost class scope).
        owning_class = v._current
        for c in node.named_children:
            if c.type != "variable_declarator":
                continue
            name_node = c.child_by_field_name("name")
            if name_node is None:
                for nc in c.named_children:
                    if nc.type == "identifier":
                        name_node = nc
                        break
            if name_node is None:
                continue
            field_name = v._text(name_node)
            v._record_var_type(field_name, type_local)
            # Record on the owning class so multi-hop chain resolution
            # can find this field's type from any other method.
            if owning_class is not None:
                fmap = v._field_types_by_class.setdefault(owning_class, {})
                fmap[field_name] = type_local
            if v._lombok_field_stack:
                v._lombok_field_stack[-1].append(
                    (field_name, type_local, field_anns_set)
                )
    elif v._lombok_field_stack:
        # No type extracted (rare — generic w/ wildcard, etc.) but we still want to record the field name for Lombok.
        for c in node.named_children:
            if c.type != "variable_declarator":
                continue
            name_node = c.child_by_field_name("name")
            if name_node is None:
                continue
            v._lombok_field_stack[-1].append(
                (v._text(name_node), None, field_anns_set)
            )
    for c in node.children:
        v._walk(c)


def _synthesise_lombok(v: _JavaVisitor, class_qname: str,
                       fields: List[Tuple[str, Optional[str], List[str]]],
                       class_anns: set, class_node: TSNode) -> None:
    """Emit synthetic getter/setter nodes for a Lombok-annotated class."""
    # Class-level deltas — what does the marker imply for every field?
    cls_getters = bool(class_anns & {"Data", "Value", "Getter"})
    cls_setters = bool(class_anns & {"Data", "Setter"})  # not Value (immutable)
    line = v._line(class_node)
    for field_name, type_local, field_anns in fields:
        per_getter = "Getter" in field_anns
        per_setter = "Setter" in field_anns
        want_getter = cls_getters or per_getter
        want_setter = cls_setters or per_setter
        # Naming: ``boolean isFoo()`` is the Java convention for boolean fields (Lombok respects it).
        cap = field_name[0].upper() + field_name[1:] if field_name else ""
        if not cap:
            continue
        marker = "@Data" if "Data" in class_anns else (
            "@Value" if "Value" in class_anns else "@Lombok"
        )
        if want_getter:
            getter_name = f"get{cap}"
            getter_qname = f"{class_qname}.{getter_name}"
            v.graph.add_node(Node(
                id=getter_qname, label=getter_name, kind="function",
                file=v.file, line=line, parent=class_qname,
                signature="()", decorators=[marker, "@Lombok-getter"],
            ))
            v.graph.add_edge(Edge(
                source=class_qname, target=getter_qname, kind="contains",
            ))
        if want_setter:
            setter_name = f"set{cap}"
            setter_qname = f"{class_qname}.{setter_name}"
            sig = f"({type_local or 'Object'} {field_name})"
            v.graph.add_node(Node(
                id=setter_qname, label=setter_name, kind="function",
                file=v.file, line=line, parent=class_qname,
                signature=sig, decorators=[marker, "@Lombok-setter"],
            ))
            v.graph.add_edge(Edge(
                source=class_qname, target=setter_qname, kind="contains",
            ))


def _h_class_or_interface(v: _JavaVisitor, node: TSNode) -> None:
    """class / interface / enum / record."""
    name_node = node.child_by_field_name("name")
    if name_node is None:
        return
    name = v._text(name_node)
    qname = v._qname(name)

    superclass = node.child_by_field_name("superclass")
    interfaces = node.child_by_field_name("interfaces")
    bases_parts: List[str] = []
    if superclass is not None:
        bases_parts.append(v._text(superclass))
    if interfaces is not None:
        bases_parts.append(v._text(interfaces))
    bases = " ".join(bases_parts) if bases_parts else None

    modifiers = v._find_modifiers(node)
    anns = _annotations_on(v, modifiers)

    # Capture the annotation names on the class node itself so ``inspect`` can show ``@RestController`` /.
    decorators = [n for n, _ in anns]
    v._add_class(qname, name, node, bases=bases, decorators=decorators)

    prefix = ""
    for ann_name, lit in anns:
        # Spring's @RequestMapping family — literal payload is the path.
        if ann_name in _VERB_MAP_SPRING and lit:
            prefix = lit
            break
        # JAX-RS @Path — same pattern, different annotation name.
        if ann_name == "Path" and lit:
            prefix = lit
            break

    # Detect Lombok class-level markers so the body walk knows whether to synthesise accessors.
    lombok_class_anns = {n for n, _ in anns if n in _LOMBOK_ANNS}

    v._push(qname)
    v._push_prefix(prefix or "")
    # Always push a Lombok field-collection frame — even when the class itself isn't annotated, *individual.
    v._lombok_field_stack.append([])
    body = node.child_by_field_name("body")
    if body is not None:
        v._walk(body)
    fields = v._lombok_field_stack.pop()
    if fields:
        _synthesise_lombok(v, qname, fields, lombok_class_anns, node)
    v._pop_prefix()
    v._pop()


def _h_method_declaration(v: _JavaVisitor, node: TSNode) -> None:
    """``public ResponseEntity<X> getX() { ... }``."""
    name_node = node.child_by_field_name("name")
    if name_node is None:
        return
    name = v._text(name_node)
    qname = v._qname(name)

    params = node.child_by_field_name("parameters")
    sig = v._text(params) if params is not None else None

    modifiers = v._find_modifiers(node)
    anns = _annotations_on(v, modifiers)
    decorators = [n for n, _ in anns]

    route: Optional[str] = None
    # --- Spring path: one annotation carries verb + path ---
    for ann_name, lit in anns:
        if ann_name in _VERB_MAP_SPRING:
            verb = _VERB_MAP_SPRING[ann_name]
            path = lit if lit is not None else ""
            route = _compose_route(verb, path, v._current_prefix)
            break
    # --- JAX-RS path: verb annotation + separate @Path annotation ---
    if route is None:
        verb_ann = next(
            (n for n, _ in anns if n in _VERB_MAP_JAXRS), None
        )
        if verb_ann is not None:
            # Method-level @Path is optional; when absent, the route is just the class-level prefix (a JAX-RS resource.
            path_lit = next(
                (lit for n, lit in anns if n == "Path" and lit is not None),
                "",
            )
            verb = _VERB_MAP_JAXRS[verb_ann]
            route = _compose_route(verb, path_lit, v._current_prefix)

    v._add_method(qname, name, node,
                  signature=sig, decorators=decorators, route=route)
    v._push(qname)
    body = node.child_by_field_name("body")
    if body is not None:
        v._walk(body)
    v._pop()


def _compose_route(verb: str, path: str, prefix: str) -> str:
    """Concatenate a class-level prefix with a method-level path, normalising slashes so duplicates don't sneak in."""
    if path and not path.startswith("/"):
        path = "/" + path
    full = (prefix.rstrip("/") + path) if prefix else path
    if not full:
        full = "/"
    return f"{verb} {full}"


def _h_constructor_declaration(v: _JavaVisitor, node: TSNode) -> None:
    """``public Foo(...) { ... }`` — same as a method but the name is the enclosing class."""
    name_node = node.child_by_field_name("name")
    name = v._text(name_node) if name_node is not None else "<init>"
    qname = v._qname(name)
    params = node.child_by_field_name("parameters")
    sig = v._text(params) if params is not None else None

    v._add_method(qname, name, node, signature=sig,
                  decorators=[], route=None)
    v._push(qname)
    body = node.child_by_field_name("body")
    if body is not None:
        v._walk(body)
    v._pop()


def _h_method_invocation(v: _JavaVisitor, node: TSNode) -> None:
    """``foo()`` / ``obj.foo()`` / ``this.foo()`` / ``this.svc.repo.foo()``."""
    name_node = node.child_by_field_name("name")
    obj = node.child_by_field_name("object")
    receiver: Optional[str] = None
    chain: List[str] = []
    if obj is not None:
        if obj.type in {"identifier", "this"}:
            receiver = v._text(obj)
        elif obj.type == "field_access":
            # field_access nodes nest: a.b.c is field_access(field_access(a, b), c).
            # Flatten left-to-right so the resolver walks ``a → b → c``.
            chain = _flatten_field_access(v, obj)
            if chain:
                receiver = chain[0]
    if name_node is not None:
        v._add_call_edge(v._text(name_node), v._line(node),
                         receiver=receiver, chain=chain)
    if obj is not None:
        v._walk(obj)
    args = node.child_by_field_name("arguments")
    if args is not None:
        v._walk(args)


def _flatten_field_access(v: _JavaVisitor, node: TSNode) -> List[str]:
    """Return a left-to-right list of identifiers from a Java ``field_access`` chain."""
    parts: List[str] = []
    cur: TSNode = node
    while cur.type == "field_access":
        field = cur.child_by_field_name("field")
        obj = cur.child_by_field_name("object")
        if field is None or obj is None:
            return []
        if field.type != "identifier":
            return []
        parts.append(v._text(field))
        cur = obj
    if cur.type in {"identifier", "this"}:
        parts.append(v._text(cur))
    else:
        return []
    parts.reverse()
    return parts


def _h_object_creation_expression(v: _JavaVisitor, node: TSNode) -> None:
    """``new Foo(...)``."""
    type_node = node.child_by_field_name("type")
    if type_node is not None:
        # ``Foo`` (type_identifier) or ``Foo<T>`` (generic_type).
        # For generic_type we want only the head identifier.
        head = type_node
        if type_node.type == "generic_type":
            inner = type_node.child_by_field_name("type")
            if inner is not None:
                head = inner
        v._add_call_edge(v._text(head), v._line(node))
    args = node.child_by_field_name("arguments")
    if args is not None:
        v._walk(args)


_DISPATCH = {
    "package_declaration":          _h_package_declaration,
    "import_declaration":           _h_import_declaration,
    "class_declaration":            _h_class_or_interface,
    "interface_declaration":        _h_class_or_interface,
    "enum_declaration":             _h_class_or_interface,
    "record_declaration":           _h_class_or_interface,
    "method_declaration":           _h_method_declaration,
    "constructor_declaration":      _h_constructor_declaration,
    "method_invocation":            _h_method_invocation,
    "object_creation_expression":   _h_object_creation_expression,
    "local_variable_declaration":   _h_local_variable_declaration,
    "field_declaration":            _h_field_declaration,
}


# Pending-call entry.
_PendingCallJ = Tuple[str, str, List[str], int, Optional[str],
                      Dict[str, str], List[str], str, List[str]]


# Module qname


# NOTE: we deliberately *do not* derive a per-file module qname for Java (unlike Python/JS).


_PACKAGE_RE = re.compile(rb"^\s*package\s+([\w.]+)\s*;", re.MULTILINE)


def _extract_package(source: bytes) -> Optional[str]:
    """Cheap pre-parse extraction of the ``package`` declaration."""
    head = source[: 4096]
    # Strip simple ``//``/``/* ... */`` comments so a commented-out
    # ``// package foo.bar;`` doesn't fool us. Crude but adequate.
    head = re.sub(rb"//.*", b"", head)
    head = re.sub(rb"/\*.*?\*/", b"", head, flags=re.DOTALL)
    m = _PACKAGE_RE.search(head)
    return m.group(1).decode("ascii") if m else None


# Public entry point


def scan_file(path: Path, root: Path, graph: Graph) -> None:
    """Parse a single ``.java`` file and merge into ``graph``."""
    if path.suffix.lower() not in SUPPORTED_EXTS:
        raise ValueError(f"unsupported extension: {path}")
    if _IMPORT_ERROR:
        raise RuntimeError(
            f"tree-sitter-java not importable: {_IMPORT_ERROR}. "
            "Install with: pip install tree-sitter tree-sitter-java"
        )
    try:
        source = path.read_bytes()
    except OSError:
        return
    try:
        tree = _parser().parse(source)
    except Exception:
        return
    package = _extract_package(source)
    visitor = _JavaVisitor(package=package, file=str(path), graph=graph,
                           source=source)
    visitor.visit(tree.root_node)

    sink = getattr(graph, "_java_pending_calls", None)
    if sink is None:
        sink = []
        graph._java_pending_calls = sink  # type: ignore[attr-defined]
    # Field-type map for multi-hop chains.
    field_types_sink = getattr(graph, "_java_field_types", None)
    if field_types_sink is None:
        field_types_sink = {}
        graph._java_field_types = field_types_sink  # type: ignore[attr-defined]
    # Imports sink keyed by class qname so the chain walker can resolve field-type local names against the.
    imports_by_class = getattr(graph, "_java_imports_by_class", None)
    if imports_by_class is None:
        imports_by_class = {}
        graph._java_imports_by_class = imports_by_class  # type: ignore[attr-defined]
    file_imports = dict(visitor._imports)
    file_wildcards = list(visitor._wildcard_packages)
    file_pkg = visitor.package or ""
    for class_qname in visitor._field_types_by_class.keys():
        # Each class gets a snapshot of its file's import scope —
        # needed for chain hops that cross packages.
        imports_by_class[class_qname] = (file_imports, file_wildcards, file_pkg)
    visitor.hand_off_pending(sink, field_types_sink)


def resolve_pending(graph: Graph) -> None:
    """Materialize every pending Java call edge against the now-complete graph."""
    resolve_typed_pending(
        graph,
        getattr(graph, "_java_pending_calls", []),
        getattr(graph, "_java_field_types", {}),
        getattr(graph, "_java_imports_by_class", {}),
        has_wildcards=True,
    )
    graph._java_pending_calls = []  # type: ignore[attr-defined]
