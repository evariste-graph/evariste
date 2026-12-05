"""
Tree-sitter–based Java scanner.

Same pattern as :mod:`evariste.scanner.languages.typescript`: walk a tree-sitter parse
tree, emit :class:`Node` / :class:`Edge` instances into a shared
:class:`Graph`, leave every downstream tool (``dust``, ``seek``,
``inspect``, …) untouched. Java was prioritised alongside JS because
*so much* of the legacy enterprise codebase the user wants to study
lives in a Java/Spring monolith.

Coverage (v0)
=============
* one ``module`` node per ``.java`` file (id = ``<package>.<TopClass>``
  or ``<file_stem>`` when no package declaration),
* ``class`` nodes for ``class``, ``interface``, ``enum``, ``record``
  (the four kinds Java uses for type declarations),
* ``function`` nodes for ``method_declaration`` and
  ``constructor_declaration``; constructors carry the class name as
  their label so ``inspect Foo`` finds them,
* ``contains`` edges parent → child,
* ``call`` edges for both ``method_invocation`` and
  ``object_creation_expression`` (``new Foo()`` is genuinely a call to
  ``Foo``'s constructor, and the agent question "where do we
  instantiate Foo?" matters for refactors),
* ``endpoint`` nodes for Spring's ``@RequestMapping`` family
  (``@GetMapping``, ``@PostMapping``, …) — both class-level base
  paths and method-level paths are concatenated into the route string.

Out of scope for v0
-------------------
* Generic-type-aware call-target resolution (``List<String>``
  resolution),
* Lambda body extraction as separate nodes (we treat the enclosing
  method as the call's source),
* Annotation-driven IOC graph (``@Autowired`` deps),
* JAX-RS / Quarkus / Micronaut endpoint detection (Spring covers
  >70% of legacy Java HTTP services in practice; the others are
  follow-up detectors with the same pattern).
"""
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

from evariste.graph.model import Edge, Graph, Node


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


# --------------------------------------------------------------------------- #
# Routing — Spring + JAX-RS                                                   #
# --------------------------------------------------------------------------- #
# Spring (``@GetMapping`` family) packages verb + path into one
# annotation. JAX-RS (``@GET``, ``@POST``, ...) splits them: the verb
# annotation is a marker (no args), and the path comes from a separate
# ``@Path("/route")`` annotation that may live on the method *or* on
# the enclosing class (where it acts as a prefix). Both styles compose
# the same way at the end — class prefix + method path + verb — so the
# handler logic is shared, just the annotation parsing diverges.
#
# We deliberately accept both fully-qualified and bare annotation names
# (``GetMapping`` and ``org.springframework.web.bind.annotation.GetMapping``).
# Tree-sitter-java models the latter as a ``scoped_identifier`` whose
# tail is the simple name; we extract the tail in :func:`_annotations_on`.

_VERB_MAP_SPRING: dict[str, str] = {
    "GetMapping":     "GET",
    "PostMapping":    "POST",
    "PutMapping":     "PUT",
    "PatchMapping":   "PATCH",
    "DeleteMapping":  "DELETE",
    "RequestMapping": "*",   # verb-agnostic; method= attribute would refine
}

# JAX-RS verb annotations are markers (no arguments). The path comes
# from a separate ``@Path`` annotation. ``HEAD`` and ``OPTIONS`` exist
# in the spec but are rare in practice; including them is free.
_VERB_MAP_JAXRS: dict[str, str] = {
    "GET":     "GET",
    "POST":    "POST",
    "PUT":     "PUT",
    "DELETE":  "DELETE",
    "PATCH":   "PATCH",  # not in the original JAX-RS but RESTeasy/Quarkus add it
    "HEAD":    "HEAD",
    "OPTIONS": "OPTIONS",
}

# Combined view used by handlers. The two dicts are keyed on disjoint
# annotation names (Spring's ``GetMapping`` vs JAX-RS's ``GET``) so
# merging is safe.
_VERB_MAP: dict[str, str] = {**_VERB_MAP_SPRING, **_VERB_MAP_JAXRS}

# Lombok annotations that synthesize getter/setter methods at compile
# time. We can't see the bytecode, but a downstream caller that does
# ``user.getName()`` against a ``@Data`` class would be flagged as a
# dangling call by the resolver — so we synthesize the implied methods
# on the graph side, with a marker decorator so ``inspect`` can show
# the user "this method is generated, look at the @Data on the class".
_LOMBOK_ANNS = {"Data", "Value", "Getter", "Setter", "Builder",
                "AllArgsConstructor", "NoArgsConstructor",
                "RequiredArgsConstructor"}

# Generic wrappers we automatically unwrap when extracting variable
# types. ``Optional<User>`` is a wrapper around ``User``; calls on the
# *unwrapped* value (``user.getName()``) are what the agent cares
# about, so we record ``User`` rather than ``Optional`` for the var
# type. We don't try to be exhaustive — these are the wrappers that
# show up >95% of the time in JDK + Spring + Reactor / RxJava code.
_GENERIC_WRAPPERS = {
    # Standard library — Optional, single-element wrappers.
    "Optional", "OptionalInt", "OptionalLong", "OptionalDouble",
    # Reactive / async wrappers.
    "Future", "CompletableFuture", "Mono", "Flux", "Single", "Maybe",
    "Observable", "Publisher",
    # Sometimes you call methods on the inner element of a single-typed
    # collection (rare but legal — ``stream.findFirst().get().method()``);
    # supporting Iterable / Collection / List / Stream / Set as wrappers
    # is too aggressive (most calls are *on* the collection, not the
    # element), so we leave them out.
}


# --------------------------------------------------------------------------- #
# Visitor                                                                     #
# --------------------------------------------------------------------------- #


class _JavaVisitor:
    """Recursive-descent walker over a Java parse tree.

    Java's namespacing differs from Python/JS: a ``.java`` file is a
    *compilation unit* whose top-level class is, by convention, named
    after the file. So unlike Python/JS — where each file is its own
    module containing classes — Java's "file" and "top-level class"
    are essentially the same identity. To match this we treat the
    *package* as the only module-like container (one per package,
    shared across all files in it), and let the file's top-level
    class be addressable directly as ``package.ClassName`` rather
    than ``package.FileStem.ClassName``.

    Practical effect:

    *   ``com.example.Counter`` is a class.
    *   ``com.example.Counter.inc`` is a method on it.
    *   ``com.example`` is a ``module``-kinded container, deduplicated
        across every file in the same package.
    *   Files with no ``package`` declaration produce class nodes with
        bare-name ids (``Loose``) and no enclosing module node.
    """

    def __init__(self, package: Optional[str], file: str, graph: Graph,
                 source: bytes) -> None:
        self.package = package
        self.file = file
        self.graph = graph
        self.source = source
        # Scope stack. Starts with the package (if any) so top-level
        # classes get the right qname ``package.ClassName`` via
        # ``_qname``. Empty when the file has no ``package`` line —
        # top-level classes then become root-level ids (``ClassName``).
        self._scope: List[str] = [package] if package else []
        # Per-class stack of HTTP path prefixes from a class-level
        # @RequestMapping. Empty string when no prefix; popped when we
        # leave the class. This lets nested classes inherit the right
        # prefix for inner controllers (rare but legal).
        self._route_prefix: List[str] = [""]
        # Import map: local-name → fully-qualified target qname.
        # Java has three import shapes we care about:
        #     import com.foo.Bar;                    →  {"Bar": "com.foo.Bar"}
        #     import static com.foo.Bar.METHOD;      →  {"METHOD": "com.foo.Bar.METHOD"}
        #     import com.bar.*;                      →  packages list, see below
        # The first two go straight into _imports. Wildcard imports
        # don't bind a single name; they expand the *namespaces* the
        # resolver searches for unresolved identifiers, so we keep
        # them in a separate list :attr:`_wildcard_packages`.
        self._imports: Dict[str, str] = {}
        self._wildcard_packages: List[str] = []
        # Variable-type stack. Each frame is ``{var_name: type_local_name}``.
        # Pushed/popped alongside the scope stack — class fields land
        # in the class frame (visible to all methods on that class),
        # method parameters and locals land in the method frame.
        # ``type_local_name`` is the source-as-written identifier
        # (``Service``); the resolver upgrades it to a qname using
        # the import map (or falls back to same-package).
        self._var_types: List[Dict[str, str]] = (
            [{}] if package is None else [{}]
        )
        # Pending call edges. See JS visitor's ``_pending_calls`` doc
        # for the forward-reference rationale. Tuple shape extended
        # with two cross-class hints:
        #   * ``receiver_type_local``: bare receiver's declared type
        #     (e.g. ``Service`` for ``s.compute()`` after ``Service s = ...``).
        #     ``None`` for unqualified or ``this``/``super`` calls.
        #   * ``receiver_chain``: the full member-access chain when the
        #     receiver is itself a member access (``this.svc.repo.find()``
        #     records ``["this", "svc", "repo"]``). Empty list when the
        #     chain is depth-≤1 (the common case the resolver handles
        #     via the scope walk).
        self._pending_calls: List[
            Tuple[str, List[str], int, Optional[str], List[str]]
        ] = []
        # Lombok field-collection stack. Each frame is a list of
        # ``(field_name, type_local, [field_lombok_anns])`` tuples
        # gathered while walking the body of a class that itself
        # carries ``@Data``/``@Getter``/``@Setter``. Pushed by
        # :func:`_h_class_or_interface` only when class-level Lombok
        # markers are present, popped after the body walk so
        # :func:`_synthesise_lombok` can emit synthetic
        # getter/setter nodes.
        self._lombok_field_stack: List[List[Tuple[str, Optional[str], List[str]]]] = []
        # Class field-type registry: ``class_qname → {field_name: type_local}``.
        # Populated by :func:`_h_field_declaration` during the body
        # walk; handed off to the global field-type sink for the
        # multi-hop chain resolver. Spans methods that don't know
        # about each other directly — a chain ``this.svc.repo.find()``
        # in one method needs the ``svc`` field's type from the class
        # frame even though we're not in the class scope at call time.
        self._field_types_by_class: Dict[str, Dict[str, str]] = {}
        # Add a module-equivalent node for the package. Deduplicated by
        # :meth:`Graph.add_node` if another file in the same package
        # already added it. We don't bind ``file=`` to a single source
        # path because the package is a *namespace*, not a file — its
        # presence in survey/seek is informational.
        if package:
            graph.add_node(Node(
                id=package, label=package.rsplit(".", 1)[-1],
                kind="module", file=file, line=1,
            ))

    # ----- entry ----------------------------------------------------------- #

    def visit(self, root: TSNode) -> None:
        """Walk the tree. Call resolution is deferred to the global
        post-scan pass (:func:`resolve_pending`) so cross-file
        sibling-class lookups see the *complete* graph instead of a
        partial one whose contents depend on file iteration order."""
        self._walk(root)

    def _walk(self, node: TSNode) -> None:
        h = _DISPATCH.get(node.type)
        if h is not None:
            h(self, node)
        else:
            for c in node.children:
                self._walk(c)

    # ----- helpers --------------------------------------------------------- #

    @property
    def _current(self) -> Optional[str]:
        """Innermost enclosing scope qname; ``None`` at file root for
        unpackaged files (legal in Java; rare but legal)."""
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

        Returns the bare ``name`` when the scope stack is empty (an
        unpackaged file's top-level class) — that's how we get
        ``Loose`` instead of ``.Loose``.
        """
        return f"{self._current}.{name}" if self._scope else name

    @staticmethod
    def _find_modifiers(node: TSNode) -> Optional[TSNode]:
        """Return the ``modifiers`` child by type, since this grammar
        version doesn't expose it as a named field on
        ``method_declaration`` / ``class_declaration``. Modifiers must
        appear before the type/name children, so a linear scan is
        cheap (typically 1-3 leading children)."""
        for c in node.children:
            if c.type == "modifiers":
                return c
            # ``modifiers`` is always at the head; once we see the
            # main "name"/"type"/"class" tokens we know we've passed it.
            if c.type in {"identifier", "type_identifier", "class",
                          "interface", "enum", "record",
                          "void_type", "integral_type", "floating_point_type"}:
                return None
        return None

    def _push(self, qname: str) -> None:
        """Enter a nested scope (class / method / constructor).

        Pushes both the qname onto :attr:`_scope` *and* a fresh frame
        onto :attr:`_var_types`. Keeps lookup semantics identical to
        the JS visitor — see :meth:`_TsVisitor._push` for the doc."""
        self._scope.append(qname)
        self._var_types.append({})

    def _pop(self) -> None:
        self._scope.pop()
        self._var_types.pop()

    def _record_var_type(self, name: str, type_local: str) -> None:
        if self._var_types:
            self._var_types[-1][name] = type_local

    def _resolve_var_type(self, name: str) -> Optional[str]:
        for frame in reversed(self._var_types):
            if name in frame:
                return frame[name]
        return None

    def _push_prefix(self, prefix: str) -> None:
        # Concatenate base + new while normalising slashes.
        base = self._route_prefix[-1].rstrip("/")
        nxt = prefix if prefix.startswith("/") else f"/{prefix}"
        self._route_prefix.append(f"{base}{nxt}".rstrip("/") or "/")

    def _pop_prefix(self) -> None:
        self._route_prefix.pop()

    # ----- emit -----------------------------------------------------------  #

    def _add_class(self, qname: str, name: str, node: TSNode,
                   bases: Optional[str] = None,
                   decorators: Optional[List[str]] = None) -> None:
        from evariste.scanner.ast_utils import build_ast_path, extract_ts_literals
        self.graph.add_node(Node(
            id=qname, label=name, kind="class",
            file=self.file, line=self._line(node),
            end_line=self._end_line(node), parent=self._current,
            signature=bases, decorators=decorators or [],
            start_byte=node.start_byte,
            end_byte=node.end_byte,
            ast_kind=node.type,
            ast_path=build_ast_path(self._scope, node.type, name),
            literals=extract_ts_literals(node, self.source),
        ))
        # Skip the contains edge when the class is at file root with
        # no package — there's no parent node to point from.
        if self._current is not None:
            self.graph.add_edge(Edge(
                source=self._current, target=qname, kind="contains",
            ))

    def _add_method(self, qname: str, name: str, node: TSNode, *,
                    signature: Optional[str], decorators: List[str],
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

    def _add_call_edge(self, target_name: str, line: int,
                       receiver: Optional[str] = None,
                       chain: Optional[List[str]] = None) -> None:
        """Queue a call edge for end-of-file resolution.

        ``receiver`` is the bare-identifier receiver of a member call
        (``s`` in ``s.compute()``); ``None`` for unqualified calls
        (``compute()``) and for ``this``/``super`` receivers (we route
        those through the scope walk, not the type lookup, since
        ``this``'s type is the enclosing class — already visible via
        ``self._scope``).

        ``chain`` is the full receiver chain when depth > 1 (e.g.
        ``["this", "svc", "repo"]`` for ``this.svc.repo.find()``); the
        resolver walks it left-to-right, looking up each segment's
        declared type to step from one class to the next. Depth-1
        chains stay empty — they're handled adequately by the cheaper
        single-receiver lookup. The chain is only used by the resolver
        when both the cheaper paths miss, so the cost of carrying it
        is amortised."""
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
        """Push pending calls into a graph-level sink list.

        Each entry carries everything the resolver needs — the package
        prefix (for sibling-class scoping), the imports map, the
        wildcard-package list, and the package qname.

        Class-field type info is *not* per-entry; it lives on the
        graph in a single ``field_types`` dict keyed by class qname,
        merged across every file. The chain walker reads this map to
        hop ``svc → ServiceQname`` and so on. We populate it from
        :attr:`_field_types_by_class` (which the field handler
        accumulates during the walk) here at hand-off time.
        """
        prefix = (self.package + ".") if self.package else ""
        imports_snapshot = dict(self._imports)
        wildcards_snapshot = list(self._wildcard_packages)
        for target_name, scope, line, type_local, chain in self._pending_calls:
            sink.append((
                prefix, target_name, scope, line, type_local,
                imports_snapshot, wildcards_snapshot,
                self.package or "", list(chain),
            ))
        # Merge per-class field-type maps. Keyed by *class qname*,
        # values map field-name → local type identifier (still a local
        # name; the resolver upgrades to a qname using the same import
        # rules as the single-receiver path).
        for class_qname, fmap in self._field_types_by_class.items():
            existing = field_types_sink.setdefault(class_qname, {})
            existing.update(fmap)


# --------------------------------------------------------------------------- #
# Annotation parsing                                                          #
# --------------------------------------------------------------------------- #


def _annotations_on(v: _JavaVisitor, modifiers: Optional[TSNode]) -> List[Tuple[str, Optional[str]]]:
    """Return a list of (annotation_name, primary_string_literal_or_None)
    pairs found on a ``modifiers`` node. Used by both the class-level
    and method-level handlers.

    The string literal — when present — is the most common payload of a
    Spring routing annotation: ``@GetMapping("/users")``. We don't try
    to parse named arguments yet (``@RequestMapping(method=GET, path="/x")``
    uses the literal too, just slightly differently); a follow-up can
    handle the full annotation_argument_list.
    """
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
    """Return the first ``"..."`` literal inside an annotation argument list.

    Handles three forms used by Spring users in the wild:
      ``@GetMapping("/x")``                       — single positional
      ``@RequestMapping(value="/x")``             — named ``value=``
      ``@RequestMapping(path="/x", method=GET)``  — named ``path=``
    """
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


# --------------------------------------------------------------------------- #
# Per-node handlers                                                           #
# --------------------------------------------------------------------------- #


def _h_package_declaration(v: _JavaVisitor, node: TSNode) -> None:
    """``package com.foo.bar;`` — currently informational; module qname
    is derived from the file path + package, but we already set the
    module node in ``__init__``. We could re-key it here, but that
    breaks per-file id stability if two files in the same package
    redeclare. Easier rule: the path-derived module name wins, the
    package declaration is silent."""
    return  # no-op; module already added


def _h_import_declaration(v: _JavaVisitor, node: TSNode) -> None:
    """Parse a single ``import ...;`` into the visitor's import maps.

    Three shapes:

    *   ``import com.foo.Bar;``               → bind ``Bar`` →
        ``com.foo.Bar`` (the most common case — class import).
    *   ``import static com.foo.Bar.METHOD;`` → bind ``METHOD`` →
        ``com.foo.Bar.METHOD`` (static import; lets ``METHOD()``
        unqualified calls resolve to the imported function).
    *   ``import com.bar.*;``                 → push ``com.bar``
        onto :attr:`_wildcard_packages` so the resolver can search
        it for unresolved bare identifiers later.

    Aliases don't exist in Java imports — the local name is always
    the trailing component of the FQN. (Kotlin has ``import x as y``;
    Java does not.)
    """
    is_static = False
    has_asterisk = False
    fqn_node: Optional[TSNode] = None
    for c in node.children:
        # ``static`` and ``*`` aren't always exposed as fields, so
        # match by type. Both are anonymous keyword/punctuation tokens
        # in tree-sitter-java.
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
            # ``import static com.foo.Bar.*;`` is a wildcard *static*
            # import — every static method on ``com.foo.Bar`` is
            # available unqualified. We treat the parent class as
            # the wildcard source so the resolver can probe
            # ``com.foo.Bar.X`` for unresolved ``X()`` calls.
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
    """Pull a single local class identifier out of a Java type node,
    unwrapping generics and arrays where possible.

    Why unwrap: ``Optional<User> u = ...; u.get().getName()`` — the
    user actually calls ``getName`` on a ``User``, not on
    ``Optional``. Tracking ``u`` as ``User`` (rather than as
    ``Optional``) makes the call resolver attribute the second method
    call to ``User.getName`` directly. Same logic for ``Mono<X>`` /
    ``Future<X>`` in reactive code.

    What we don't unwrap: ``List<X>``, ``Map<K, V>``, ``Set<X>`` — most
    method calls on these are *on the collection*, not on its element
    (``list.size()``, ``map.put(...)``). Unwrapping there would be
    actively wrong — every call to ``.size()`` on the unwrapped
    inner type would be a phantom edge.

    Falls back to ``None`` for shapes we don't grok (lambdas with
    inferred types, capture types, complex nested generics).
    """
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
        # ``User[] users`` — the *element* type is the relevant one
        # for the rare ``users[0].method()`` shape. Same rationale as
        # generic unwrapping.
        elem = type_node.child_by_field_name("element")
        if elem is None and type_node.named_children:
            elem = type_node.named_children[0]
        if elem is not None:
            return _extract_type_local(v, elem)
    return None


def _h_local_variable_declaration(v: _JavaVisitor, node: TSNode) -> None:
    """``Foo x = new Foo();`` / ``Service s = makeIt();`` — record the
    var-name → type binding, then walk the initializer for any nested
    calls.

    Java permits multiple declarators per declaration
    (``int a = 1, b = 2;``), so we iterate.  Type extraction is now
    delegated to :func:`_extract_type_local` so ``Optional<User>``
    becomes ``User`` and ``Mono<Service>`` becomes ``Service``.
    """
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
    """``private Service service = new Service();`` at class scope.

    Same shape as :func:`_h_local_variable_declaration` but with two
    extra responsibilities:

    1.  **Class-level field-type map** — fields are visible to every
        method on the class. We register the field's type in the
        class's var-type frame (which is exactly the current frame
        when a class body is being walked), so ``self._resolve_var_type``
        finds it from any inner method.
    2.  **Lombok bookkeeping** — when the enclosing class carries
        ``@Data`` / ``@Getter`` / ``@Setter`` (i.e. there's a
        non-empty :attr:`_lombok_field_stack` frame), we capture each
        declared field's name + type + per-field annotation set so
        :func:`_synthesise_lombok` can later emit the implied accessor
        nodes against the right field types.
    """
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
        # We're inside the class body when this handler runs, so
        # ``self._current`` *is* the class qname (the class handler
        # pushed it before walking the body).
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
        # No type extracted (rare — generic w/ wildcard, etc.) but we
        # still want to record the field name for Lombok synthesis;
        # the synthesised accessor's signature falls back to "Object".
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
    """Emit synthetic getter/setter nodes for a Lombok-annotated class.

    Lombok rules we model:

    *   ``@Data`` — getters for *all* fields, setters for non-final fields.
        Models the most common Lombok shape (immutable POJO with mutators).
    *   ``@Value`` — getters only (immutable POJO).
    *   ``@Getter`` on the class — getters for all fields.
    *   ``@Setter`` on the class — setters for all fields.
    *   ``@Getter`` on an individual field — overrides class-level
        absence; per-field Lombok annotations win.
    *   ``@Setter`` on an individual field — same.

    Generated nodes carry ``decorators=["@<lombok_marker>"]`` so the
    user can see they're synthetic when ``inspect``-ing them. We don't
    emit ``call`` edges for the bodies — they're conceptually trivial
    (return the field / assign the field), and ``inspect`` shows the
    backing field via the route attribute pointing at "field=<name>".

    The synthesis happens *after* the class body walk so all fields are
    captured before we decide which accessors to generate (the user
    cares about the full set, not whichever fields appeared before the
    accessor query).
    """
    # Class-level deltas — what does the marker imply for every field?
    cls_getters = bool(class_anns & {"Data", "Value", "Getter"})
    cls_setters = bool(class_anns & {"Data", "Setter"})  # not Value (immutable)
    line = v._line(class_node)
    for field_name, type_local, field_anns in fields:
        per_getter = "Getter" in field_anns
        per_setter = "Setter" in field_anns
        want_getter = cls_getters or per_getter
        want_setter = cls_setters or per_setter
        # Naming: ``boolean isFoo()`` is the Java convention for
        # boolean fields (Lombok respects it). We don't track field
        # types deeply enough to know the boolean case reliably, so
        # we always emit ``getX``/``setX`` — false negatives on
        # ``isFoo`` are tolerable; the agent can still find the field
        # via the class.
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
    """class / interface / enum / record.

    Reads class-level annotations to establish the route prefix used by
    method handlers below:

    *   Spring: ``@RequestMapping("/api")`` (literal payload).
    *   JAX-RS: ``@Path("/api")`` (literal payload).

    Either one wins (they're mutually exclusive in real code — a class
    using JAX-RS doesn't also annotate with Spring). When both are
    present (legacy migration code) the first one wins; we don't try
    to merge.

    The same annotation pass also detects Lombok markers so the body
    walk knows whether to synthesise getter/setter nodes for declared
    fields. Lombok detection happens up-front (rather than after the
    body walk) because the field declarations live *inside* the body —
    we need to know whether to capture them as we go, not after.
    """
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

    # Capture the annotation names on the class node itself so
    # ``inspect`` can show ``@RestController`` / ``@Path`` / ``@Data`` /
    # etc. without the user opening the file. Mirrors what the Python
    # visitor does for @decorator stacks on classes.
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

    # Detect Lombok class-level markers so the body walk knows whether
    # to synthesise accessors. We capture them by name; the actual
    # synthesis happens in :func:`_synthesise_lombok` after the body
    # walk so we have the full field list.
    lombok_class_anns = {n for n, _ in anns if n in _LOMBOK_ANNS}

    v._push(qname)
    v._push_prefix(prefix or "")
    # Always push a Lombok field-collection frame — even when the class
    # itself isn't annotated, *individual fields* can carry ``@Getter``
    # / ``@Setter`` (e.g. ``@Getter private String x;`` on a plain
    # class).  The synthesis step at the end of the body walk filters
    # to the fields that actually want accessors, so a class with no
    # Lombok at all costs us only an empty list.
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
    """``public ResponseEntity<X> getX() { ... }``.

    Detects routes from two annotation styles:

    *   Spring: a single ``@GetMapping("/x")`` (or family) carries verb
        + path. The class-level prefix comes from
        ``@RequestMapping("/api")``.
    *   JAX-RS: verb is a marker annotation (``@GET``, ``@POST``, …) and
        the path is on a separate ``@Path("/x")``. The class-level
        prefix comes from class-level ``@Path("/api")``. We require the
        verb annotation to be present — a method with only ``@Path``
        is a sub-resource locator (returns another resource), not an
        endpoint, so we don't tag it.
    """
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
            # Method-level @Path is optional; when absent, the route
            # is just the class-level prefix (a JAX-RS resource method
            # at the resource's root).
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
    """Concatenate a class-level prefix with a method-level path,
    normalising slashes so duplicates don't sneak in.

    Examples:
        prefix=""           path="/x"   →  "GET /x"
        prefix="/api"       path="/x"   →  "GET /api/x"
        prefix="/api/"      path="/x"   →  "GET /api/x"
        prefix="/api"       path=""     →  "GET /api"
        prefix=""           path=""     →  "GET /"
    """
    if path and not path.startswith("/"):
        path = "/" + path
    full = (prefix.rstrip("/") + path) if prefix else path
    if not full:
        full = "/"
    return f"{verb} {full}"


def _h_constructor_declaration(v: _JavaVisitor, node: TSNode) -> None:
    """``public Foo(...) { ... }`` — same as a method but the name is the
    enclosing class. We synthesise a method node so callers asking for
    callers of ``Foo`` find ``new Foo()`` sites."""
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
    """``foo()`` / ``obj.foo()`` / ``this.foo()`` / ``this.svc.repo.foo()``.

    Three receiver shapes:

    1.  ``obj`` is a plain identifier → record as ``receiver`` for the
        single-hop resolver path.
    2.  ``obj`` is ``this`` / ``super`` → record as receiver but the
        resolver routes through scope walk instead of type lookup.
    3.  ``obj`` is itself a member-access (``this.svc.repo`` or
        ``a.b.c``) → flatten into a chain that the resolver walks
        left-to-right, hopping from one class's field type to the
        next. Without this, ``this.service.repo.find()`` looks like
        a call to ``find`` on an unknown receiver and falls through
        to the same-package unique-method lookup, which is fragile
        when ``find`` is a common name across packages.
    """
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
    """Return a left-to-right list of identifiers from a Java
    ``field_access`` chain.

    ``this.svc.repo`` parses as ``field_access(field_access(this, svc), repo)``.
    Walking it linearly gives us the identifier sequence the resolver
    needs.  Returns the empty list when the chain contains anything
    we can't represent as a plain identifier (a method call mid-chain,
    a parenthesised expression, etc.) — the resolver then falls back
    to the simpler single-receiver path.
    """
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
    """``new Foo(...)``. Treat as a call to ``Foo``'s constructor — that's
    what the agent question "where do we instantiate Foo?" needs."""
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


# Pending-call entry. Mirrors :data:`evariste.scanner.languages.typescript._PendingCall`.
#   prefix              — package prefix for sibling-class scoping
#   target_name         — the call's textual target
#   scope_snapshot      — scope stack at call site
#   line                — source line
#   receiver_type_local — local class name of receiver, or None
#   imports             — file's import map (local → FQN)
#   wildcards           — list of wildcard-imported packages
#   package             — file's own package (for same-package fallback)
#   chain               — full receiver chain when depth > 1
#                         (``["this", "svc", "repo"]`` for
#                         ``this.svc.repo.find()``); empty list when
#                         the chain is depth ≤ 1 and the simpler
#                         receiver_type_local path is enough.
_PendingCallJ = Tuple[str, str, List[str], int, Optional[str],
                      Dict[str, str], List[str], str, List[str]]


# --------------------------------------------------------------------------- #
# Module qname                                                                #
# --------------------------------------------------------------------------- #


# NOTE: we deliberately *do not* derive a per-file module qname for Java
# (unlike Python/JS). See :class:`_JavaVisitor`'s docstring for the
# rationale: in Java the file's identity *is* the top-level class, so
# making them separate nodes produces the wrong parent chain. We only
# extract the package; the visitor uses it as the namespace prefix.


_PACKAGE_RE = re.compile(rb"^\s*package\s+([\w.]+)\s*;", re.MULTILINE)


def _extract_package(source: bytes) -> Optional[str]:
    """Cheap pre-parse extraction of the ``package`` declaration.

    Done with a regex on the first ~2 KB of the file so we don't pay
    for tree-sitter twice. Java forbids comments / strings before
    ``package`` (it must be the first non-comment statement), but our
    regex is generous enough to handle leading licence headers — we
    just look for ``package <ids> ;``. Falls back to ``None`` when not
    present (loose ``.java`` files outside a package, common in
    legacy/student code).
    """
    head = source[: 4096]
    # Strip simple ``//``/``/* ... */`` comments so a commented-out
    # ``// package foo.bar;`` doesn't fool us. Crude but adequate.
    head = re.sub(rb"//.*", b"", head)
    head = re.sub(rb"/\*.*?\*/", b"", head, flags=re.DOTALL)
    m = _PACKAGE_RE.search(head)
    return m.group(1).decode("ascii") if m else None


# --------------------------------------------------------------------------- #
# Public entry point                                                          #
# --------------------------------------------------------------------------- #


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
    # Field-type map for multi-hop chains. Lives on the graph (rather
    # than per pending-call) because chain resolution needs to peek at
    # *any* class's field types, not just the current file's. Multi-
    # file scans accumulate via ``hand_off_pending``'s ``update``.
    field_types_sink = getattr(graph, "_java_field_types", None)
    if field_types_sink is None:
        field_types_sink = {}
        graph._java_field_types = field_types_sink  # type: ignore[attr-defined]
    # Imports sink keyed by class qname so the chain walker can resolve
    # field-type local names against the *original declaring file's*
    # imports rather than the call-site file's. Without this, a chain
    # ``this.svc.repo.find()`` whose ``svc`` is declared on a class
    # in another file would lose the import context that maps
    # ``Repo`` → ``com.example.repo.Repo``.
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
    """Materialize every pending Java call edge against the now-complete
    graph.

    Resolution priority (mirrors the JS resolver, with Java-specific
    wildcard import handling at the end):

    1. **Receiver-type lookup** — ``s.compute()`` where ``s`` is
       declared ``Service s = ...``: resolve ``Service`` via imports
       (or fall back to same-package), then look up
       ``<ServiceQname>.compute``.
    2. **Scope walk** — innermost outward.
    3. **Imports** — bare ``Foo()`` / ``new Foo()`` / static-imported
       ``METHOD()`` resolves directly via the import map.
    4. **Wildcard packages** — for unresolved bare ``Foo``, try
       ``<wildcard>.Foo`` for each wildcard-imported package. First
       match wins; multiple matches → skip.
    5. **Same-package class lookup** — ``new SiblingClass()`` /
       ``SiblingClass`` references.
    6. **Same-package unique-method lookup** — ``method()`` calls
       where exactly one method by that name exists in the package.
    7. **Placeholder** — bare-name target.

    Idempotent (clears the pending list after running)."""
    pending: List[_PendingCallJ] = getattr(graph, "_java_pending_calls", [])
    if not pending:
        return

    indices: Dict[str, Tuple[Dict[str, str], Dict[str, List[str]]]] = {}

    def _indices_for(prefix: str) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
        if prefix in indices:
            return indices[prefix]
        cls_idx: Dict[str, str] = {}
        meth_idx: Dict[str, List[str]] = {}
        for nid, node in graph.nodes.items():
            if prefix and not nid.startswith(prefix):
                continue
            tail = nid.rsplit(".", 1)[-1]
            if node.kind == "class":
                cls_idx.setdefault(tail, nid)
            elif node.kind in {"function", "endpoint"}:
                meth_idx.setdefault(tail, []).append(nid)
        indices[prefix] = (cls_idx, meth_idx)
        return cls_idx, meth_idx

    field_types: Dict[str, Dict[str, str]] = getattr(
        graph, "_java_field_types", {}
    )
    imports_by_class: Dict[str, Tuple[Dict[str, str], List[str], str]] = (
        getattr(graph, "_java_imports_by_class", {})
    )

    def _resolve_local_type(local: str, imports: Dict[str, str],
                            pkg: str, wildcards: List[str]) -> List[str]:
        """Return every plausible qname for a *local* type identifier.

        Order matters — explicit imports first (most specific), then
        same-package, then wildcard packages. Used both by the
        single-receiver path and the multi-hop chain walker below.
        """
        cands: List[str] = []
        if local in imports:
            cands.append(imports[local])
        elif pkg:
            cands.append(f"{pkg}.{local}")
        else:
            cands.append(local)
        for wp in wildcards:
            cands.append(f"{wp}.{local}")
        return cands

    def _hop_field_to_class(class_qname: str, field: str) -> Optional[str]:
        """Resolve ``class_qname.<field>`` to the type's qname.

        Reads :data:`field_types` for the local type identifier, then
        upgrades it to a qname using the *declaring* class's imports
        (not the caller's). Returns ``None`` when the field isn't on
        the class, or when its type doesn't match any graph node.
        """
        fmap = field_types.get(class_qname)
        if not fmap:
            return None
        type_local = fmap.get(field)
        if type_local is None:
            return None
        ctx = imports_by_class.get(class_qname)
        if ctx is None:
            # Fall back to bare local name; resolver will compare to
            # graph nodes and probably miss for cross-package chains.
            return type_local if type_local in graph.nodes else None
        f_imports, f_wildcards, f_pkg = ctx
        for cand in _resolve_local_type(type_local, f_imports, f_pkg, f_wildcards):
            if cand in graph.nodes:
                return cand
        return None

    for entry in pending:
        (prefix, target_name, scope, line, type_local,
         imports, wildcards, pkg, chain) = entry
        target = target_name
        resolved = False

        # 1. Receiver-type lookup (single-hop). Try (in order): the
        #    explicit import, the same-package candidate, then every
        #    wildcard-imported package. First hit wins. Wildcards
        #    matter especially in legacy Java where
        #    ``import com.foo.*;`` is the norm — without probing them,
        #    ``b.run()`` after ``Bar b = new Bar()`` where ``Bar`` is
        #    wildcard-imported can't be resolved.
        if type_local:
            for type_qname in _resolve_local_type(type_local, imports, pkg, wildcards):
                cand = f"{type_qname}.{target_name}"
                if cand in graph.nodes:
                    target = cand
                    resolved = True
                    break

        # 1b. Multi-hop chain — e.g. ``this.svc.repo.find()``.
        #     We walk the chain left to right, anchoring on the
        #     enclosing class for ``this``, then hopping field-to-
        #     field-type via :func:`_hop_field_to_class`. The final
        #     class qname plus ``target_name`` is the candidate.
        if not resolved and chain and len(chain) >= 2:
            # Anchor: ``this`` resolves to the innermost class in the
            # scope (one above the method we're in); a leading
            # identifier ``a`` resolves via the var-type stack —
            # which we already pre-resolved into ``type_local`` for
            # depth-1 chains, but for depth ≥ 2 we have to look it
            # up here. For now we trust ``type_local`` to be correct
            # when chain[0] isn't ``this`` (the visitor sets it from
            # the same lookup that would happen here).
            anchor_qname: Optional[str] = None
            if chain[0] == "this":
                # Innermost enclosing class — the method's parent in
                # ``scope`` is the class qname.
                if len(scope) >= 2:
                    anchor_qname = scope[-2]
            elif type_local:
                # Single-hop receiver-type lookup, but stop at the
                # first match instead of probing in graph membership.
                for type_qname in _resolve_local_type(
                        type_local, imports, pkg, wildcards):
                    if type_qname in graph.nodes:
                        anchor_qname = type_qname
                        break
            if anchor_qname is not None:
                cur_class: Optional[str] = anchor_qname
                # Hop through each intermediate field. The last element
                # is the field whose declared type we want; everything
                # before it (excluding chain[0] which is the anchor)
                # is intermediate hops.
                ok = True
                for hop in chain[1:]:
                    next_class = _hop_field_to_class(cur_class, hop)
                    if next_class is None:
                        ok = False
                        break
                    cur_class = next_class
                if ok and cur_class:
                    cand = f"{cur_class}.{target_name}"
                    if cand in graph.nodes:
                        target = cand
                        resolved = True

        # 2. Scope walk.
        if not resolved:
            for scope_qname in reversed(scope):
                cand = f"{scope_qname}.{target_name}"
                if cand in graph.nodes:
                    target = cand
                    resolved = True
                    break

        # 3. Imports.
        if not resolved and target_name in imports:
            imported_qname = imports[target_name]
            if imported_qname in graph.nodes:
                target = imported_qname
                resolved = True
            else:
                target = imported_qname

        # 4. Wildcard packages — single-match resolution only, to avoid
        #    arbitrary picks when several wildcards happen to declare
        #    a same-named class.
        if not resolved and wildcards:
            hits: List[str] = []
            for wp in wildcards:
                cand = f"{wp}.{target_name}"
                if cand in graph.nodes:
                    hits.append(cand)
            if len(hits) == 1:
                target = hits[0]
                resolved = True

        # 5/6. Same-package class / method lookup.
        if not resolved:
            cls_idx, meth_idx = _indices_for(prefix)
            if target_name in cls_idx:
                target = cls_idx[target_name]
                resolved = True
            else:
                candidates = meth_idx.get(target_name, [])
                if len(candidates) == 1:
                    target = candidates[0]
                    resolved = True

        graph.add_edge(Edge(
            source=scope[-1], target=target, kind="call",
            call_lines=[line],
        ))
        if target not in graph.nodes:
            graph.add_node(Node(
                id=target, label=target.rsplit(".", 1)[-1], kind="function",
            ))

    graph._java_pending_calls = []  # type: ignore[attr-defined]
    # Field-type and import-by-class snapshots are kept on the graph
    # for the lifetime of the analysis (they're cheap and other tools
    # may want them later — e.g. a future cross-class refactor
    # detector). We *do* zero out only the call list so a re-resolve
    # is idempotent.
