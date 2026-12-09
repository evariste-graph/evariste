"""Pure data layer for the static call graph."""
from __future__ import annotations

import contextvars as _contextvars
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

__all__ = [
    "Node", "Edge", "Graph", "GRAPH",
    "REPO_ID_SEP", "strip_repo",
    "current_graph", "set_active_graph", "reset_active_graph",
]


# Dataclasses


@dataclass
class Node:
    """A single vertex of the static graph."""

    id: str
    label: str
    kind: str                         # "module" | "class" | "function" | "endpoint" | "global"
    file: Optional[str] = None
    line: Optional[int] = None
    end_line: Optional[int] = None    # for source extraction (``ast.end_lineno``)
    parent: Optional[str] = None      # compound-node parent (module / class)
    route: Optional[str] = None       # e.g. "GET /users" for endpoints
    fields: Optional[List[dict]] = None
    annotation: Optional[str] = None
    signature: Optional[str] = None
    docstring: Optional[str] = None
    # Semantic role labels (multi-label). See :mod:`evariste.scanner.engine`
    # for the full list of recognised archetypes.
    pattern: Optional[List[str]] = None
    decorators: Optional[List[str]] = None
    # Per-parameter value-domain summary, populated for functions only.
    params: Optional[Dict[str, dict]] = None
    # Reachability flags (petit poucet).
    dispatched_from_main: bool = False
    exported_via_all: bool = False
    referenced_at_module_level: bool = False
    # Multi-repo workspace tag. ``None`` for single-repo scans.
    # When set, the id is prefixed ``{repo}::{qname}``.
    repo: Optional[str] = None
    # Outbound HTTP calls captured by the TS/JS visitor; see
    # :mod:`evariste.scanner.languages.typescript` for the entry schema.
    http_calls: Optional[List[dict]] = None
    # Logging call sites inside this function's body, in file order.
    log_calls: Optional[List[dict]] = None
    # ``except:`` blocks inside this function's body.
    except_blocks: Optional[List[dict]] = None
    # Exact AST address captured at scan time across all languages (Python AST + tree-sitter TS/JS/Java/C#/Dart).
    start_byte: Optional[int] = None
    end_byte: Optional[int] = None
    ast_kind: Optional[str] = None
    ast_path: Optional[str] = None
    # Deduplicated string / UI text literals extracted inside this symbol's
    # AST body during scan so ``recall._text_hits`` does not re-read files.
    literals: Optional[List[str]] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Edge:
    source: str
    target: str
    kind: str = "call"                # "call" | "contains" | "reads" | "writes"
    # Lines in ``source``'s file where this call/reference appears.
    call_lines: List[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Graph:
    """In-memory graph."""

    nodes: Dict[str, Node] = field(default_factory=dict)
    edges: List[Edge] = field(default_factory=list)
    # File text captured at scan time, keyed by the absolute path stored on ``Node.file``.
    sources: Dict[str, str] = field(default_factory=dict, repr=False, compare=False)
    # Package version that built this graph.
    built_with: Optional[str] = None
    # Things the scan could not do well enough to trust silently (a scan root below the import root, …).
    warnings: List[str] = field(default_factory=list, compare=False)
    # Index by (source, target, kind) so merge() can combine call-site
    # lists rather than silently dropping the second edge.
    _edges_by_key: Dict[tuple, Edge] = field(default_factory=dict)
    # Transient call-site arg observations, accumulated by ``_Visitor`` and folded into ``Node.params`` by.
    _observations: Dict[str, Dict[str, List[str]]] = field(
        default_factory=dict, repr=False, compare=False,
    )
    # FastAPI dependency aliases (``AdminUser = Annotated[User, Depends(get_admin)]``) → provider ids, and every.
    _di_aliases: Dict[str, List[str]] = field(
        default_factory=dict, repr=False, compare=False,
    )
    _di_uses: List[tuple] = field(
        default_factory=list, repr=False, compare=False,
    )
    # ``class id → {field: class ref}`` from ``self.users = UserRepository(…)``
    # and ``users: UserRepository``, so ``store.users.get()`` resolves.
    _field_types: Dict[str, Dict[str, str]] = field(
        default_factory=dict, repr=False, compare=False,
    )
    # ``module id → {name: import target}`` for module-level imports, so
    # ``pkg.models.User`` follows ``pkg/models/__init__.py``'s re-export.
    _reexports: Dict[str, Dict[str, str]] = field(
        default_factory=dict, repr=False, compare=False,
    )
    # Monotonic version bumped whenever nodes or edges mutate so lazy indexes (adjacency, inverted search index.
    _mutation_version: int = field(default=0, repr=False, compare=False)
    _adj_cache: Optional[tuple] = field(default=None, repr=False, compare=False)
    _prior_adj_cache: Optional[tuple] = field(default=None, repr=False, compare=False)
    _search_index_cache: Optional[tuple] = field(default=None, repr=False, compare=False)
    _knowledge_cache: Optional[tuple] = field(default=None, repr=False, compare=False)

    def _bump_version(self) -> None:
        self._mutation_version += 1

    def adjacency(self) -> tuple:
        """Cached ``(out_calls, in_calls, in_http, out_http)`` maps."""
        sig = (self._mutation_version, len(self.edges))
        cached = self._adj_cache
        if cached is not None and cached[0] == sig:
            return cached[1]
        out_calls: Dict[str, List[str]] = {}
        in_calls: Dict[str, List[str]] = {}
        in_http: Dict[str, List[str]] = {}
        out_http: Dict[str, List[str]] = {}
        for edge in self.edges:
            if edge.kind == "call":
                out_calls.setdefault(edge.source, []).append(edge.target)
                in_calls.setdefault(edge.target, []).append(edge.source)
            elif edge.kind == "calls_http":
                in_http.setdefault(edge.target, []).append(edge.source)
                out_http.setdefault(edge.source, []).append(edge.target)
        maps = (out_calls, in_calls, in_http, out_http)
        self._adj_cache = (sig, maps)
        return maps

    def add_node(self, node: Node) -> None:
        """Add or upgrade a node."""
        existing = self.nodes.get(node.id)
        if existing is None:
            self.nodes[node.id] = node
            self._bump_version()
            return
        is_upgrade = (
            (existing.file is None and node.file is not None)
            or (existing.kind == "function" and node.kind == "endpoint")
        )
        if is_upgrade:
            self.nodes[node.id] = node
            self._bump_version()

    def add_edge(self, edge: Edge) -> None:
        """Add or merge an edge."""
        key = (edge.source, edge.target, edge.kind)
        existing = self._edges_by_key.get(key)
        if existing is None:
            self._edges_by_key[key] = edge
            self.edges.append(edge)
            self._bump_version()
            return
        existing.call_lines = list(
            dict.fromkeys(existing.call_lines + edge.call_lines)
        )

    def find_edge(self, source: str, target: str,
                  kind: Optional[str] = None) -> Optional[Edge]:
        """Look up an edge by endpoints."""
        if kind is not None:
            return self._edges_by_key.get((source, target, kind))
        for k in ("call", "reads", "writes"):
            hit = self._edges_by_key.get((source, target, k))
            if hit is not None:
                return hit
        return None

    def to_dict(self) -> dict:
        out = {
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for e in self.edges],
        }
        if self.warnings:
            out["warnings"] = list(self.warnings)
        hooks = getattr(self, "_ts_hook_calls", None)
        if hooks:
            out["hook_calls"] = [list(h) for h in hooks]
        return out

    def warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)


def base_names(signature: Optional[str]) -> List[str]:
    """Base classes in a class node's ``signature``: ``(Base, Generic[T], table=True)`` → ``["Base", "Generic"]``."""
    text = (signature or "").strip()
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1]
    items, depth, cur = [], 0, ""
    for ch in text + ",":
        if ch == "," and depth == 0:
            items.append(cur.strip())
            cur = ""
            continue
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        cur += ch
    return [i.split("[", 1)[0].strip() for i in items if i and "=" not in i.split("[", 1)[0]]


# Shared singleton + per-request swap
GRAPH = Graph()


_active_graph: _contextvars.ContextVar[Optional[Graph]] = _contextvars.ContextVar(
    "evariste_active_graph", default=None,
)


def current_graph() -> Graph:
    """Return the graph active in the current execution context."""
    scoped = _active_graph.get()
    return scoped if scoped is not None else GRAPH


def set_active_graph(graph: Optional[Graph]) -> _contextvars.Token:
    """Bind ``graph`` (or ``None`` to clear) for the current execution context."""
    return _active_graph.set(graph)


def reset_active_graph(token: _contextvars.Token) -> None:
    _active_graph.reset(token)


# Multi-repo namespacing
REPO_ID_SEP = "::"


def strip_repo(node_id: str) -> Tuple[Optional[str], str]:
    """Peel the ``{repo}::`` prefix off a node id if present."""
    if REPO_ID_SEP in node_id:
        head, tail = node_id.split(REPO_ID_SEP, 1)
        return head, tail
    return None, node_id
