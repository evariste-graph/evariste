"""Auto-derived breadcrumb labels for graph nodes ("petit poucet")."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from evariste_core.graph.model import Graph


# Vocabulary

# Known label names.
KNOWN_LABELS: frozenset = frozenset({
    "http_gate",
    "validator",
    "external_io",
    "entry_point",
    "verified",
    "route_get",
    "route_post",
    "route_put",
    "route_patch",
    "route_delete",
    "route_ws",
    "test",
    "prod",
    "test_fixture",
    "http_client",
    "auth_critical",
    "role",
})


# Call-target prefixes that signal external I/O.
_EXTERNAL_IO_PREFIXES: tuple = (
    "requests.",          # popular HTTP client
    "httpx.",             # async HTTP client (FastAPI ecosystem)
    "urllib.",            # stdlib HTTP
    "urllib3.",           # underlying urllib3
    "aiohttp.",           # async HTTP server/client
    "socket.",            # raw TCP/UDP
    "subprocess.",        # spawn external processes
    "os.system",          # legacy shell-out
    "os.popen",
    "shutil.",            # filesystem ops with side effects (copy, rmtree)
    "boto3.",             # AWS SDK
    "google.cloud.",      # GCP SDK
    "psycopg2.",          # PG driver
    "psycopg.",           # PG driver v3
    "aiosqlite.",         # async sqlite (we use it; agent should know)
    "redis.",             # Redis client
    "smtplib.",           # email send
)

# Methods on a pydantic model that count as "data ingress / validation". pydantic v1: ``parse_obj`` /.
_VALIDATOR_METHOD_NAMES: frozenset = frozenset({
    "__init__",
    "parse_obj",
    "parse_raw",
    "model_validate",
    "model_validate_json",
    "model_construct",
})

# First token of ``Node.route`` ("GET /users") → a verb label.
_ROUTE_VERBS: Dict[str, str] = {
    "GET": "route_get",
    "POST": "route_post",
    "PUT": "route_put",
    "PATCH": "route_patch",
    "DELETE": "route_delete",
    "WS": "route_ws",
    "WEBSOCKET": "route_ws",
}

_TEST_DIR_NAMES: frozenset = frozenset({
    "tests", "test", "__tests__", "spec",
})
_TEST_FILE_SUFFIXES: tuple = (
    "_test.py", "_test.ts", "_test.tsx", "_test.js",
    ".test.ts", ".test.tsx", ".test.js",
    ".spec.ts", ".spec.tsx", ".spec.js",
)

# Decorator needles (unparsed strings like ``pytest.fixture`` /
# ``app.get("/x")`` / ``login_required``).
_FIXTURE_NEEDLES: tuple = ("fixture", "parametrize")
_AUTH_DECO_NEEDLES: tuple = (
    "login_required",
    "require_auth",
    "requires_auth",
    "auth_required",
    "permission_required",
    "get_current_user",
)
_AUTH_CALL_PREFIXES: tuple = (
    "bcrypt.",
    "passlib.",
    "argon2.",
    "jose.",
    "jwt.",
)

_ROLE_CAP = 160


# Annotation record


@dataclass(frozen=True)
class Annotation:
    """One label attached to one node."""

    node_id: str
    label: str
    confidence: float = 1.0
    source: str = "detector"
    notes: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Drop ``notes`` when empty so JSON consumers don't have to check for null — same convention.
        if d.get("notes") is None:
            d.pop("notes", None)
        return d


# Edge annotations


@dataclass(frozen=True)
class EdgeAnnotation:
    """One label attached to one directed edge."""

    source_id: str
    target_id: str
    edge_kind: str
    label: str
    confidence: float = 1.0
    source: str = "detector"
    notes: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if d.get("notes") is None:
            d.pop("notes", None)
        return d


# Edge-kind vocabulary — the full set the scanner emits.
KNOWN_EDGE_KINDS: frozenset = frozenset({
    "call",
    "contains",
    "reads",
    "writes",
    "calls_http",
})


def index_edge_annotations_by_endpoint(
    annotations: Iterable["EdgeAnnotation"],
) -> Dict[tuple, List["EdgeAnnotation"]]:
    """Build a ``(source_id, target_id, edge_kind) → [EdgeAnnotation]`` map for O(1) per-edge lookup at handler time."""
    out: Dict[tuple, List["EdgeAnnotation"]] = {}
    for a in annotations:
        key = (a.source_id, a.target_id, a.edge_kind)
        out.setdefault(key, []).append(a)
    return out


# Detectors


def _detect_http_gates(graph: Graph) -> List[Annotation]:
    """An ``http_gate`` is a node tagged ``kind=="endpoint"`` directly."""
    out: List[Annotation] = []
    for node in graph.nodes.values():
        if node.kind == "endpoint":
            out.append(Annotation(node_id=node.id, label="http_gate"))
    return out


def _detect_validators(graph: Graph) -> List[Annotation]:
    """A ``validator`` is a method on a pydantic-model class that converts external input into a typed object."""
    out: List[Annotation] = []

    # Cache parent-class lookup so the inner loop is O(1) per node.
    # A model's class node is reused for many methods.
    class_patterns: Dict[str, List[str]] = {}
    for node in graph.nodes.values():
        if node.kind == "class" and node.pattern:
            class_patterns[node.id] = node.pattern

    for node in graph.nodes.values():
        if node.kind != "function":
            continue
        if node.parent is None or node.parent not in class_patterns:
            continue
        if "pydantic_model" not in class_patterns[node.parent]:
            continue
        # ``label`` is the bare method name (``__init__``, ``model_validate``, etc.) — distinct from ``id`` which is.
        if node.label in _VALIDATOR_METHOD_NAMES:
            out.append(Annotation(node_id=node.id, label="validator"))
    return out


def _detect_external_io(graph: Graph) -> List[Annotation]:
    """An ``external_io`` node calls a library that touches the world outside this Python process (HTTP, DB, FS."""
    # source-id -> set of distinct labels we'd emit; using a set means rescanning the same edge a second time.
    hit: Dict[str, set] = defaultdict(set)
    for edge in graph.edges:
        if edge.kind != "call":
            continue
        target = edge.target
        for prefix in _EXTERNAL_IO_PREFIXES:
            if target.startswith(prefix) or target == prefix.rstrip("."):
                hit[edge.source].add("external_io")
                break

    # Emit in node-id order so the result list is deterministic (matters for the idempotency contract and for.
    out: List[Annotation] = []
    for source_id in sorted(hit):
        # Skip annotations on nodes we don't have a record for — shouldn't happen in practice (every edge.source is.
        if source_id not in graph.nodes:
            continue
        out.append(Annotation(node_id=source_id, label="external_io"))
    return out


def _detect_entry_points(graph: Graph) -> List[Annotation]:
    """An ``entry_point`` is a function the static analyzer flagged as reachable from a module's ``if __name__ ==."""
    out: List[Annotation] = []
    for node in graph.nodes.values():
        if getattr(node, "dispatched_from_main", False):
            out.append(Annotation(node_id=node.id, label="entry_point"))
    return out


def _detect_route_verbs(graph: Graph) -> List[Annotation]:
    """HTTP verb on an endpoint, from ``Node.route`` (``GET /users``)."""
    out: List[Annotation] = []
    for node in sorted(graph.nodes.values(), key=lambda n: n.id):
        route = getattr(node, "route", None) or ""
        verb = route.strip().split(None, 1)[0].upper() if route.strip() else ""
        label = _ROUTE_VERBS.get(verb)
        if label:
            out.append(Annotation(node_id=node.id, label=label))
    return out


def _detect_test_vs_prod(graph: Graph) -> List[Annotation]:
    """``test`` on anything in a test path; ``prod`` on live gates/entries."""
    out: List[Annotation] = []
    for node in sorted(graph.nodes.values(), key=lambda n: n.id):
        if is_test_file(getattr(node, "file", None)):
            out.append(Annotation(node_id=node.id, label="test"))
            continue
        is_gate = node.kind == "endpoint"
        is_entry = bool(getattr(node, "dispatched_from_main", False))
        if is_gate or is_entry:
            out.append(Annotation(node_id=node.id, label="prod"))
    return out


def _detect_decorator_roles(graph: Graph) -> List[Annotation]:
    """``test_fixture`` / ``auth_critical`` from decorator strings."""
    hit: Dict[str, set] = defaultdict(set)
    for node in graph.nodes.values():
        for deco in getattr(node, "decorators", None) or []:
            low = deco.lower()
            if any(needle in low for needle in _FIXTURE_NEEDLES):
                hit[node.id].add("test_fixture")
            if any(needle in low for needle in _AUTH_DECO_NEEDLES):
                hit[node.id].add("auth_critical")
    out: List[Annotation] = []
    for nid in sorted(hit):
        if nid not in graph.nodes:
            continue
        for label in sorted(hit[nid]):
            out.append(Annotation(node_id=nid, label=label))
    return out


def _detect_http_clients(graph: Graph) -> List[Annotation]:
    """Outgoing HTTP — ``calls_http`` edges or analyzer ``http_calls``."""
    ids: set = set()
    for edge in graph.edges:
        if edge.kind == "calls_http" and edge.source in graph.nodes:
            ids.add(edge.source)
    for node in graph.nodes.values():
        if getattr(node, "http_calls", None):
            ids.add(node.id)
    return [
        Annotation(node_id=nid, label="http_client")
        for nid in sorted(ids)
    ]


def _detect_auth_critical(graph: Graph) -> List[Annotation]:
    """Call into bcrypt / jwt / argon2 — the secrets edge of the map."""
    ids: set = set()
    for edge in graph.edges:
        if edge.kind != "call":
            continue
        target = edge.target
        if any(
            target.startswith(prefix) or target == prefix.rstrip(".")
            for prefix in _AUTH_CALL_PREFIXES
        ):
            if edge.source in graph.nodes:
                ids.add(edge.source)
    return [
        Annotation(node_id=nid, label="auth_critical")
        for nid in sorted(ids)
    ]


def _detect_docstring_roles(graph: Graph) -> List[Annotation]:
    """First sentence of a function/class/endpoint docstring as ``role``."""
    out: List[Annotation] = []
    for node in sorted(graph.nodes.values(), key=lambda n: n.id):
        if node.kind not in {"function", "class", "endpoint"}:
            continue
        sentence = _first_sentence(getattr(node, "docstring", None) or "")
        if not sentence:
            continue
        out.append(Annotation(
            node_id=node.id, label="role", notes=sentence,
        ))
    return out


def is_test_file(file: Optional[str]) -> bool:
    """True for test code in any language the scanner reads: ``test_x.py``, ``conftest.py``, ``x.test.ts`` /."""
    if not file:
        return False
    path = Path(file.replace("\\", "/"))
    name = path.name.lower()
    if name.startswith("test_") or name == "conftest.py":
        return True
    if any(name.endswith(suf) for suf in _TEST_FILE_SUFFIXES):
        return True
    return bool({p.lower() for p in path.parts} & _TEST_DIR_NAMES)


def _first_sentence(text: str) -> str:
    raw = " ".join((text or "").strip().split())
    if not raw:
        return ""
    for sep in (". ", "! ", "? "):
        idx = raw.find(sep)
        if idx != -1:
            raw = raw[: idx + 1]
            break
    return raw[:_ROLE_CAP]


_ALL_DETECTORS = (
    _detect_http_gates,
    _detect_validators,
    _detect_external_io,
    _detect_entry_points,
    _detect_route_verbs,
    _detect_test_vs_prod,
    _detect_decorator_roles,
    _detect_http_clients,
    _detect_auth_critical,
    _detect_docstring_roles,
)


# Top-level API


def derive_annotations(graph: Graph) -> List[Annotation]:
    """Run every registered detector against ``graph`` and return the union of their outputs."""
    sig = (len(graph.nodes), len(graph.edges))
    cached = getattr(graph, "_derived_annotations", None)
    if cached is not None and cached[0] == sig:
        return list(cached[1])
    out: List[Annotation] = []
    for detector in _ALL_DETECTORS:
        out.extend(detector(graph))
    try:
        graph._derived_annotations = (sig, out)  # type: ignore[attr-defined]
    except AttributeError:
        pass
    return list(out)


def merge_annotations(
    graph: Graph,
    *extras: Optional[Iterable[Annotation]],
) -> List[Annotation]:
    """Derive detector labels, then overlay stored / stamp rows."""
    merged: Dict[tuple, Annotation] = {}
    for ann in derive_annotations(graph):
        merged[(ann.node_id, ann.label, ann.source)] = ann
    for group in extras:
        if not group:
            continue
        for ann in group:
            merged[(ann.node_id, ann.label, ann.source)] = ann
    return list(merged.values())


def index_by_node(
    annotations: Iterable[Annotation],
) -> Dict[str, List[Annotation]]:
    """Group a flat annotation list by ``node_id`` for O(1) lookup."""
    out: Dict[str, List[Annotation]] = defaultdict(list)
    for ann in annotations:
        out[ann.node_id].append(ann)
    return out


def count_by_label(annotations: Iterable[Annotation]) -> Dict[str, int]:
    """Histogram for the ``brief`` tool's ``bookmarks`` field."""
    counts: Dict[str, int] = defaultdict(int)
    for ann in annotations:
        counts[ann.label] += 1
    return dict(sorted(counts.items()))
