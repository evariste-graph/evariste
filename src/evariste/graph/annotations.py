"""Auto-derived breadcrumb labels for graph nodes ("petit poucet").

Motivation
----------

LLM agents that drive Évariste rediscover the same high-level facts on
every new conversation: *which function is the auth gate, which class is
a pydantic validator, which call eventually does network I/O*. Each
rediscovery costs a chain of `seek` → `inspect` → `excerpt` calls
against the same code. Multiply that by every fresh chat and the agent
spends a sizable fraction of its budget re-learning the shape of a
codebase that hasn't changed.

This module emits a small, deliberate set of **node-level labels** at
graph load time so the next agent gets the answer for free in the very
first `brief` it asks for. The labels are:

* ``http_gate``    — function reached by an HTTP framework (the handler
                     a request lands on first)
* ``validator``    — pydantic-model method that converts untyped input
                     into a structured object
* ``external_io``  — function that calls a network/disk/subprocess
                     library directly (so the agent knows where the
                     "edge of the world" is without grepping)
* ``route_*``      — HTTP verb on an endpoint (``route_get``, …)
* ``test`` / ``prod`` — test-path vs production HTTP/entry nodes
* ``test_fixture`` — ``@pytest.fixture`` / ``parametrize``
* ``http_client``  — outgoing ``calls_http`` (or ``Node.http_calls``)
* ``auth_critical`` — auth decorator or bcrypt/jwt-style call target
* ``role``         — first sentence of the docstring (notes), not NER

These are AST facts. Do not wire :mod:`evariste.scanner.labels` or a customer
API key into this module — the map must stay $0.

The set is cheap, runs in O(nodes + edges), and emits high-signal
labels. New detectors are one-PR-each and should follow the same
shape — a pure function over ``Graph`` returning a list of
:class:`Annotation`.

What's deliberately NOT in here (yet)
--------------------------------------

* Persistence — Phase 1 derives labels on every WS handshake from the
  Graph that's already in memory. Cheap (a few ms for ~1.5k nodes).
  Phase 2 will add a SQLite table for *human / agent-written* labels
  (notes, knowledge, "I tried X, it didn't work"), which DO need to
  survive a restart.
* Paid / customer-key labelling — :mod:`evariste.scanner.labels` is an optional
  local cache for *intent* lines, never the GPS. Do not call Haiku
  (or any hosted NER) while building the map.

Design constraints
------------------

* **Pure**: detectors take a ``Graph``, return a ``list[Annotation]``.
  No I/O, no globals. Easy to unit-test, easy to run from anywhere.
* **Idempotent**: calling :func:`derive_annotations` twice on the same
  Graph yields the same list (same items, same order). Important for
  Phase 2 when we ``INSERT OR IGNORE`` into the DB.
* **JSON-friendly**: ``Annotation.to_dict()`` produces a plain dict so
  it can be embedded directly in tool responses with no special
  encoder.
* **Cheap**: total derivation must complete in well under one second on
  a 5k-node graph (the largest we've seen in production). Each
  detector touches the graph at most once.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from evariste.graph.model import Graph


# --------------------------------------------------------------------------- #
# Vocabulary                                                                  #
# --------------------------------------------------------------------------- #

# Known label names. Centralised so callers (and a future admin UI) can
# enumerate them without grepping for string literals. Adding a label
# here is intentional — it documents the meaning of the tag.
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


# Call-target prefixes that signal external I/O. We match against the
# raw edge target string (which for cross-module calls is the dotted
# name as parsed from the source, like ``requests.get``) rather than
# resolving the target node, because most of these targets *aren't*
# Évariste-graph nodes — they're external libraries the analyzer
# stubs out. So an "edge to a target that isn't in our node map" is
# itself a strong signal.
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

# Methods on a pydantic model that count as "data ingress / validation".
# pydantic v1: ``parse_obj`` / ``parse_raw``; pydantic v2: ``model_validate``
# / ``model_validate_json``. ``__init__`` covers both eras (it's the
# canonical "make a model from a dict" path).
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


# --------------------------------------------------------------------------- #
# Annotation record                                                           #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Annotation:
    """One label attached to one node.

    Frozen so the dataclass is hashable — lets us deduplicate via a
    ``set`` when a node would otherwise receive the same label twice
    (e.g. a function that's *both* an HTTP gate and calls ``requests``;
    that's two distinct labels so no dedupe, but a single detector
    must never emit the same ``(node, label, source)`` twice).

    ``confidence`` is in [0.0, 1.0]. Detectors emit 1.0 for "this fact
    is fully determined by the graph structure" (e.g. *this node's
    parent is an HTTP endpoint*) and lower values for heuristics. We
    don't currently surface the number in tool output but it's there
    for Phase 2 ranking when agent-written annotations compete with
    detector ones.

    ``source`` is one of:

    * ``"detector"`` — emitted by this module
    * ``"agent"``    — written by an LLM agent via a future ``annotate``
                       tool (Phase 2)
    * ``"human"``    — written by a developer through the admin UI
                       (Phase 2)
    """

    node_id: str
    label: str
    confidence: float = 1.0
    source: str = "detector"
    notes: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Drop ``notes`` when empty so JSON consumers don't have to
        # check for null — same convention :func:`evariste.mcp.graph_ops.node_out`
        # uses for optional Node fields.
        if d.get("notes") is None:
            d.pop("notes", None)
        return d


# --------------------------------------------------------------------------- #
# Edge annotations                                                            #
# --------------------------------------------------------------------------- #
# Nodes aren't the only place memory should live. "This call is a
# hot path", "this edge was added in Oct 2026 to work around X" —
# those facts belong on the *relationship*, not the endpoints. So
# we mirror :class:`Annotation` for edges.
#
# Design mirrors ``Annotation`` 1:1 so storage, serialization, and
# the ``annotate`` MCP tool reuse the same patterns. The only
# shape difference: an edge is identified by (source_id, target_id,
# edge_kind) instead of a single node_id.


@dataclass(frozen=True)
class EdgeAnnotation:
    """One label attached to one directed edge.

    The composite id ``(source_id, target_id, edge_kind)`` matches
    the way :class:`evariste.graph.model.Edge` is keyed by
    :meth:`evariste.graph.model.Graph.find_edge` — so an annotation
    survives any transformation that preserves the edge identity
    (same thing nodes get via their id).

    ``edge_kind`` is one of the strings the scanner uses on
    :attr:`Edge.kind`: ``"call"``, ``"contains"``, ``"reads"``,
    ``"writes"``, ``"calls_http"``. Validated at write time so a
    typo doesn't create a dangling row the UI can't surface.
    """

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


# Edge-kind vocabulary — the full set the scanner emits. Centralised
# so the ``annotate`` MCP tool can validate without a type-import
# chain back to :mod:`evariste.graph.model`.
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
    """Build a ``(source_id, target_id, edge_kind) → [EdgeAnnotation]``
    map for O(1) per-edge lookup at handler time.

    Mirrors :func:`index_by_node` for the node case so callers that
    display an edge (``mesh``, future graph-viz tooltips) can
    collect all annotations in constant time per hover without
    scanning the whole list.
    """
    out: Dict[tuple, List["EdgeAnnotation"]] = {}
    for a in annotations:
        key = (a.source_id, a.target_id, a.edge_kind)
        out.setdefault(key, []).append(a)
    return out


# --------------------------------------------------------------------------- #
# Detectors                                                                   #
# --------------------------------------------------------------------------- #


def _detect_http_gates(graph: Graph) -> List[Annotation]:
    """An ``http_gate`` is a node tagged ``kind=="endpoint"`` directly.

    In Évariste's static model, an endpoint *is* the handler function
    — the analyzer attaches the route string and bumps the kind from
    "function" to "endpoint" when it sees ``@app.get("/...")`` (and
    similar Flask / Starlette decorators). So the detector is trivial:
    every endpoint node is an HTTP gate. We don't propagate the label
    to handlers' callees because that would dilute the signal (an
    agent asking "which functions are HTTP gates" wants the gates, not
    the utility layer downstream of them).
    """
    out: List[Annotation] = []
    for node in graph.nodes.values():
        if node.kind == "endpoint":
            out.append(Annotation(node_id=node.id, label="http_gate"))
    return out


def _detect_validators(graph: Graph) -> List[Annotation]:
    """A ``validator`` is a method on a pydantic-model class that
    converts external input into a typed object.

    Two things must be true:

    1. The node's parent is a class with ``"pydantic_model"`` in its
       ``pattern`` list (set by the pattern-detection pass in
       :mod:`evariste.scanner.engine`).
    2. The node's bare name (``short_label``) is one of the canonical
       validation entry points (see :data:`_VALIDATOR_METHOD_NAMES`).

    We deliberately *don't* tag every method on a pydantic model —
    a model can have lots of business-logic methods that have nothing
    to do with input validation. Restricting to the canonical names
    keeps the signal sharp.
    """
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
        # ``label`` is the bare method name (``__init__``, ``model_validate``,
        # etc.) — distinct from ``id`` which is the fully-qualified
        # path. Match against the bare name so we don't have to do
        # any string manipulation.
        if node.label in _VALIDATOR_METHOD_NAMES:
            out.append(Annotation(node_id=node.id, label="validator"))
    return out


def _detect_external_io(graph: Graph) -> List[Annotation]:
    """An ``external_io`` node calls a library that touches the world
    outside this Python process (HTTP, DB, FS, subprocess, ...).

    Implementation: walk the call edges once, group by source. For
    each source-node, check if *any* of its outgoing call-targets
    matches a prefix in :data:`_EXTERNAL_IO_PREFIXES`. If yes, that
    source gets one ``external_io`` annotation (deduped — a function
    that calls both ``requests.get`` and ``requests.post`` still gets
    exactly one label).

    Note we match against the *target string* on the edge, not against
    a target node, because external libraries typically aren't nodes
    in our graph (the analyzer stubs them out as bare dotted names).
    That's a feature: an edge to a name we don't know about is exactly
    the case we want to flag, because *we know we don't know what's
    behind it*.
    """
    # source-id -> set of distinct labels we'd emit; using a set means
    # rescanning the same edge a second time (impossible today, but a
    # future detector might compose this fn) is a no-op.
    hit: Dict[str, set] = defaultdict(set)
    for edge in graph.edges:
        if edge.kind != "call":
            continue
        target = edge.target
        for prefix in _EXTERNAL_IO_PREFIXES:
            if target.startswith(prefix) or target == prefix.rstrip("."):
                hit[edge.source].add("external_io")
                break

    # Emit in node-id order so the result list is deterministic
    # (matters for the idempotency contract and for human-friendly
    # diffs when we eventually persist).
    out: List[Annotation] = []
    for source_id in sorted(hit):
        # Skip annotations on nodes we don't have a record for —
        # shouldn't happen in practice (every edge.source is a
        # known node) but defensive against malformed snapshots.
        if source_id not in graph.nodes:
            continue
        out.append(Annotation(node_id=source_id, label="external_io"))
    return out


def _detect_entry_points(graph: Graph) -> List[Annotation]:
    """An ``entry_point`` is a function the static analyzer flagged as
    reachable from a module's ``if __name__ == "__main__":`` guard
    (directly or transitively through a dispatch table).

    The analyzer does the heavy lifting and stores the result in
    ``Node.dispatched_from_main`` — this detector just lifts it
    into the annotation surface so the agent can ask "what runs
    when you ``python -m foo``?" via ``brief`` / ``inspect``
    instead of grep-and-trace.

    Old snapshots predating that field have ``dispatched_from_main=False``
    (the dataclass default), so this detector silently emits nothing
    for them — backward compatible.
    """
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
    """``test`` on anything in a test path; ``prod`` on live gates/entries.

    Blanket-tagging every production function would drown ``brief``.
    Production is reserved for HTTP gates and ``entry_point`` nodes
    that are *not* under a test tree — the streets a GPS should name.
    """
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
    """First sentence of a function/class/endpoint docstring as ``role``.

    This is the cheap stand-in for NER. Modules are skipped — their
    docs are usually package blurbs, not a street name.
    """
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
    """True for test code in any language the scanner reads: ``test_x.py``,
    ``conftest.py``, ``x.test.ts`` / ``x.spec.tsx``, or a file under
    ``tests/`` / ``__tests__/`` / ``spec/``."""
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


# --------------------------------------------------------------------------- #
# Top-level API                                                               #
# --------------------------------------------------------------------------- #


def derive_annotations(graph: Graph) -> List[Annotation]:
    """Run every registered detector against ``graph`` and return the
    union of their outputs.

    Order: within a label, results are in node-id order (each detector
    is responsible for its own sort, see :func:`_detect_external_io`
    for the canonical pattern). Across labels, detectors run in the
    declaration order of :data:`_ALL_DETECTORS`. This makes the
    returned list both *deterministic* and *stable across runs* —
    important so a future ``INSERT OR IGNORE`` into a persistence
    table behaves predictably.
    """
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
    """Derive detector labels, then overlay stored / stamp rows.

    MCP used to treat the store as XOR with derivation: an empty
    ``get_annotations`` result skipped ``http_gate`` entirely.
    Dashboard ``GET /graph`` never loaded either. Callers now always
    start from :func:`derive_annotations` and let later groups win
    on ``(node_id, label, source)`` so a ``verified`` stamp sits on
    top of a detector tag without wiping the rest of the index.
    """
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
    """Group a flat annotation list by ``node_id`` for O(1) lookup.

    Used by the MCP layer to attach a node's annotations to its
    ``inspect`` response without walking the whole list per request.
    """
    out: Dict[str, List[Annotation]] = defaultdict(list)
    for ann in annotations:
        out[ann.node_id].append(ann)
    return out


def count_by_label(annotations: Iterable[Annotation]) -> Dict[str, int]:
    """Histogram for the ``brief`` tool's ``bookmarks`` field.

    Returned dict is in label-name order so the JSON response is
    deterministic across calls (clients/tests can pin against it).
    """
    counts: Dict[str, int] = defaultdict(int)
    for ann in annotations:
        counts[ann.label] += 1
    return dict(sorted(counts.items()))
