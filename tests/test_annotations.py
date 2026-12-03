"""Tests for the petit-poucet (auto-derived label) layer.

Layers under test:

* :mod:`evariste.graph.annotations` — pure detector functions over a Graph
  (Phase 1 detectors + entry_point added in Phase 2). Constructed
  with hand-rolled Graph fixtures (cheaper and more deterministic
  than driving real source through the AST scanner).
* :mod:`evariste.scanner.engine` — the contextvar accessors that let MCP tool
  handlers find the per-tenant label index.
* :mod:`evariste.mcp` — the ``brief`` / ``inspect`` read handlers and
  the ``annotate`` / ``forget`` write handlers.
* :mod:`evariste.repositories` — persistence layer (Phase 2): the
  ``node_annotations`` table, its migration, and the four Store
  methods that put / get / delete / count annotation rows.
* :mod:`evariste.api.routers.ingestion` — the auto-derivation hook fired
  on POST /v1/scan: a fresh upload seeds detector labels for the
  new snapshot version, without the WS handshake doing any work.

Each section is independently runnable; the file is organized so a
failure points unambiguously to the broken layer.
"""

from __future__ import annotations

import pytest
from sqlalchemy import inspect

from evariste.graph.annotations import (
    Annotation,
    EdgeAnnotation,
    KNOWN_EDGE_KINDS,
    KNOWN_LABELS,
    count_by_label,
    derive_annotations,
    index_by_node,
    index_edge_annotations_by_endpoint,
    merge_annotations,
)
from evariste.scanner.engine import (
    Edge,
    Graph,
    Node,
    current_annotations,
    reset_active_annotations,
    set_active_annotations,
)


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def _add_node(g: Graph, **kw) -> Node:
    """Build a Node from kwargs and stuff it into ``g`` in one line.

    ``Graph.add_node`` has an "upgrade" rule that prefers the
    information-richest record when the same id is re-added; our test
    fixtures add each id exactly once so the rule never fires.
    """
    n = Node(**kw)
    g.add_node(n)
    return n


def _add_edge(g: Graph, source: str, target: str, kind: str = "call") -> None:
    g.add_edge(Edge(source=source, target=target, kind=kind))


# --------------------------------------------------------------------------- #
# Detector unit tests                                                         #
# --------------------------------------------------------------------------- #


def test_http_gate_detected_on_endpoint_node() -> None:
    """Any node tagged ``kind='endpoint'`` must receive an ``http_gate``
    label. The detector is intentionally trivial — the analyzer
    already does the hard work of recognising route decorators."""
    g = Graph()
    _add_node(g, id="app.api.create_user", label="create_user",
              kind="endpoint", route="POST /users",
              file="app/api.py", line=10)
    _add_node(g, id="app.util.dump", label="dump", kind="function",
              file="app/util.py", line=5)

    anns = derive_annotations(g)
    gates = [a for a in anns if a.label == "http_gate"]

    assert len(gates) == 1
    assert gates[0].node_id == "app.api.create_user"
    assert gates[0].source == "detector"
    assert gates[0].confidence == 1.0


def test_validator_requires_pydantic_parent_and_canonical_name() -> None:
    """A method only counts as ``validator`` if BOTH conditions hold:
    parent class has ``pydantic_model`` in its pattern list, AND the
    method's bare name is one of the canonical entry points.
    Anything else on a pydantic class (a business-logic method) must
    NOT be tagged.
    """
    g = Graph()
    _add_node(g, id="app.models.User", label="User", kind="class",
              pattern=["pydantic_model"], file="app/models.py", line=1)
    _add_node(g, id="app.models.User.__init__", label="__init__",
              kind="function", parent="app.models.User",
              file="app/models.py", line=2)
    _add_node(g, id="app.models.User.model_validate",
              label="model_validate", kind="function",
              parent="app.models.User", file="app/models.py", line=8)
    _add_node(g, id="app.models.User.business_logic",
              label="business_logic", kind="function",
              parent="app.models.User", file="app/models.py", line=15)
    # Sibling class that's NOT a pydantic model — its __init__ must
    # not be flagged even though the method name matches.
    _add_node(g, id="app.models.PlainClass", label="PlainClass",
              kind="class", pattern=[], file="app/models.py", line=30)
    _add_node(g, id="app.models.PlainClass.__init__", label="__init__",
              kind="function", parent="app.models.PlainClass",
              file="app/models.py", line=31)

    anns = derive_annotations(g)
    validators = {a.node_id for a in anns if a.label == "validator"}

    assert validators == {
        "app.models.User.__init__",
        "app.models.User.model_validate",
    }


def test_external_io_detected_by_call_target_prefix() -> None:
    """Any function with a call-edge to a target starting with one of
    the known external-I/O library prefixes (``requests.``, ``httpx.``,
    ``subprocess.``, ...) gets an ``external_io`` label. Functions
    that only call other local nodes don't.
    """
    g = Graph()
    _add_node(g, id="app.io.fetch", label="fetch", kind="function",
              file="app/io.py", line=1)
    _add_node(g, id="app.io.spawn", label="spawn", kind="function",
              file="app/io.py", line=10)
    _add_node(g, id="app.pure.add", label="add", kind="function",
              file="app/pure.py", line=1)
    # External libs aren't graph nodes — that's exactly the case the
    # detector flags. ``edge.target`` is the dotted name as parsed.
    _add_edge(g, "app.io.fetch", "requests.get")
    _add_edge(g, "app.io.spawn", "subprocess.run")
    # Same source calling external API twice produces ONE annotation,
    # not two — the detector dedupes (set semantics inside).
    _add_edge(g, "app.io.fetch", "requests.post")
    # Pure function calls another local function — no label.
    _add_edge(g, "app.pure.add", "app.pure.inner")

    anns = derive_annotations(g)
    io = {a.node_id for a in anns if a.label == "external_io"}

    assert io == {"app.io.fetch", "app.io.spawn"}


def test_derive_annotations_is_deterministic() -> None:
    """Calling :func:`derive_annotations` twice on the same Graph must
    yield identical lists (same order, same content). Important for
    the Phase 2 ``INSERT OR IGNORE`` persistence contract — order
    matters for human-readable diffs of the annotation table."""
    g = Graph()
    _add_node(g, id="app.h2", label="h2", kind="endpoint",
              route="GET /b", file="app/api.py", line=20)
    _add_node(g, id="app.h1", label="h1", kind="endpoint",
              route="GET /a", file="app/api.py", line=10)

    first = derive_annotations(g)
    second = derive_annotations(g)

    assert first == second
    gates = [a for a in first if a.label == "http_gate"]
    assert {a.node_id for a in gates} == {"app.h1", "app.h2"}


def test_merge_annotations_keeps_derive_when_store_empty() -> None:
    """An empty store used to XOR away ``http_gate``. Merge always derives."""
    g = Graph()
    _add_node(g, id="app.api.create_user", label="create_user",
              kind="endpoint", route="POST /users",
              file="app/api.py", line=10)
    merged = merge_annotations(g, [])
    assert any(a.label == "http_gate" for a in merged)


def test_merge_annotations_overlays_verified_stamps() -> None:
    g = Graph()
    _add_node(g, id="app.api.create_user", label="create_user",
              kind="endpoint", route="POST /users",
              file="app/api.py", line=10)
    stamp = Annotation(
        node_id="app.api.create_user",
        label="verified",
        source="agent",
        notes="pytest -q",
    )
    merged = merge_annotations(g, [stamp])
    labels = {(a.node_id, a.label) for a in merged}
    assert ("app.api.create_user", "http_gate") in labels
    assert ("app.api.create_user", "verified") in labels


def test_annotation_to_dict_drops_none_notes() -> None:
    """``notes`` is optional. When unset, it must not appear in the
    JSON dict — the inspect tool surfaces this dict directly and we
    don't want clients to have to null-check the field."""
    a = Annotation(node_id="x", label="http_gate")
    d = a.to_dict()
    assert "notes" not in d
    assert d == {
        "node_id": "x",
        "label": "http_gate",
        "confidence": 1.0,
        "source": "detector",
    }

    a2 = Annotation(node_id="x", label="http_gate", notes="hand-written")
    assert a2.to_dict()["notes"] == "hand-written"


def test_known_labels_matches_detector_outputs() -> None:
    """Catch the drift bug where a new detector emits a label not
    listed in :data:`KNOWN_LABELS`. Future tooling (admin UI, schema
    docs) reads ``KNOWN_LABELS``; an unlisted label would silently
    miss enumeration."""
    g = Graph()
    _add_node(g, id="ep", label="ep", kind="endpoint",
              route="GET /x", file="a.py", line=1)
    _add_node(g, id="cls", label="cls", kind="class",
              pattern=["pydantic_model"], file="a.py", line=10)
    _add_node(g, id="cls.__init__", label="__init__", kind="function",
              parent="cls", file="a.py", line=11)
    _add_node(g, id="caller", label="caller", kind="function",
              file="a.py", line=20)
    _add_edge(g, "caller", "requests.get")

    emitted = {a.label for a in derive_annotations(g)}
    assert emitted <= KNOWN_LABELS, (
        f"detector emitted labels not in KNOWN_LABELS: "
        f"{emitted - KNOWN_LABELS}"
    )


# --------------------------------------------------------------------------- #
# Index helpers                                                               #
# --------------------------------------------------------------------------- #


def test_index_by_node_groups_correctly() -> None:
    """The handler-side index is keyed by ``node_id``, with each value
    a list of every annotation for that node. Used by ``inspect`` to
    O(1)-lookup labels for the queried symbol."""
    anns = [
        Annotation(node_id="a", label="http_gate"),
        Annotation(node_id="b", label="validator"),
        Annotation(node_id="a", label="external_io"),
    ]
    idx = index_by_node(anns)
    assert set(idx.keys()) == {"a", "b"}
    assert {a.label for a in idx["a"]} == {"http_gate", "external_io"}
    assert [a.label for a in idx["b"]] == ["validator"]


def test_count_by_label_is_sorted() -> None:
    """``brief`` exposes this histogram. Sort guarantees deterministic
    JSON output across runs — tests/clients can pin against it."""
    anns = [
        Annotation(node_id="x", label="validator"),
        Annotation(node_id="y", label="http_gate"),
        Annotation(node_id="z", label="http_gate"),
    ]
    counts = count_by_label(anns)
    assert list(counts.keys()) == ["http_gate", "validator"]
    assert counts == {"http_gate": 2, "validator": 1}


# --------------------------------------------------------------------------- #
# Contextvar accessors                                                        #
# --------------------------------------------------------------------------- #


def test_current_annotations_defaults_to_empty_dict() -> None:
    """When no handshake bound anything (single-tenant CLI), the
    accessor must return an empty dict — not ``None`` — so callers
    can ``.get(id, [])`` without a null-check."""
    val = current_annotations()
    assert val == {}


def test_set_and_reset_active_annotations_isolates_binding() -> None:
    """The contextvar must round-trip through set/reset. Important
    so an exception in tool dispatch doesn't leak labels across
    tenants on the same uvicorn worker."""
    payload = {"a": [Annotation(node_id="a", label="http_gate")]}
    token = set_active_annotations(payload)
    try:
        assert current_annotations() is payload
    finally:
        reset_active_annotations(token)
    # After reset, the default empty dict is back.
    assert current_annotations() == {}


# --------------------------------------------------------------------------- #
# MCP tool surfacing                                                          #
# --------------------------------------------------------------------------- #


def test_brief_surfaces_bookmark_counts() -> None:
    """The ``brief`` handler reads from :func:`current_annotations` and
    must include a ``bookmarks`` field whose ``by_label`` counts the
    annotations bound in this context.
    """
    from evariste.mcp.context import Context
    from evariste.mcp.tools.orientation import tool_about
    from evariste.graph.model import set_active_graph, reset_active_graph

    g = Graph()
    _add_node(g, id="ep", label="ep", kind="endpoint",
              route="GET /x", file="a.py", line=1)
    _add_node(g, id="cls", label="cls", kind="class",
              pattern=["pydantic_model"], file="a.py", line=10)
    _add_node(g, id="cls.__init__", label="__init__", kind="function",
              parent="cls", file="a.py", line=11)

    idx = index_by_node(derive_annotations(g))
    g_tok = set_active_graph(g)
    a_tok = set_active_annotations(idx)
    try:
        ctx = Context(source_path=None, server_url=None, auth_token=None)
        out = tool_about({}, ctx)
    finally:
        reset_active_annotations(a_tok)
        reset_active_graph(g_tok)

    assert "bookmarks" in out
    by_label = out["bookmarks"]["by_label"]
    assert by_label["http_gate"] == 1
    assert by_label["validator"] == 1
    assert by_label["route_get"] == 1
    assert by_label["prod"] == 1


def test_entry_point_detector_lifts_dispatched_from_main() -> None:
    """The ``entry_point`` detector reads ``Node.dispatched_from_main``
    (set by the static analyzer's reachability pass) and surfaces a
    1:1 annotation. Older snapshots default the flag to False, so
    the detector silently emits nothing for them — backward compat."""
    g = Graph()
    _add_node(g, id="app.cli.main", label="main", kind="function",
              file="app/cli.py", line=10,
              dispatched_from_main=True)
    _add_node(g, id="app.cli.helper", label="helper", kind="function",
              file="app/cli.py", line=30,
              dispatched_from_main=True)
    _add_node(g, id="app.lib.unused", label="unused", kind="function",
              file="app/lib.py", line=5)

    anns = derive_annotations(g)
    eps = {a.node_id for a in anns if a.label == "entry_point"}
    assert eps == {"app.cli.main", "app.cli.helper"}


def test_route_verb_test_prod_http_client_role_and_auth() -> None:
    """Free map labels: verb, test vs prod, outgoing HTTP, docstring, auth."""
    g = Graph()
    _add_node(g, id="app.api.create", label="create", kind="endpoint",
              route="POST /users", file="app/api.py", line=1,
              docstring="Create a user from the signup form.")
    _add_node(g, id="app.api.fetch", label="fetch", kind="function",
              file="app/api.py", line=20)
    _add_node(g, id="tests.test_api.test_create", label="test_create",
              kind="function", file="tests/test_api.py", line=4)
    _add_node(g, id="tests.conftest.db", label="db", kind="function",
              file="tests/conftest.py", line=2,
              decorators=["pytest.fixture"])
    _add_node(g, id="app.auth.hash", label="hash", kind="function",
              file="app/auth.py", line=8,
              decorators=["login_required"])
    _add_edge(g, "app.api.fetch", "https://example.com/x", kind="calls_http")
    _add_edge(g, "app.auth.hash", "bcrypt.hashpw")

    anns = derive_annotations(g)
    by = {(a.node_id, a.label): a for a in anns}
    assert ("app.api.create", "route_post") in by
    assert ("app.api.create", "prod") in by
    assert ("app.api.create", "role") in by
    assert by[("app.api.create", "role")].notes == "Create a user from the signup form."
    assert ("tests.test_api.test_create", "test") in by
    assert ("tests.conftest.db", "test_fixture") in by
    assert ("app.api.fetch", "http_client") in by
    assert ("app.auth.hash", "auth_critical") in by
    emitted = {a.label for a in anns}
    assert emitted <= KNOWN_LABELS


def test_entry_point_emits_nothing_on_old_snapshot_without_flag() -> None:
    """Snapshots predating the ``dispatched_from_main`` field have it
    defaulted to False on every node — the detector must NOT trip on
    that. Important for backward compat with snapshots stored before
    migration #3."""
    g = Graph()
    _add_node(g, id="app.x", label="x", kind="function",
              file="app/x.py", line=1)
    eps = [a for a in derive_annotations(g) if a.label == "entry_point"]
    assert eps == []


def test_inspect_attaches_node_annotations() -> None:
    """``inspect`` on an HTTP-gate node must return an ``annotations``
    field listing the labels for that node. Nodes with no labels
    must NOT carry an empty ``annotations`` field (tight JSON)."""
    from evariste.mcp.context import Context
    from evariste.mcp.tools.search import tool_get_node
    from evariste.graph.model import set_active_graph, reset_active_graph

    g = Graph()
    _add_node(g, id="ep", label="ep", kind="endpoint",
              route="GET /x", file="a.py", line=1)
    _add_node(g, id="plain", label="plain", kind="function",
              file="a.py", line=50)

    idx = index_by_node(derive_annotations(g))
    g_tok = set_active_graph(g)
    a_tok = set_active_annotations(idx)
    try:
        ctx = Context(source_path=None, server_url=None, auth_token=None)
        ep_out = tool_get_node({"id": "ep"}, ctx)
        plain_out = tool_get_node({"id": "plain"}, ctx)
    finally:
        reset_active_annotations(a_tok)
        reset_active_graph(g_tok)

    ep_labels = {row["label"] for row in ep_out.get("annotations") or []}
    assert "http_gate" in ep_labels
    assert "route_get" in ep_labels
    # Untagged node: no "annotations" key at all.
    assert "annotations" not in plain_out


# --------------------------------------------------------------------------- #
# Store persistence (Phase 2)                                                 #
# --------------------------------------------------------------------------- #


@pytest.fixture
def store(tmp_path):
    """Throwaway Store on a per-test SQLite file. Same shape as the
    fixture in :mod:`tests.test_server_store` — duplicated rather
    than imported so this file can run standalone."""
    from evariste.repositories import Store
    s = Store(tmp_path / "tenants.db")
    yield s
    s.close()


@pytest.fixture
def seeded_store(store):
    """Store with one tenant + one graph snapshot in place — needed
    because the ``node_annotations`` FK cascades on both tenant and
    snapshot, so an annotation insert refuses without both rows."""
    tenant, _raw = store.tenants.create()
    g = Graph()
    _add_node(g, id="app.h", label="h", kind="endpoint",
              route="GET /", file="app.py", line=1)
    store.snapshots.put(tenant.id, "v1", g.to_dict())
    return store, tenant


def test_store_migration_creates_node_annotations(store) -> None:
    cols = {c["name"] for c in inspect(store.db.engine).get_columns("node_annotations")}
    assert cols == {'tenant_id', 'snapshot_ver', 'node_id', 'label', 'confidence', 'source', 'notes', 'created_at'}


def test_put_get_annotations_roundtrip(seeded_store) -> None:
    """Persist a few annotations, read them back, assert equality."""
    store, tenant = seeded_store
    anns = [
        Annotation(node_id="app.h", label="http_gate"),
        Annotation(node_id="app.h", label="external_io",
                   confidence=0.8, source="detector"),
        Annotation(node_id="app.h", label="checked",
                   source="agent", notes="reviewed 2026-05-01"),
    ]
    n = store.annotations.put(tenant.id, "v1", anns)
    assert n == 3

    loaded = store.annotations.list(tenant.id, "v1")
    # Sort-by-(node, label, source) per docstring.
    assert [(a.node_id, a.label, a.source, a.notes) for a in loaded] == [
        ("app.h", "checked", "agent", "reviewed 2026-05-01"),
        ("app.h", "external_io", "detector", None),
        ("app.h", "http_gate", "detector", None),
    ]


def test_put_annotations_is_idempotent(seeded_store) -> None:
    """Re-inserting the same row is a no-op: same primary-key, same
    values — the only thing that ticks is ``created_at`` (acceptable;
    see the put_annotations docstring). Critical for the ingestion
    hook, which fires on every snapshot upload."""
    store, tenant = seeded_store
    anns = [Annotation(node_id="app.h", label="http_gate")]
    store.annotations.put(tenant.id, "v1", anns)
    store.annotations.put(tenant.id, "v1", anns)
    loaded = store.annotations.list(tenant.id, "v1")
    assert len(loaded) == 1


def test_put_empty_annotations_is_noop(seeded_store) -> None:
    """No rows, no lock acquisition, no transaction — and 0 returned."""
    store, tenant = seeded_store
    assert store.annotations.put(tenant.id, "v1", []) == 0


def test_delete_annotation_requires_source_match(seeded_store) -> None:
    """An agent calling ``forget`` (source='agent') must NOT remove a
    detector-emitted row of the same (node, label). Different source
    = different row in the composite PK; the DELETE just doesn't
    match. Important for trust: agents can't censor detector output."""
    store, tenant = seeded_store
    store.annotations.put(tenant.id, "v1", [
        Annotation(node_id="app.h", label="http_gate"),  # detector
        Annotation(node_id="app.h", label="http_gate",
                   source="agent", notes="agent's take"),
    ])
    removed = store.annotations.delete(
        tenant.id, "v1", "app.h", "http_gate", "agent",
    )
    assert removed is True
    # Detector row survives.
    remaining = store.annotations.list(tenant.id, "v1")
    assert len(remaining) == 1
    assert remaining[0].source == "detector"


def test_delete_annotation_no_match_returns_false(seeded_store) -> None:
    """Deleting something that doesn't exist returns False (not raises).
    Callers ``ok=False`` on this cleanly."""
    store, tenant = seeded_store
    removed = store.annotations.delete(
        tenant.id, "v1", "app.h", "nonexistent", "agent",
    )
    assert removed is False


def test_annotation_counts(seeded_store) -> None:
    """Histogram-by-label for the ``brief`` tool. Sorted by label."""
    store, tenant = seeded_store
    store.annotations.put(tenant.id, "v1", [
        Annotation(node_id="app.h", label="http_gate"),
        Annotation(node_id="app.h", label="checked", source="agent"),
        Annotation(node_id="app.x", label="http_gate"),
    ])
    counts = store.annotations.counts(tenant.id, "v1")
    assert counts == {"checked": 1, "http_gate": 2}


def test_annotations_cascade_on_snapshot_delete(seeded_store) -> None:
    """When a snapshot is deleted, its annotations must vanish too —
    keeping the table from growing unbounded after re-scans. The FK
    cascade is the mechanism; this test asserts it's wired."""
    store, tenant = seeded_store
    store.annotations.put(tenant.id, "v1", [
        Annotation(node_id="app.h", label="http_gate"),
    ])
    assert store.snapshots.delete(tenant.id, "v1") is True
    assert store.annotations.list(tenant.id, "v1") == []


# --------------------------------------------------------------------------- #
# Edge annotations                                                            #
# --------------------------------------------------------------------------- #


def test_store_migration_creates_edge_annotations(store) -> None:
    cols = {c["name"] for c in inspect(store.db.engine).get_columns("edge_annotations")}
    assert cols == {'tenant_id', 'snapshot_ver', 'source_id', 'target_id', 'edge_kind', 'label', 'confidence', 'source', 'notes', 'created_at'}


def test_put_get_edge_annotations_roundtrip(seeded_store) -> None:
    """Persist a handful of edge annotations, read them back, assert
    equality and sort order (source_id, target_id, edge_kind, label,
    source)."""
    store, tenant = seeded_store
    anns = [
        EdgeAnnotation(
            source_id="app.h", target_id="app.db.q",
            edge_kind="call", label="hot_path",
        ),
        EdgeAnnotation(
            source_id="app.h", target_id="app.db.q",
            edge_kind="call", label="deprecated",
            source="agent", notes="to remove in Q2",
        ),
        EdgeAnnotation(
            source_id="app.h", target_id="app.cache.get",
            edge_kind="reads", label="hot_path",
            confidence=0.9,
        ),
    ]
    n = store.annotations.put_edges(tenant.id, "v1", anns)
    assert n == 3

    loaded = store.annotations.list_edges(tenant.id, "v1")
    assert [
        (a.source_id, a.target_id, a.edge_kind, a.label, a.source, a.notes)
        for a in loaded
    ] == [
        ("app.h", "app.cache.get", "reads", "hot_path", "detector", None),
        ("app.h", "app.db.q", "call", "deprecated", "agent", "to remove in Q2"),
        ("app.h", "app.db.q", "call", "hot_path", "detector", None),
    ]


def test_put_edge_annotations_is_idempotent(seeded_store) -> None:
    """Same PK twice collapses to one row — matches the semantics of
    ``put_annotations``. Important if the ingestion hook ever
    derives detector edge annotations."""
    store, tenant = seeded_store
    anns = [EdgeAnnotation(
        source_id="app.h", target_id="app.db.q",
        edge_kind="call", label="hot_path",
    )]
    store.annotations.put_edges(tenant.id, "v1", anns)
    store.annotations.put_edges(tenant.id, "v1", anns)
    assert len(store.annotations.list_edges(tenant.id, "v1")) == 1


def test_put_edge_annotations_empty_is_noop(seeded_store) -> None:
    """Zero rows → zero cost (no lock, no transaction)."""
    store, tenant = seeded_store
    assert store.annotations.put_edges(tenant.id, "v1", []) == 0


def test_delete_edge_annotation_source_isolation(seeded_store) -> None:
    """An agent retracting its own edge label must not touch a
    detector-emitted row of the same (source, target, kind, label).
    Different ``source`` = different PK = no match."""
    store, tenant = seeded_store
    store.annotations.put_edges(tenant.id, "v1", [
        EdgeAnnotation(
            source_id="app.h", target_id="app.db.q",
            edge_kind="call", label="hot_path",
        ),  # detector
        EdgeAnnotation(
            source_id="app.h", target_id="app.db.q",
            edge_kind="call", label="hot_path",
            source="agent", notes="agent's reading",
        ),
    ])
    removed = store.annotations.delete_edge(
        tenant.id, "v1",
        "app.h", "app.db.q", "call", "hot_path", "agent",
    )
    assert removed is True
    remaining = store.annotations.list_edges(tenant.id, "v1")
    assert len(remaining) == 1
    assert remaining[0].source == "detector"


def test_edge_annotation_counts(seeded_store) -> None:
    """Histogram-by-label for the ``brief`` tool. Sorted by label."""
    store, tenant = seeded_store
    store.annotations.put_edges(tenant.id, "v1", [
        EdgeAnnotation(source_id="a", target_id="b",
                       edge_kind="call", label="hot_path"),
        EdgeAnnotation(source_id="c", target_id="d",
                       edge_kind="call", label="hot_path"),
        EdgeAnnotation(source_id="e", target_id="f",
                       edge_kind="reads", label="checked",
                       source="agent"),
    ])
    counts = store.annotations.edge_counts(tenant.id, "v1")
    assert counts == {"checked": 1, "hot_path": 2}


def test_edge_annotations_cascade_on_snapshot_delete(seeded_store) -> None:
    """Snapshot delete must cascade through the FK, same as node
    annotations — otherwise the table grows unbounded on rescans."""
    store, tenant = seeded_store
    store.annotations.put_edges(tenant.id, "v1", [
        EdgeAnnotation(source_id="app.h", target_id="app.db.q",
                       edge_kind="call", label="hot_path"),
    ])
    assert store.snapshots.delete(tenant.id, "v1") is True
    assert store.annotations.list_edges(tenant.id, "v1") == []


def test_known_edge_kinds_covers_scanner_vocabulary() -> None:
    """The validation vocabulary must stay in sync with
    :attr:`Edge.kind` strings emitted by the scanner. If this test
    fails, either the scanner grew a new edge kind (add it to
    ``KNOWN_EDGE_KINDS``) or an existing kind was renamed (migrate
    stored rows)."""
    assert KNOWN_EDGE_KINDS == frozenset({
        "call", "contains", "reads", "writes", "calls_http",
    })


def test_index_edge_annotations_by_endpoint() -> None:
    """Builds the ``(source, target, kind) -> [EdgeAnnotation]`` map
    callers use for O(1) per-edge lookup."""
    anns = [
        EdgeAnnotation(source_id="a", target_id="b",
                       edge_kind="call", label="x"),
        EdgeAnnotation(source_id="a", target_id="b",
                       edge_kind="call", label="y"),
        EdgeAnnotation(source_id="a", target_id="c",
                       edge_kind="reads", label="x"),
    ]
    idx = index_edge_annotations_by_endpoint(anns)
    assert set(idx.keys()) == {
        ("a", "b", "call"),
        ("a", "c", "reads"),
    }
    assert len(idx[("a", "b", "call")]) == 2
    assert len(idx[("a", "c", "reads")]) == 1


# --------------------------------------------------------------------------- #
# Ingestion hook                                                              #
# --------------------------------------------------------------------------- #


def test_post_scan_seeds_detector_annotations(tmp_path) -> None:
    """A successful POST /v1/scan must auto-derive detector
    annotations from the uploaded graph and persist them, so the
    next WS handshake can serve them without recomputation."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from evariste.services.graph_cache import GraphCache
    from evariste.api.routers.ingestion import make_router
    from evariste.repositories import Store

    store = Store(tmp_path / "t.db")
    cache = GraphCache(max_entries=4)
    tenant, raw_key = store.tenants.create()

    app = FastAPI()
    app.include_router(make_router(store=store, cache=cache))
    client = TestClient(app)

    # Minimal payload — one endpoint node so http_gate fires.
    payload = {
        "nodes": [
            {"id": "app.h", "label": "h", "kind": "endpoint",
             "route": "GET /", "file": "a.py", "line": 1},
        ],
        "edges": [],
    }

    r = client.post(
        "/v1/scan",
        json=payload,
        headers={"Authorization": f"Bearer {raw_key}"},
    )
    assert r.status_code == 201, r.text
    version = r.json()["version"]

    # The hook should have seeded one http_gate annotation.
    persisted = store.annotations.list(tenant.id, version)
    labels = [(a.node_id, a.label, a.source) for a in persisted]
    assert ("app.h", "http_gate", "detector") in labels


# --------------------------------------------------------------------------- #
# MCP write tools (annotate / forget)                                         #
# --------------------------------------------------------------------------- #


def test_annotate_tool_persists_via_writer() -> None:
    """The ``annotate`` handler must call ``ctx.annotation_writer``
    with the resolved (tenant, version, Annotation) triple and the
    new row must show up in the in-memory contextvar index so a
    subsequent ``inspect`` in the same session sees it without a
    reconnect."""
    from evariste.mcp.context import Context
    from evariste.mcp.tools.annotations import tool_annotate
    from evariste.mcp.tools.search import tool_get_node
    from evariste.graph.model import set_active_graph, reset_active_graph

    g = Graph()
    _add_node(g, id="app.h", label="h", kind="function",
              file="a.py", line=1)

    written = []

    def _writer(tenant_id, version, ann):
        written.append((tenant_id, version, ann))

    g_tok = set_active_graph(g)
    a_tok = set_active_annotations({})
    try:
        ctx = Context(
            source_path=None, server_url=None, auth_token=None,
            tenant_id="tnt_x", snapshot_version="v1",
            annotation_writer=_writer,
        )
        out = tool_annotate({
            "id": "app.h", "label": "checked",
            "notes": "tested 2026-05-13",
        }, ctx)
        # Writer was called once with the right shape.
        assert len(written) == 1
        tid, ver, ann = written[0]
        assert tid == "tnt_x"
        assert ver == "v1"
        assert ann.node_id == "app.h"
        assert ann.label == "checked"
        assert ann.source == "agent"
        assert ann.notes == "tested 2026-05-13"
        # Response shape carries the annotation back to the agent.
        assert out["ok"] is True
        # In-memory mirror: subsequent inspect sees the new row.
        inspected = tool_get_node({"id": "app.h"}, ctx)
        assert inspected.get("annotations") == [ann.to_dict()]
    finally:
        reset_active_annotations(a_tok)
        reset_active_graph(g_tok)


def test_annotate_rejects_invalid_label() -> None:
    """Label must match the canonical regex. ``UPPERCASE``, spaces,
    and leading digits all fail loudly so the agent doesn't poison
    the namespace with one-off variants."""
    from evariste.mcp.context import Context
    from evariste.mcp.tools.annotations import tool_annotate
    from evariste.graph.model import set_active_graph, reset_active_graph

    g = Graph()
    _add_node(g, id="app.h", label="h", kind="function",
              file="a.py", line=1)
    g_tok = set_active_graph(g)
    try:
        ctx = Context(
            tenant_id="t", snapshot_version="v",
            annotation_writer=lambda *a, **kw: None,
        )
        for bad in ("Checked", "has space", "9digits", "UPPER", ""):
            with pytest.raises(ValueError):
                tool_annotate({"id": "app.h", "label": bad}, ctx)
    finally:
        reset_active_graph(g_tok)


def test_annotate_rejects_oversized_notes() -> None:
    from evariste.mcp.context import Context
    from evariste.mcp.tools.annotations import tool_annotate
    from evariste.graph.model import set_active_graph, reset_active_graph

    g = Graph()
    _add_node(g, id="app.h", label="h", kind="function",
              file="a.py", line=1)
    g_tok = set_active_graph(g)
    try:
        ctx = Context(
            tenant_id="t", snapshot_version="v",
            annotation_writer=lambda *a, **kw: None,
        )
        with pytest.raises(ValueError, match="notes too long"):
            tool_annotate({
                "id": "app.h", "label": "tag", "notes": "x" * 1025,
            }, ctx)
    finally:
        reset_active_graph(g_tok)


def test_annotate_refuses_without_writer_configured() -> None:
    """Single-tenant / dev deployments leave ``annotation_writer=None``.
    The tool must reject with a clear error rather than silently
    losing the write."""
    from evariste.mcp.context import Context
    from evariste.mcp.tools.annotations import tool_annotate

    ctx = Context(tenant_id="t", snapshot_version="v")
    with pytest.raises(ValueError, match="not configured"):
        tool_annotate({"id": "x", "label": "y"}, ctx)


def test_annotate_refuses_without_active_snapshot() -> None:
    """A connection without a snapshot version bound can't write —
    we wouldn't know what version the agent is annotating against."""
    from evariste.mcp.context import Context
    from evariste.mcp.tools.annotations import tool_annotate
    from evariste.graph.model import set_active_graph, reset_active_graph

    g = Graph()
    _add_node(g, id="x", label="x", kind="function",
              file="a.py", line=1)
    g_tok = set_active_graph(g)
    try:
        ctx = Context(
            tenant_id="t",  # version intentionally None
            annotation_writer=lambda *a, **kw: None,
        )
        with pytest.raises(ValueError, match="no active snapshot"):
            tool_annotate({"id": "x", "label": "y"}, ctx)
    finally:
        reset_active_graph(g_tok)


def test_forget_removes_agent_annotation_in_memory_and_via_deleter() -> None:
    """The forget tool removes the matching agent annotation from
    both the in-memory contextvar AND the persistent store."""
    from evariste.mcp.context import Context
    from evariste.mcp.tools.annotations import tool_forget
    from evariste.graph.model import set_active_graph, reset_active_graph

    g = Graph()
    _add_node(g, id="app.h", label="h", kind="function",
              file="a.py", line=1)
    seeded = {"app.h": [
        Annotation(node_id="app.h", label="checked", source="agent"),
        # Detector entry must NOT be touched.
        Annotation(node_id="app.h", label="http_gate", source="detector"),
    ]}

    deletes = []

    def _deleter(tid, ver, node, lbl, src):
        deletes.append((tid, ver, node, lbl, src))
        return True

    g_tok = set_active_graph(g)
    a_tok = set_active_annotations(seeded)
    try:
        ctx = Context(
            tenant_id="t", snapshot_version="v",
            annotation_deleter=_deleter,
        )
        out = tool_forget({"id": "app.h", "label": "checked"}, ctx)
        assert out["ok"] is True
        assert out["removed"] is True
        # Deleter saw the right key — note source forced to "agent".
        assert deletes == [("t", "v", "app.h", "checked", "agent")]
        # Detector row survives the in-memory mirror.
        remaining = seeded["app.h"]
        assert [a.label for a in remaining] == ["http_gate"]
    finally:
        reset_active_annotations(a_tok)
        reset_active_graph(g_tok)
