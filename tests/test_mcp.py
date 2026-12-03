"""Tests for the MCP (Model Context Protocol) server.

We unit-test at the dispatcher level — constructing requests as dicts
and asserting on the response dicts — rather than spawning a real
subprocess. The transport (stdio) is a thin line-oriented wrapper and
testing it would just be testing ``readline()``. The business logic is
in :func:`dispatch` and the tool handlers.

One "end-to-end" smoke test at the bottom does spawn a subprocess via
``python -m`` so we catch any import-time regression in the CLI wiring.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict

import pytest

from evariste.runtime import tracer as runtime
from evariste.scanner import engine as static
from evariste.mcp.constants import PROTOCOL_VERSION, SERVER_NAME
from evariste.mcp.context import Context
from evariste.mcp.dispatch import dispatch
from evariste.mcp.registry import TOOLS


@pytest.fixture(autouse=True)
def _reset_graph():
    """Each test gets a clean graph so results are deterministic.

    We also clear the per-request annotation contextvars.  Those
    use a shared mutable ``{}`` as their default — meaning any
    tool that mirrors a write (``_tool_annotate``'s node-mode and
    edge-mode mirrors) populates the DEFAULT dict when the ctx
    isn't bound, and that leaks across subsequent tests.  Clearing
    the dict in place preserves the ContextVar's identity (don't
    want to rebind) while scrubbing stale entries.
    """
    static.GRAPH.nodes.clear()
    static.GRAPH.edges.clear()
    static.GRAPH._edges_by_key.clear()
    static.current_annotations().clear()
    static.current_edge_annotations().clear()
    runtime._history.clear()
    runtime._runs.clear()
    yield
    static.GRAPH.nodes.clear()
    static.GRAPH.edges.clear()
    static.GRAPH._edges_by_key.clear()
    static.current_annotations().clear()
    static.current_edge_annotations().clear()
    runtime._history.clear()
    runtime._runs.clear()


def _toy_project(tmp_path: Path) -> Path:
    """A minimal project used across most tests."""
    pkg = tmp_path / "toy"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "mod.py").write_text(textwrap.dedent("""
        def validate(token):
            return bool(token)

        def fetch_user(uid):
            return {"id": uid}

        def handle(token, uid):
            if validate(token):
                return fetch_user(uid)
            return None

        def orphan():
            return 42
    """).strip())
    return tmp_path


def _call(method: str, **params: Any) -> Dict[str, Any]:
    """Build a JSON-RPC 2.0 request with an incrementing id."""
    req: Dict[str, Any] = {"jsonrpc": "2.0", "id": _next_id(), "method": method}
    if params:
        req["params"] = params
    return req


_id_counter = {"n": 0}


def _next_id() -> int:
    _id_counter["n"] += 1
    return _id_counter["n"]


def _tool(name: str, **args: Any) -> Dict[str, Any]:
    return _call("tools/call", name=name, arguments=args)


def _extract(resp: Dict[str, Any]) -> Dict[str, Any]:
    """Pull the structured payload out of a successful tool response."""
    assert "result" in resp, f"expected result, got {resp}"
    assert resp["result"].get("isError") is False, resp
    return resp["result"]["structuredContent"]


# --------------------------------------------------------------------------- #
# Protocol basics                                                             #
# --------------------------------------------------------------------------- #


def test_initialize_returns_server_info() -> None:
    ctx = Context()
    resp = dispatch(_call("initialize", protocolVersion="2024-11-05",
                          capabilities={}), ctx)
    assert resp is not None
    assert resp["jsonrpc"] == "2.0"
    result = resp["result"]
    assert result["protocolVersion"] == PROTOCOL_VERSION
    assert result["serverInfo"]["name"] == SERVER_NAME
    assert "tools" in result["capabilities"]


def test_initialized_notification_returns_none() -> None:
    # Notifications have no id and expect no response.
    ctx = Context()
    resp = dispatch({"jsonrpc": "2.0", "method": "notifications/initialized"},
                    ctx)
    assert resp is None


def test_unknown_method_returns_method_not_found() -> None:
    ctx = Context()
    resp = dispatch(_call("this/does/not/exist"), ctx)
    assert resp is not None
    assert "error" in resp
    assert resp["error"]["code"] == -32601


def test_tools_list_matches_registry() -> None:
    ctx = Context()
    resp = dispatch(_call("tools/list"), ctx)
    assert resp is not None
    names = {t["name"] for t in resp["result"]["tools"]}
    # Public vocabulary uses opaque mode names — the rename is part of
    # the product surface, so it's pinned by this assertion. Touching
    # the wire vocab without updating this list is an intentional act.
    #
    # Oct 2026 cleanup round 2: ``survey`` + ``links`` moved to
    # ``_INTERNAL_TOOLS`` (still resolvable through the 13 legacy
    # aliases in ``_LEGACY_TOOL_REMAP``, but no longer advertised).
    # ``forget`` was folded into ``annotate(delete=true)`` earlier.
    # The menu: the coding tools only. Everything else answers
    # tools/call but is not advertised (EVARISTE_TOOLS=all lists it).
    assert {"recall", "seek", "inspect", "trace", "excerpt", "contracts",
            "anticipate", "annotate", "flag"}.issubset(names)
    assert not {"brief", "streams", "links", "audit"} & names
    listed = [t["name"] for t in resp["result"]["tools"]]
    assert listed[0] == "recall", "GPS must lead tools/list"
    assert "forget" not in names, "forget should be folded into annotate"
    assert "survey" not in names, "survey is internal — use brief"
    # Old internal names must NOT be advertised — the whole point of
    # the rename is that ``tools/list`` stops leaking implementation.
    assert "callers" not in names
    assert "project_skeleton" not in names
    # Every tool has a non-empty description and a proper schema.
    for t in resp["result"]["tools"]:
        assert t["description"]
        assert t["inputSchema"]["type"] == "object"


def test_legacy_tool_names_still_callable_via_alias() -> None:
    """Old names route through ``_TOOL_ALIASES`` in ``tools/call``.

    This is the back-compat half of the rename: callers that hard-code
    the old vocabulary (older agents, our own integration tests) keep
    working until they migrate. The public schema is already the new
    one (see ``test_tools_list_matches_registry``).
    """
    ctx = Context()
    resp = dispatch(_tool("about"), ctx)
    assert resp is not None
    assert "result" in resp, resp
    assert resp["result"].get("isError") is not True


def test_tools_list_length_equals_registry(monkeypatch) -> None:
    from evariste.mcp.registry import listed_tools

    resp = dispatch(_call("tools/list"), Context())
    assert len(resp["result"]["tools"]) == len(listed_tools()) < len(TOOLS)
    monkeypatch.setenv("EVARISTE_TOOLS", "all")
    resp = dispatch(_call("tools/list"), Context())
    assert len(resp["result"]["tools"]) == len(TOOLS)


# --------------------------------------------------------------------------- #
# Tool handlers — static graph                                                #
# --------------------------------------------------------------------------- #


def test_about_reports_counts(tmp_path: Path) -> None:
    static.scan(_toy_project(tmp_path))
    ctx = Context(source_path=str(tmp_path))
    payload = _extract(dispatch(_tool("about"), ctx))
    assert payload["server"] == SERVER_NAME
    assert payload["nodes"]["total"] > 0
    assert payload["runtime_available"] is False   # no --server URL
    assert payload["gps"]["move"] == "recall"
    assert "Do not grep" in payload["gps"]["rule"] or "before Grep" in payload["gps"]["rule"]


def test_recall_is_the_gps(tmp_path: Path) -> None:
    """One compact map, not a file dump. verified stamps float to the top."""
    from evariste.graph.annotations import index_by_node
    from evariste.agent.recall import stamp_verified
    from evariste.scanner.engine import reset_active_annotations, set_active_annotations
    static.scan(_toy_project(tmp_path))
    stamps = stamp_verified(
        ["toy.mod.validate"], notes="pytest -q", graph=static.GRAPH,
    )
    tok = set_active_annotations(index_by_node(stamps))
    try:
        payload = _extract(dispatch(
            _tool("recall", query="validate token auth"), Context(),
        ))
    finally:
        reset_active_annotations(tok)
    assert payload["gps"] is True
    card = payload["change_map"]
    first = next(line for line in card.splitlines() if line.startswith("- "))
    assert "verified" in first and "id=toy.mod.validate" in first
    assert "last verify: pytest -q" in card
    raw = json.dumps(payload)
    assert len(raw) < 4000, "GPS payload must stay cheaper than a grep dump"


def test_search_symbols_finds_by_substring(tmp_path: Path) -> None:
    static.scan(_toy_project(tmp_path))
    payload = _extract(dispatch(_tool("search_symbols", query="validate"),
                                Context()))
    ids = {r["id"] for r in payload["results"]}
    assert "toy.mod.validate" in ids


def test_search_symbols_requires_query() -> None:
    resp = dispatch(_tool("search_symbols"), Context())
    # Missing required arg → isError surface, not protocol error.
    assert resp["result"]["isError"] is True


# --------------------------------------------------------------------------- #
# Seek (fuzzy) — multi-token / camelCase / annotation-aware                   #
# --------------------------------------------------------------------------- #


def test_seek_returns_query_tokens_in_payload(tmp_path: Path) -> None:
    """The new payload exposes the tokenization the search ran with —
    helpful for the agent to see *why* something didn't match."""
    static.scan(_toy_project(tmp_path))
    payload = _extract(dispatch(_tool("seek", query="validate"), Context()))
    assert "tokens" in payload
    assert payload["tokens"] == ["validate"]


def test_seek_splits_camel_case_in_query_and_target(tmp_path: Path) -> None:
    """Identifier-style queries decompose at camelCase boundaries on
    *both* sides, so ``getUserById`` finds ``get_user_by_id`` (and
    ``configurable_window_length`` finds ``configurableWindowLength``).
    This is the core fix for the user's bug report."""
    pkg = tmp_path / "tk"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "lib.py").write_text(textwrap.dedent("""
        def configurable_window_length(n):
            return n

        def htf_compute(n):
            return n
    """).strip())
    static.scan(tmp_path)
    payload = _extract(dispatch(
        _tool("seek", query="configurable window length"), Context()))
    ids = {r["id"] for r in payload["results"]}
    assert "tk.lib.configurable_window_length" in ids
    # All three query tokens hit the id → score should reflect that.
    top = payload["results"][0]
    assert top["id"] == "tk.lib.configurable_window_length"
    assert top["score"] >= 3 * 3  # at least 3 hits in id field, weight 3


def test_seek_ranks_label_hits_above_docstring_hits(tmp_path: Path) -> None:
    """When the query word lands in the *name* of one node and only in
    the *docstring* of another, the named-match wins. Agents care about
    "what's the symbol called" more than "what symbol's docs mention
    this word"."""
    pkg = tmp_path / "scoring"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "m.py").write_text(textwrap.dedent('''
        def validator():
            """The real validator function."""
            return True

        def helper():
            """This calls the validator under the hood."""
            return True
    ''').strip())
    static.scan(tmp_path)
    payload = _extract(dispatch(_tool("seek", query="validator"), Context()))
    assert payload["results"], payload
    # Top hit is the function literally *named* validator.
    assert payload["results"][0]["id"] == "scoring.m.validator"


def test_seek_finds_by_petit_poucet_annotation_label(tmp_path: Path) -> None:
    """The original bug: ``seek`` only matched id/label, ignoring
    petit-poucet annotations entirely. After the fix, an agent can
    search by a label like ``http_gate`` and find every node a
    detector tagged that way — directly answering "where do we
    accept HTTP traffic?" without the agent having to learn the
    detector's vocabulary first."""
    pkg = tmp_path / "ann_search"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "m.py").write_text(textwrap.dedent("""
        def something_obscure_v3():
            return 1
    """).strip())
    static.scan(tmp_path)

    # Bind an annotation index for the duration of this test (mirrors
    # what the gateway does per snapshot). ``something_obscure_v3``
    # has nothing in its name to suggest "validator" — only the
    # annotation label does.
    from evariste.graph.annotations import Annotation
    from evariste.scanner.engine import set_active_annotations, reset_active_annotations
    idx = {
        "ann_search.m.something_obscure_v3": [
            Annotation(
                node_id="ann_search.m.something_obscure_v3",
                label="validator",
                source="agent",
                notes="hand-tagged: this is the input validator",
            )
        ]
    }
    tok = set_active_annotations(idx)
    try:
        payload = _extract(dispatch(_tool("seek", query="validator"), Context()))
        ids = {r["id"] for r in payload["results"]}
        assert "ann_search.m.something_obscure_v3" in ids
    finally:
        reset_active_annotations(tok)


def test_seek_finds_by_annotation_notes_prose(tmp_path: Path) -> None:
    """Free-form annotation notes are searchable too, with lower
    weight than the label so they don't drown out exact name matches."""
    pkg = tmp_path / "nt"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "m.py").write_text("def f(): return 1")
    static.scan(tmp_path)

    from evariste.graph.annotations import Annotation
    from evariste.scanner.engine import set_active_annotations, reset_active_annotations
    idx = {
        "nt.m.f": [Annotation(
            node_id="nt.m.f", label="hot_path", source="agent",
            notes="HTF window length is the configurable rolling buffer here",
        )]
    }
    tok = set_active_annotations(idx)
    try:
        payload = _extract(dispatch(
            _tool("seek", query="htf window configurable"), Context()))
        ids = {r["id"] for r in payload["results"]}
        assert "nt.m.f" in ids
    finally:
        reset_active_annotations(tok)


def test_seek_multi_token_natural_query_returns_results(tmp_path: Path) -> None:
    """The exact bug: ``seek("htf window length flexibility configurable")``
    used to return ``count=0`` because no node id contains that whole
    string. Now any node where ≥ 1 of those words appears in any
    field (id / label / docstring / annotation) shows up."""
    pkg = tmp_path / "pt"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "m.py").write_text(textwrap.dedent('''
        def htf_window_length(n):
            """The configurable window length used by HTF analysis."""
            return n

        def unrelated():
            return 0
    ''').strip())
    static.scan(tmp_path)
    payload = _extract(dispatch(
        _tool("seek", query="htf window length flexibility configurable"),
        Context()))
    ids = {r["id"] for r in payload["results"]}
    assert "pt.m.htf_window_length" in ids
    # Score should reflect *multiple* tokens hitting (htf, window, length
    # all in the id; configurable in the docstring) so it's a strong
    # match, not just one accidental hit.
    top = next(r for r in payload["results"] if r["id"] == "pt.m.htf_window_length")
    assert top["score"] >= 6


def test_seek_kind_filter_still_works(tmp_path: Path) -> None:
    """Backwards compat: kind=function restricts to function nodes.
    Important because the old seek already supported it and existing
    callers depend on it."""
    static.scan(_toy_project(tmp_path))
    payload = _extract(dispatch(
        _tool("seek", query="toy", kind="module"), Context()))
    kinds = {r["kind"] for r in payload["results"]}
    assert kinds <= {"module"}


def test_seek_short_prefix_query_matches_longer_token(tmp_path: Path) -> None:
    """Old substring behavior: ``"comp"`` should still match
    ``compute`` so users who type partial words don't get stranded.
    The token prefix rule preserves this for tokens of length ≥ 3."""
    pkg = tmp_path / "sh"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "m.py").write_text("def compute(): return 1")
    static.scan(tmp_path)
    payload = _extract(dispatch(_tool("seek", query="comp"), Context()))
    ids = {r["id"] for r in payload["results"]}
    assert "sh.m.compute" in ids


def test_seek_two_letter_query_does_not_explode_match_set(tmp_path: Path) -> None:
    """The prefix rule is gated on length ≥ 3 specifically so common
    short fragments (``in``, ``is``, ``or``) don't match every node
    that *contains* them. Stopwords + the length floor together keep
    the result quality up."""
    pkg = tmp_path / "lng"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "m.py").write_text(textwrap.dedent("""
        def init_setup(): return 1
        def insert_one(): return 2
        def is_valid(): return True
    """).strip())
    static.scan(tmp_path)
    # ``in`` — too short under our floor — would otherwise hit every
    # function above.  We want either zero results (it's a stopword) or
    # at most an exact match. Either way: no flood.
    payload = _extract(dispatch(_tool("seek", query="in"), Context()))
    # ``in`` is a stopword so ``query_tokens`` collapses to the literal
    # ``"in"``; the prefix rule is gated on len>=3 so it doesn't expand
    # — only nodes with token literally ``"in"`` would match.
    assert payload["count"] <= 1


def test_callers_lists_sources_with_line_numbers(tmp_path: Path) -> None:
    static.scan(_toy_project(tmp_path))
    payload = _extract(dispatch(_tool("callers", id="toy.mod.validate"),
                                Context()))
    assert payload["count"] >= 1
    sources = [c["source"] for c in payload["callers"]]
    assert "toy.mod.handle" in sources
    # Each caller entry has at least one call-site line number.
    for c in payload["callers"]:
        assert c["call_lines"], c


def test_callees_lists_targets(tmp_path: Path) -> None:
    static.scan(_toy_project(tmp_path))
    payload = _extract(dispatch(_tool("callees", id="toy.mod.handle"),
                                Context()))
    targets = {c["target"] for c in payload["callees"]}
    assert {"toy.mod.validate", "toy.mod.fetch_user"}.issubset(targets)


def test_neighbors_bfs_returns_bounded_subgraph(tmp_path: Path) -> None:
    static.scan(_toy_project(tmp_path))
    payload = _extract(dispatch(
        _tool("neighbors", id="toy.mod.handle", depth=1, direction="out"),
        Context()))
    ids = {n["id"] for n in payload["nodes"]}
    assert "toy.mod.handle" in ids
    assert "toy.mod.validate" in ids
    # Depth-1 with direction=out must NOT pull in unrelated orphans.
    assert "toy.mod.orphan" not in ids


def test_impact_reverse_reachable(tmp_path: Path) -> None:
    static.scan(_toy_project(tmp_path))
    payload = _extract(dispatch(_tool("impact", id="toy.mod.validate"),
                                Context()))
    caller_ids = {c["id"] for c in payload["callers"]}
    assert "toy.mod.handle" in caller_ids


def test_unknown_id_returns_helpful_hint(tmp_path: Path) -> None:
    static.scan(_toy_project(tmp_path))
    resp = dispatch(_tool("callers", id="toy.mod.VALIDATE"), Context())
    assert resp["result"]["isError"] is True
    txt = resp["result"]["content"][0]["text"]
    assert "unknown node" in txt.lower()
    # Should suggest the actual id via the substring hint.
    assert "toy.mod.validate" in txt


# --------------------------------------------------------------------------- #
# annotate — edge mode                                                        #
# --------------------------------------------------------------------------- #


def _ctx_with_recording_writer(tenant_id: str = "t", version: str = "v1"):
    """Build a :class:`Context` whose ``annotation_writer`` just
    records every call into a list.  Used by the edge-annotate tests
    below to assert the right annotation shape reaches the writer
    without wiring an actual store."""
    recorded: list = []

    def _writer(tid, ver, ann):
        recorded.append((tid, ver, ann))

    ctx = Context(
        tenant_id=tenant_id,
        snapshot_version=version,
        annotation_writer=_writer,
    )
    return ctx, recorded


def test_annotate_edge_mode_writes_edge_annotation(tmp_path: Path) -> None:
    """When ``target`` + ``edge_kind`` are provided, the handler must
    build an :class:`EdgeAnnotation` (not an :class:`Annotation`) and
    hand it to the writer."""
    from evariste.graph.annotations import EdgeAnnotation
    static.scan(_toy_project(tmp_path))
    ctx, recorded = _ctx_with_recording_writer()

    payload = _extract(dispatch(_tool(
        "annotate",
        id="toy.mod.handle",
        target="toy.mod.validate",
        edge_kind="call",
        label="hot_path",
        notes="main auth path",
    ), ctx))

    assert len(recorded) == 1
    _tid, _ver, ann = recorded[0]
    assert isinstance(ann, EdgeAnnotation)
    assert ann.source_id == "toy.mod.handle"
    assert ann.target_id == "toy.mod.validate"
    assert ann.edge_kind == "call"
    assert ann.label == "hot_path"
    assert ann.source == "agent"
    assert ann.notes == "main auth path"
    # Returned payload echoes the stored shape.
    assert payload["annotation"]["source_id"] == "toy.mod.handle"
    assert payload["annotation"]["edge_kind"] == "call"


def test_annotate_node_mode_still_works(tmp_path: Path) -> None:
    """No ``target`` + no ``edge_kind`` → historical path, must still
    produce a plain :class:`Annotation` (not :class:`EdgeAnnotation`).
    Backwards-compat check."""
    from evariste.graph.annotations import Annotation, EdgeAnnotation
    static.scan(_toy_project(tmp_path))
    ctx, recorded = _ctx_with_recording_writer()

    _extract(dispatch(_tool(
        "annotate",
        id="toy.mod.handle",
        label="checked",
    ), ctx))

    assert len(recorded) == 1
    _tid, _ver, ann = recorded[0]
    assert isinstance(ann, Annotation)
    assert not isinstance(ann, EdgeAnnotation)
    assert ann.node_id == "toy.mod.handle"
    assert ann.label == "checked"


def test_annotate_edge_mode_requires_both_target_and_edge_kind(
    tmp_path: Path,
) -> None:
    """Half-specified edge args (one present, one absent) is almost
    always a typo. Refuse rather than silently falling back to a
    node annotation."""
    static.scan(_toy_project(tmp_path))
    ctx, _ = _ctx_with_recording_writer()

    resp = dispatch(_tool(
        "annotate",
        id="toy.mod.handle",
        target="toy.mod.validate",
        # edge_kind missing
        label="hot_path",
    ), ctx)
    assert resp["result"]["isError"] is True
    assert "edge" in resp["result"]["content"][0]["text"].lower()


def test_annotate_edge_mode_rejects_unknown_edge_kind(
    tmp_path: Path,
) -> None:
    """``edge_kind`` must be a scanner-emitted string. Validation
    pulls from :data:`KNOWN_EDGE_KINDS`."""
    static.scan(_toy_project(tmp_path))
    ctx, _ = _ctx_with_recording_writer()

    resp = dispatch(_tool(
        "annotate",
        id="toy.mod.handle",
        target="toy.mod.validate",
        edge_kind="totally_made_up",
        label="hot_path",
    ), ctx)
    assert resp["result"]["isError"] is True
    assert "edge_kind" in resp["result"]["content"][0]["text"]


def test_annotate_edge_mode_rejects_unknown_target(tmp_path: Path) -> None:
    """Edge-mode must refuse ghost targets just like it refuses ghost
    sources — ``_ensure_node`` applies to BOTH endpoints."""
    static.scan(_toy_project(tmp_path))
    ctx, _ = _ctx_with_recording_writer()

    resp = dispatch(_tool(
        "annotate",
        id="toy.mod.handle",
        target="toy.mod.NO_SUCH_NODE",
        edge_kind="call",
        label="hot_path",
    ), ctx)
    assert resp["result"]["isError"] is True


# --------------------------------------------------------------------------- #
# Edge annotations surfacing in trace / callers / callees + brief             #
# --------------------------------------------------------------------------- #


def test_annotate_edge_then_callers_sees_annotation(tmp_path: Path) -> None:
    """Full round-trip in one connection: write an edge annotation
    via the ``annotate`` tool, then call ``callers`` on the target
    and assert the annotation surfaces inline per site.

    This is what the ``edge_annot_mirror`` work was about — a user
    annotating an edge during a chat should see the label *in the
    same session* without needing a reconnect to pick up a fresh
    graph bind.
    """
    static.scan(_toy_project(tmp_path))
    ctx, _ = _ctx_with_recording_writer()

    _extract(dispatch(_tool(
        "annotate",
        id="toy.mod.handle",
        target="toy.mod.validate",
        edge_kind="call",
        label="hot_path",
        notes="auth path",
    ), ctx))

    payload = _extract(dispatch(
        _tool("callers", id="toy.mod.validate"), ctx,
    ))
    sites = [s for s in payload["callers"] if s["source"] == "toy.mod.handle"]
    assert len(sites) == 1
    anns = sites[0].get("annotations", [])
    assert len(anns) == 1
    assert anns[0]["label"] == "hot_path"
    assert anns[0]["notes"] == "auth path"
    assert anns[0]["source"] == "agent"


def test_annotate_edge_then_callees_sees_annotation(tmp_path: Path) -> None:
    """Symmetric check from the outgoing direction. ``callees`` on
    the source node must carry the same edge annotation."""
    static.scan(_toy_project(tmp_path))
    ctx, _ = _ctx_with_recording_writer()

    _extract(dispatch(_tool(
        "annotate",
        id="toy.mod.handle",
        target="toy.mod.validate",
        edge_kind="call",
        label="hot_path",
    ), ctx))

    payload = _extract(dispatch(
        _tool("callees", id="toy.mod.handle"), ctx,
    ))
    sites = [s for s in payload["callees"] if s["target"] == "toy.mod.validate"]
    assert len(sites) == 1
    assert [a["label"] for a in sites[0].get("annotations", [])] == ["hot_path"]


def test_annotate_edge_then_trace_sees_annotation(tmp_path: Path) -> None:
    """``trace`` (aka ``find_call_sites`` / ``get_call_sites``)
    attaches edge annotations once per edge — every site line of
    the same (caller, target) edge carries the same list."""
    static.scan(_toy_project(tmp_path))
    ctx, _ = _ctx_with_recording_writer()

    _extract(dispatch(_tool(
        "annotate",
        id="toy.mod.handle",
        target="toy.mod.validate",
        edge_kind="call",
        label="deprecated",
    ), ctx))

    payload = _extract(dispatch(
        _tool("trace", id="toy.mod.validate", include_caller=True), ctx,
    ))
    sites = [s for s in payload["sites"] if s.get("caller") == "toy.mod.handle"]
    assert len(sites) >= 1
    for s in sites:
        assert [a["label"] for a in s.get("annotations", [])] == ["deprecated"]


def test_un_annotated_sites_omit_annotations_field(tmp_path: Path) -> None:
    """Payload shape: an un-annotated edge should NOT carry an empty
    ``annotations: []`` list — the field is only present when
    non-empty. Keeps tokens cheap for the common case."""
    static.scan(_toy_project(tmp_path))
    ctx, _ = _ctx_with_recording_writer()
    # No annotation written.
    payload = _extract(dispatch(
        _tool("callers", id="toy.mod.validate"), ctx,
    ))
    for site in payload["callers"]:
        assert "annotations" not in site


def test_brief_reports_edge_bookmarks_counts(tmp_path: Path) -> None:
    """After writing a couple of edge annotations in-session, the
    ``brief`` / ``about`` histogram must count them under
    ``edge_bookmarks`` separately from node-side ``bookmarks``."""
    static.scan(_toy_project(tmp_path))
    ctx, _ = _ctx_with_recording_writer()

    for target_id in ("toy.mod.validate", "toy.mod.fetch_user"):
        _extract(dispatch(_tool(
            "annotate",
            id="toy.mod.handle", target=target_id,
            edge_kind="call", label="hot_path",
        ), ctx))

    payload = _extract(dispatch(_tool("about"), ctx))
    assert "edge_bookmarks" in payload
    assert payload["edge_bookmarks"]["total"] == 2
    assert payload["edge_bookmarks"]["by_label"] == {"hot_path": 2}
    # Node-side bookmarks remain empty here — the writes were edges.
    assert payload["bookmarks"]["total"] == 0


def test_list_endpoints_finds_fastapi_route(tmp_path: Path) -> None:
    (tmp_path / "api.py").write_text(textwrap.dedent("""
        from fastapi import FastAPI
        app = FastAPI()

        @app.get("/ping")
        def ping():
            return "pong"
    """).strip())
    static.scan(tmp_path)
    payload = _extract(dispatch(_tool("list_endpoints"), Context()))
    assert payload["count"] >= 1
    routes = {e["route"] for e in payload["endpoints"] if e.get("route")}
    assert any("/ping" in r for r in routes)


def test_dead_code_flags_orphan(tmp_path: Path) -> None:
    static.scan(_toy_project(tmp_path))
    payload = _extract(dispatch(_tool("dead_code"), Context()))
    ids = {n["id"] for n in payload["dead"]}
    assert "toy.mod.orphan" in ids


def test_dead_code_skips_nested_functions(tmp_path: Path) -> None:
    """Regression: nested ``def``s used to flood ``dust`` with false
    positives because static analysis can't always see the parent
    closing over them (returned, passed as a callback, invoked via a
    local name we didn't resolve, ...).

    The detector now treats a function whose ``parent`` is itself a
    function as inherently *not* dust: its lifetime is owned by the
    enclosing function, and an unused inner def is found by reading
    the parent — not from this list. Free-standing top-level orphans
    (the actual signal we want to surface) stay in.
    """
    pkg = tmp_path / "nested_toy"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "mod.py").write_text(textwrap.dedent("""
        def lonely_top():
            return 0

        def with_one_nested():
            def _helper():
                return 1
            return _helper()

        def with_deeply_nested():
            def outer():
                def inner():
                    return 2
                return inner()
            return outer()

        def used():
            return 3

        def caller():
            return used()
    """).strip())
    static.scan(pkg.parent)
    payload = _extract(dispatch(_tool("dead_code"), Context()))
    ids = {n["id"] for n in payload["dead"]}

    assert "nested_toy.mod._helper" not in ids, (
        "nested function _helper falsely flagged as dust — its parent "
        "with_one_nested closes over it, so it's never truly orphan"
    )
    assert "nested_toy.mod.with_one_nested._helper" not in ids
    assert "nested_toy.mod.with_deeply_nested.outer.inner" not in ids
    assert "nested_toy.mod.with_deeply_nested.outer" not in ids

    assert "nested_toy.mod.lonely_top" in ids, (
        "top-level orphan should still be flagged"
    )
    assert "nested_toy.mod.used" not in ids


def test_get_source_returns_code_and_signature(tmp_path: Path) -> None:
    static.scan(_toy_project(tmp_path))
    payload = _extract(dispatch(_tool("get_source", id="toy.mod.validate"),
                                Context()))
    assert "def validate" in payload["code"]
    assert payload["signature"]["name"] == "validate"


# --------------------------------------------------------------------------- #
# Tool handlers — runtime                                                     #
# --------------------------------------------------------------------------- #


def test_hot_paths_aggregates_from_local_history() -> None:
    # Seed the in-process event ring with two return events so we can
    # assert on the aggregation logic without depending on --server.
    runtime._history.append(
        {"type": "return", "qname": "pkg.slow", "duration_ms": 100.0})
    runtime._history.append(
        {"type": "return", "qname": "pkg.slow", "duration_ms": 200.0})
    runtime._history.append(
        {"type": "return", "qname": "pkg.fast", "duration_ms": 1.0})

    payload = _extract(dispatch(_tool("hot_paths"), Context()))
    rows = payload["hot_paths"]
    # Sort is by total_ms descending → pkg.slow must come first.
    assert rows[0]["qname"] == "pkg.slow"
    assert rows[0]["count"] == 2
    assert rows[0]["total_ms"] == 300.0
    assert rows[0]["mean_ms"] == 150.0


def test_runtime_tools_without_server_return_local_data() -> None:
    # No --server URL → tools still work, they just read from the
    # in-process runtime module (which is empty in a subprocess MCP
    # scenario but populated here because the test imports runtime).
    payload = _extract(dispatch(_tool("list_runs"), Context()))
    assert payload["count"] == 0
    assert payload["runs"] == []


# --------------------------------------------------------------------------- #
# JSON-RPC hygiene                                                            #
# --------------------------------------------------------------------------- #


def test_malformed_request_rejected_cleanly() -> None:
    resp = dispatch({"not": "a jsonrpc message"}, Context())
    assert resp is not None
    assert "error" in resp
    assert resp["error"]["code"] == -32600


def test_invalid_tool_name_returns_invalid_params() -> None:
    resp = dispatch(_tool("does_not_exist"), Context())
    assert resp is not None
    assert "error" in resp
    assert resp["error"]["code"] == -32602


# --------------------------------------------------------------------------- #
# End-to-end: actually spawn the CLI                                          #
# --------------------------------------------------------------------------- #


def test_cli_stdio_roundtrip(tmp_path: Path) -> None:
    """Spawn ``python -m evariste.cli.main mcp --path ...`` and pump one
    tools/list through it. Catches import-time regressions that unit
    tests miss.
    """
    _toy_project(tmp_path)

    script = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2024-11-05", "capabilities": {}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "about", "arguments": {}}},
    ]
    stdin = "\n".join(json.dumps(r) for r in script) + "\n"

    proc = subprocess.run(
        [sys.executable, "-m", "evariste.cli.main", "mcp", "--path", str(tmp_path)],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    responses = [json.loads(ln) for ln in lines]

    # Three requests, two of which (initialize + tools/list + tools/call)
    # should have produced responses; the notification should NOT.
    ids = [r.get("id") for r in responses]
    assert 1 in ids and 2 in ids and 3 in ids
    # Wire stdio omits structuredContent and renders compact text in content[0].text.
    about = next(r for r in responses if r.get("id") == 3)
    assert about["result"]["isError"] is False
    assert "structuredContent" not in about["result"]
    assert "evariste" in about["result"]["content"][0]["text"]


# --------------------------------------------------------------------------- #
# WebSocket transport                                                         #
# --------------------------------------------------------------------------- #
# The MCP wire format is identical on stdio and WS, so these tests mostly
# guard against breaking the mounting / handshake. They use FastAPI's
# TestClient (an in-process client built on top of httpx + a tiny ASGI
# event-loop bridge), which means no real ports are bound.


def test_register_ws_route_handles_initialize_and_tools_list() -> None:
    """Mount the WS endpoint on a throwaway FastAPI app, then drive the
    initialize → tools/list handshake through it. If this passes, the
    mount path is wired and dispatch() is reachable through the WS
    transport. Anything beyond that is already covered by the
    in-process dispatch tests.
    """
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from evariste.mcp.transports.websocket import register_ws_route

    app = FastAPI()
    register_ws_route(app, path="/mcp/ws")

    client = TestClient(app)
    with client.websocket_connect("/mcp/ws") as ws:
        ws.send_text(json.dumps({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {}},
        }))
        init = json.loads(ws.receive_text())
        assert init["id"] == 1
        assert init["result"]["serverInfo"]["name"] == "evariste"

        # Notifications must not produce a frame on the wire — we
        # send and immediately follow with another request to prove
        # the server didn't enqueue an empty frame for the notif.
        ws.send_text(json.dumps({
            "jsonrpc": "2.0", "method": "notifications/initialized",
        }))
        ws.send_text(json.dumps({
            "jsonrpc": "2.0", "id": 2, "method": "tools/list",
        }))
        listed = json.loads(ws.receive_text())
        # If the notification had produced a frame, we'd be reading
        # IT here (with id=None or missing) instead of the tools/list
        # response — so this assertion is also the notif-suppression
        # check.
        assert listed["id"] == 2
        assert "tools" in listed["result"]
        assert any(t["name"] == "recall" for t in listed["result"]["tools"])


def test_register_ws_route_parse_error_does_not_kill_connection() -> None:
    """A malformed frame should produce a JSON-RPC parse error and the
    connection should stay open for the next valid frame. Stdio has
    the same property — we want the WS transport to match it.
    """
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from evariste.mcp.transports.websocket import register_ws_route

    app = FastAPI()
    register_ws_route(app, path="/mcp/ws")

    client = TestClient(app)
    with client.websocket_connect("/mcp/ws") as ws:
        ws.send_text("{not json")
        err = json.loads(ws.receive_text())
        # -32700 is the JSON-RPC "parse error" code.
        assert err["error"]["code"] == -32700
        # Connection still alive — drive a real call after the error.
        ws.send_text(json.dumps({
            "jsonrpc": "2.0", "id": 1, "method": "ping",
        }))
        ok = json.loads(ws.receive_text())
        assert ok["id"] == 1
        assert ok["result"] == {}


def test_http_mcp_initialize_and_tools_list() -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from evariste.api.mcp_mount import mount_dev_mcp

    app = FastAPI()
    mount_dev_mcp(app, auth_token="secret")
    client = TestClient(app)
    assert client.post("/v1/mcp", json={
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2024-11-05", "capabilities": {}},
    }).status_code == 401
    headers = {"Authorization": "Bearer secret"}
    init = client.post("/v1/mcp", headers=headers, json={
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2024-11-05", "capabilities": {}},
    }).json()
    assert init["result"]["serverInfo"]["name"] == "evariste"
    listed = client.post("/v1/mcp", headers=headers, json={
        "jsonrpc": "2.0", "id": 2, "method": "tools/list",
    }).json()
    assert any(t["name"] == "recall" for t in listed["result"]["tools"])
    silent = client.post("/v1/mcp", headers=headers, json={
        "jsonrpc": "2.0", "method": "notifications/initialized",
    })
    assert silent.status_code == 202


# --------------------------------------------------------------------------- #
# react_hooks tool — wraps static_ts.find_hook_issues for agents              #
# --------------------------------------------------------------------------- #


def test_react_hooks_tool_surfaces_findings(tmp_path: Path) -> None:
    """End-to-end: scan a polyglot project that includes a TS file
    with a missing-deps useEffect, then call the ``react_hooks`` MCP
    tool and confirm the finding surfaces."""
    pytest.importorskip("tree_sitter_typescript")
    (tmp_path / "Comp.tsx").write_text(textwrap.dedent("""
        function Comp() {
          const id = 1;
          useEffect(() => { sendBeacon(id); }, []);
          return null;
        }
    """).strip())
    static.scan(tmp_path)
    payload = _extract(dispatch(_tool("react_hooks"), Context()))
    assert payload["count"] >= 1
    findings = payload["findings"]
    # Either the deps-mismatch (id missing) or missing-deps-array
    # finding should fire — both flag the same root issue.
    flagged = any(
        "id" in f.get("missing", []) or f.get("kind") == "missing-deps-array"
        for f in findings
    )
    assert flagged, f"expected react_hooks to flag id; got {findings!r}"


# --------------------------------------------------------------------------- #
# surface (list_endpoints) — NestJS / JAX-RS coverage                         #
# --------------------------------------------------------------------------- #


def test_surface_includes_nestjs_route(tmp_path: Path) -> None:
    """Scan a TS file with a NestJS controller; ``surface`` should
    include the composed ``GET /users/:id`` route."""
    pytest.importorskip("tree_sitter_typescript")
    (tmp_path / "users.controller.ts").write_text(textwrap.dedent("""
        function Controller(p: string) { return (c: any) => c; }
        function Get(p?: string) { return (c: any, k: string) => {}; }

        @Controller('/users')
        class UsersCtl {
          @Get(':id')
          findOne(id: string) { return id; }
        }
    """).strip())
    static.scan(tmp_path)
    payload = _extract(dispatch(_tool("surface"), Context()))
    routes = {ep["route"] for ep in payload["endpoints"] if ep.get("route")}
    assert "GET /users/:id" in routes


def test_surface_includes_jaxrs_route(tmp_path: Path) -> None:
    """Scan a JAX-RS resource; ``surface`` should compose verb +
    class @Path + method @Path correctly."""
    pytest.importorskip("tree_sitter_java")
    pkg = tmp_path / "com" / "api"
    pkg.mkdir(parents=True)
    (pkg / "Users.java").write_text(textwrap.dedent("""
        package com.api;
        import javax.ws.rs.GET;
        import javax.ws.rs.Path;
        @Path("/users")
        public class Users {
          @GET
          @Path("/{id}")
          public String get(String id) { return id; }
        }
    """).strip())
    static.scan(tmp_path)
    payload = _extract(dispatch(_tool("surface"), Context()))
    routes = {ep["route"] for ep in payload["endpoints"] if ep.get("route")}
    assert "GET /users/{id}" in routes


# --------------------------------------------------------------------------- #
# audit tool — single-file audit through MCP                                  #
# --------------------------------------------------------------------------- #


def test_audit_tool_via_path(tmp_path: Path) -> None:
    """Local-mode call shape: pass ``path`` and let the tool read
    the file off disk.  Verifies the structured payload makes the
    round trip and the verdict block is populated."""
    f = tmp_path / "leaky.py"
    f.write_text(
        "X = 0\n"
        "def inc():\n"
        "    global X\n"
        "    X += 1\n",
        encoding="utf-8",
    )
    payload = _extract(dispatch(_tool("audit", path=str(f)), Context()))
    assert payload["verdict"]["grade"] in {"A", "B", "C", "D", "F"}
    codes = {s["code"] for s in payload["smells"]}
    assert "mutable-global" in codes
    assert payload["language"] == "python"


def test_audit_tool_via_source_string(tmp_path: Path) -> None:
    """Bridge call shape: agent reads the file locally and POSTs
    the bytes via ``source``.  The temp staging happens server-
    side; the report's ``path`` should reflect the user-supplied
    display ``name`` rather than the staging path."""
    src = (
        "_CACHE = None\n"
        "def get():\n"
        "    global _CACHE\n"
        "    if _CACHE is None:\n"
        "        _CACHE = 1\n"
        "    return _CACHE\n"
    )
    payload = _extract(dispatch(
        _tool("audit", source=src, filename="lazy.py"),
        Context(),
    ))
    assert payload["path"] == "lazy.py"
    codes = {s["code"] for s in payload["smells"]}
    # Both the generic mutable-global and the more specific
    # lazy-cache detector should fire here.
    assert {"mutable-global", "lazy-cache"} <= codes


def _tool_error_text(resp: Dict[str, Any]) -> str:
    """Pull the human-readable error text out of an MCP tool error.

    Tool-level failures land in ``result.isError == True`` with the
    diagnostic in ``result.content[0].text``; this helper hides
    that nesting from the assertion sites.
    """
    assert resp["result"]["isError"] is True, f"expected error, got {resp!r}"
    return resp["result"]["content"][0]["text"]


def test_audit_tool_rejects_no_input(tmp_path: Path) -> None:
    """Calling ``audit`` with neither ``path`` nor ``source`` is
    a clear user error — the dispatcher should surface it instead
    of silently returning an empty report."""
    resp = dispatch(_tool("audit"), Context())
    msg = _tool_error_text(resp).lower()
    assert "path" in msg and "source" in msg


def test_audit_tool_path_not_found(tmp_path: Path) -> None:
    """Through the cloud bridge the gateway has no access to the
    user's filesystem — a non-existent path must produce a
    diagnostic that explicitly nudges the agent toward
    ``source``."""
    resp = dispatch(
        _tool("audit", path=str(tmp_path / "does-not-exist.py")),
        Context(),
    )
    msg = _tool_error_text(resp).lower()
    assert "source" in msg


# --------------------------------------------------------------------------- #
# Regression: survey mode=overview on a multi-repo graph                      #
# --------------------------------------------------------------------------- #
# Historical bug: ``_tool_repo_summary`` referenced ``static.strip_repo(...)``
# but ``static`` was never imported as a bare module in ``mcp.py``.  Any
# ``survey`` call with ``mode="overview"`` (the default) hit a NameError the
# moment the graph contained a repo-tagged node — i.e., on every multi-repo
# scan.  These tests populate the graph with repo-prefixed ids and run the
# tool through its real dispatcher path so a reintroduction will trip here
# before it ships.


def test_tool_survey_overview_on_multi_repo_graph_does_not_crash() -> None:
    """A repo-prefixed node (e.g. ``api::my.pkg.mod``) must not raise."""
    static.GRAPH.add_node(static.Node(
        id="api::my.pkg.mod", label="mod", kind="module",
        file="my/pkg/mod.py", line=1, repo="api",
    ))
    static.GRAPH.add_node(static.Node(
        id="api::my.pkg.mod.handler", label="handler", kind="function",
        file="my/pkg/mod.py", line=10, parent="api::my.pkg.mod", repo="api",
    ))
    payload = _extract(dispatch(_tool("survey", mode="overview"), Context()))
    # The function returned a repo-summary payload rather than exploding.
    assert "nodes" in payload or "packages" in payload or "by_kind" in payload


def test_tool_survey_accepts_level_as_mode_synonym() -> None:
    """``level=`` is the natural-language zoom knob; must route like ``mode=``.

    This closes the second half of the historical bug: a caller using
    ``level="overview"`` previously had their arg silently discarded,
    ``mode`` defaulted to ``"overview"``, and the NameError below fired
    — but the error message pointed at ``static.strip_repo`` rather
    than at the mis-named kwarg, which is why the bug lived in the
    deployed MCP for as long as it did.
    """
    static.GRAPH.add_node(static.Node(
        id="pkg.mod", label="mod", kind="module",
        file="pkg/mod.py", line=1,
    ))
    via_mode = _extract(dispatch(_tool("survey", mode="overview"), Context()))
    via_level = _extract(dispatch(_tool("survey", level="overview"), Context()))
    # Byte-equal because both aliases run exactly the same code path.
    assert via_mode == via_level


def test_tool_links_accepts_direction_as_mode_synonym() -> None:
    """Same forgiving-input rule applied to the ``links`` dispatcher."""
    static.GRAPH.add_node(static.Node(
        id="pkg.f", label="f", kind="function",
        file="pkg/mod.py", line=1,
    ))
    via_mode = _extract(dispatch(
        _tool("links", mode="callers", id="pkg.f"), Context(),
    ))
    via_direction = _extract(dispatch(
        _tool("links", direction="callers", id="pkg.f"), Context(),
    ))
    assert via_mode == via_direction
