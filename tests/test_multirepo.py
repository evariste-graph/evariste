"""
Tests for the multi-repo workspace primitives in :mod:`evariste.scanner.engine`.

Everything in this file is testing the *foundation* of the multi-repo
feature — the ``repo=`` kwarg on :func:`scan`, the ``{repo}::``
namespace prefix, the ``strip_repo`` helper, and the guarantee that
merging two independently-scanned repos into one graph does *not*
mix their nodes even when they share module names (the classic
``utils.helper`` collision that breaks naive multi-repo tooling).

The single-repo bit-for-bit compatibility test at the bottom is
critical: any regression there invalidates every cached snapshot
already sitting in Fly SQLite.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from evariste.scanner import engine as static
from evariste.graph.model import strip_repo
from evariste.scanner.engine import REPO_ID_SEP, Graph, link_frontend_to_backend, scan


def _write(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
    return p


# --------------------------------------------------------------------------- #
# strip_repo — the low-level accessor                                          #
# --------------------------------------------------------------------------- #


def test_strip_repo_handles_legacy_ids() -> None:
    """Legacy (single-repo) node ids have no ``::`` — the accessor
    must return ``(None, id)`` so every consumer that used to split
    on ``"."`` keeps working unchanged."""
    assert strip_repo("pkg.mod.func") == (None, "pkg.mod.func")
    assert strip_repo("mod") == (None, "mod")


def test_strip_repo_splits_prefixed_ids() -> None:
    """Prefixed ids round-trip losslessly through ``strip_repo`` —
    critical because the frontend needs the ``(repo, qname)`` split
    to route clicks."""
    assert strip_repo(f"frontend{REPO_ID_SEP}pkg.mod.func") == (
        "frontend", "pkg.mod.func",
    )
    # Only the *first* ``::`` is treated as a separator; anything
    # weird in the qname (there shouldn't be any, but defense in
    # depth) is preserved.
    assert strip_repo(f"a{REPO_ID_SEP}b{REPO_ID_SEP}c") == ("a", f"b{REPO_ID_SEP}c")


# --------------------------------------------------------------------------- #
# scan(repo=...) — the primary API                                            #
# --------------------------------------------------------------------------- #


def test_scan_without_repo_is_bit_for_bit_compatible(tmp_path: Path) -> None:
    """Single-repo (``repo=None``) scans must produce the exact same
    node ids and shape as before the multi-repo refactor.

    Any drift here silently invalidates every cached snapshot on
    the gateway (the SQLite blobs are keyed by node id) — that's
    why this test exists.
    """
    _write(tmp_path / "pkg" / "mod.py", """
        def helper():
            return 1

        def caller():
            return helper()
    """)
    _write(tmp_path / "pkg" / "__init__.py", "")

    g = Graph()
    scan(str(tmp_path), graph=g)

    ids = set(g.nodes)
    # Legacy shape: bare qnames, no ``::``.
    assert "pkg.mod.helper" in ids
    assert "pkg.mod.caller" in ids
    assert not any(REPO_ID_SEP in nid for nid in ids)
    # ``repo`` field defaults to ``None`` on every node.
    assert all(n.repo is None for n in g.nodes.values())


def test_scan_with_repo_prefixes_every_node_and_edge(tmp_path: Path) -> None:
    """With ``repo="frontend"``:

    * every node id is ``frontend::<qname>``,
    * every node's ``repo`` field is ``"frontend"``,
    * every edge endpoint uses the prefixed form,
    * the parent pointer (module→function containment) is prefixed.
    """
    _write(tmp_path / "app.py", """
        def a():
            return b()

        def b():
            return 1
    """)

    g = Graph()
    scan(str(tmp_path), graph=g, repo="frontend")

    for nid, node in g.nodes.items():
        assert nid.startswith(f"frontend{REPO_ID_SEP}"), nid
        assert node.id == nid
        assert node.repo == "frontend"
        if node.parent is not None:
            assert node.parent.startswith(f"frontend{REPO_ID_SEP}")

    call_edges = [e for e in g.edges if e.kind == "call"]
    # We expect at least the a→b edge.
    assert any(
        e.source == f"frontend{REPO_ID_SEP}app.a"
        and e.target == f"frontend{REPO_ID_SEP}app.b"
        for e in call_edges
    ), f"a→b edge missing from {[(e.source, e.target) for e in call_edges]!r}"


def test_two_repos_share_module_name_without_collision(tmp_path: Path) -> None:
    """The whole point of the namespace: both repos have a
    ``utils.helper`` function; after merging into one graph they
    must coexist as two distinct nodes.

    This is what breaks naive multi-repo tooling and what the
    workspace feature exists to fix.
    """
    fe = tmp_path / "frontend"
    be = tmp_path / "backend"
    _write(fe / "utils" / "helper.py", """
        def sanitize(x):
            return x
    """)
    _write(fe / "utils" / "__init__.py", "")
    _write(be / "utils" / "helper.py", """
        def sanitize(x):
            return x
    """)
    _write(be / "utils" / "__init__.py", "")

    g = Graph()
    scan(str(fe), graph=g, repo="frontend")
    scan(str(be), graph=g, repo="backend")

    fe_id = f"frontend{REPO_ID_SEP}utils.helper.sanitize"
    be_id = f"backend{REPO_ID_SEP}utils.helper.sanitize"
    assert fe_id in g.nodes
    assert be_id in g.nodes
    assert g.nodes[fe_id].repo == "frontend"
    assert g.nodes[be_id].repo == "backend"
    # Different files.
    assert g.nodes[fe_id].file != g.nodes[be_id].file


def test_intra_repo_call_edges_stay_intact_after_namespacing(tmp_path: Path) -> None:
    """A call edge inside one repo must still resolve after the
    namespace prefix is applied — the rewrite has to touch both
    endpoints together, atomically.  Regressions here silently drop
    edges (source gets prefixed, target doesn't, index desyncs)."""
    _write(tmp_path / "svc.py", """
        def top():
            return mid()

        def mid():
            return leaf()

        def leaf():
            return 1
    """)

    g = Graph()
    scan(str(tmp_path), graph=g, repo="backend")

    pfx = f"backend{REPO_ID_SEP}"
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert (f"{pfx}svc.top", f"{pfx}svc.mid") in calls
    assert (f"{pfx}svc.mid", f"{pfx}svc.leaf") in calls


def test_apply_repo_namespace_is_idempotent(tmp_path: Path) -> None:
    """Applying the same prefix twice must be a no-op.  Guards
    against a bug where a workspace load path double-applies the
    namespace (e.g. via a merged snapshot that was already tagged).
    """
    _write(tmp_path / "m.py", "def x(): return 1\n")
    g = Graph()
    scan(str(tmp_path), graph=g, repo="fe")
    before = {nid: node.repo for nid, node in g.nodes.items()}

    # Second pass — should not double-prefix.
    static._apply_repo_namespace(g, "fe")
    after = {nid: node.repo for nid, node in g.nodes.items()}

    assert before == after
    # Sanity: no id contains ``::fe::``.
    assert not any(f"{REPO_ID_SEP}fe{REPO_ID_SEP}" in nid for nid in g.nodes)


def test_repo_slug_shows_up_in_to_dict(tmp_path: Path) -> None:
    """The wire format (``Node.to_dict()``) must carry the ``repo``
    field so the frontend and downstream cache readers can filter."""
    _write(tmp_path / "m.py", "def x(): return 1\n")
    g = Graph()
    scan(str(tmp_path), graph=g, repo="fe")
    node = next(iter(g.nodes.values()))
    payload = node.to_dict()
    assert payload["repo"] == "fe"
    assert payload["id"].startswith(f"fe{REPO_ID_SEP}")


# --------------------------------------------------------------------------- #
# Downstream consumer sanity: the ``brief`` tool grouper                      #
# --------------------------------------------------------------------------- #


_HAS_TS = pytest.importorskip.__module__ is not None  # placeholder for readability


# --------------------------------------------------------------------------- #
# Frontend HTTP-call capture (PR2)                                            #
# --------------------------------------------------------------------------- #


def _scan_ts(tmp_path: Path, filename: str, source: str,
             repo: Optional[str] = None) -> Graph:
    """Small helper: write ``source`` to ``tmp_path/filename`` and
    return the scanned graph.  Skips the whole test if the
    tree-sitter TypeScript grammar isn't installed."""
    pytest.importorskip("tree_sitter_typescript")
    (tmp_path / filename).parent.mkdir(parents=True, exist_ok=True)
    _write(tmp_path / filename, source)
    g = Graph()
    scan(str(tmp_path), graph=g, repo=repo)
    return g


def test_fetch_literal_url_captured(tmp_path: Path) -> None:
    """``fetch('/api/users')`` inside a function body must attach an
    HTTP call record to that function's ``http_calls`` field, with
    method defaulting to GET (fetch's default when no options)."""
    g = _scan_ts(tmp_path, "src/api.ts", """
        export function loadUsers() {
          return fetch('/api/users');
        }
    """)
    node = g.nodes["src.api.loadUsers"]
    assert node.http_calls is not None and len(node.http_calls) == 1
    call = node.http_calls[0]
    assert call["method"] == "GET"
    assert call["url"] == "/api/users"
    assert call["client"] == "fetch"
    assert call["line"] > 0


def test_fetch_with_method_option_captured(tmp_path: Path) -> None:
    """``fetch(url, {method: 'POST'})`` — method should come from
    the options object; matches uppercase for consistency with
    backend endpoint verbs."""
    g = _scan_ts(tmp_path, "src/api.ts", """
        export function createUser(u: any) {
          return fetch('/api/users', {method: 'POST', body: JSON.stringify(u)});
        }
    """)
    call = g.nodes["src.api.createUser"].http_calls[0]
    assert call["method"] == "POST"
    assert call["url"] == "/api/users"


def test_fetch_template_url_normalized_to_wildcard(tmp_path: Path) -> None:
    """``fetch(\\`/api/users/${id}\\`)`` — template holes become
    ``{}`` so the loose matcher can pair it with the backend's
    ``/api/users/:id`` route."""
    g = _scan_ts(tmp_path, "src/api.ts", """
        export function loadUser(id: string) {
          return fetch(`/api/users/${id}`);
        }
    """)
    call = g.nodes["src.api.loadUser"].http_calls[0]
    assert call["url"] == "/api/users/{}"


def test_axios_verb_call_captured(tmp_path: Path) -> None:
    """``axios.get(url)`` / ``axios.post(url)`` — verb → method,
    receiver name preserved as ``client`` for the report."""
    g = _scan_ts(tmp_path, "src/api.ts", """
        import axios from 'axios';
        export async function placeOrder(o: any) {
          const r = await axios.post('/api/orders', o);
          return r;
        }
    """)
    call = g.nodes["src.api.placeOrder"].http_calls[0]
    assert call["method"] == "POST"
    assert call["url"] == "/api/orders"
    assert call["client"] == "axios"


def test_client_alias_receiver_captured(tmp_path: Path) -> None:
    """Common local aliases like ``client.get(...)`` / ``api.post(...)``
    are recognised by receiver-name, without needing full type
    inference on what ``client`` is bound to."""
    g = _scan_ts(tmp_path, "src/api.ts", """
        export function ping() {
          return client.get('/api/ping');
        }
    """)
    call = g.nodes["src.api.ping"].http_calls[0]
    assert call["method"] == "GET"
    assert call["url"] == "/api/ping"


def test_multiple_http_calls_in_one_function(tmp_path: Path) -> None:
    """A component that makes two fetches records both — order
    preserved so downstream tools can cite them by source order."""
    g = _scan_ts(tmp_path, "src/api.ts", """
        export function combo() {
          fetch('/api/a');
          fetch('/api/b', {method: 'DELETE'});
        }
    """)
    calls = g.nodes["src.api.combo"].http_calls
    assert calls is not None and len(calls) == 2
    assert (calls[0]["method"], calls[0]["url"]) == ("GET", "/api/a")
    assert (calls[1]["method"], calls[1]["url"]) == ("DELETE", "/api/b")


def test_no_http_calls_leaves_field_none(tmp_path: Path) -> None:
    """A function that makes zero HTTP calls must have
    ``http_calls == None`` (not ``[]``), so downstream tools can
    distinguish "no data captured for this function" from "this
    function makes no HTTP calls we could see"."""
    g = _scan_ts(tmp_path, "src/pure.ts", """
        export function add(a: number, b: number) { return a + b; }
    """)
    assert g.nodes["src.pure.add"].http_calls is None


def test_http_calls_survive_repo_namespace(tmp_path: Path) -> None:
    """PR1 × PR2 interaction: when a scan runs with ``repo=``,
    the captured HTTP calls must survive the id-rewrite pass and
    still be reachable via the *prefixed* function id."""
    g = _scan_ts(tmp_path, "src/api.ts", """
        export function loadUsers() { return fetch('/api/users'); }
    """, repo="frontend")
    fe_id = f"frontend{REPO_ID_SEP}src.api.loadUsers"
    node = g.nodes[fe_id]
    assert node.http_calls is not None
    assert node.http_calls[0]["url"] == "/api/users"


def test_brief_top_level_grouping_ignores_repo_prefix(tmp_path: Path) -> None:
    """``brief`` groups nodes by top-level package.  In a workspace
    two repos may both contribute a package named ``services`` —
    the grouper must peel the ``{repo}::`` prefix before splitting
    on ``.`` so both repos' ``services`` end up in the same bucket
    (this is intentional: the ``repo`` field lets the FE re-split
    later if it wants a per-repo view)."""
    _write(tmp_path / "fe" / "services" / "auth.py", "def login(): pass\n")
    _write(tmp_path / "fe" / "services" / "__init__.py", "")
    _write(tmp_path / "be" / "services" / "orders.py", "def place(): pass\n")
    _write(tmp_path / "be" / "services" / "__init__.py", "")

    g = Graph()
    scan(str(tmp_path / "fe"), graph=g, repo="frontend")
    scan(str(tmp_path / "be"), graph=g, repo="backend")

    tops: set[str] = set()
    for n in g.nodes.values():
        if not n.id:
            continue
        _repo, qname = strip_repo(n.id)
        tops.add(qname.split(".", 1)[0])
    assert "services" in tops
    # No stray ``frontend`` / ``backend`` string ending up as a
    # "package" (would indicate the prefix wasn't peeled).
    assert "frontend" not in tops
    assert "backend" not in tops


def test_link_frontend_to_backend_cross_repo(tmp_path: Path) -> None:
    """Product-manager workspace: a TS fetch in one repo must grow a
    ``calls_http`` edge to the matching FastAPI endpoint in another."""
    pytest.importorskip("tree_sitter_typescript")
    _write(tmp_path / "fe" / "src" / "api.ts", """
        export function loadUsers() {
          return fetch('/api/users');
        }
        export function loadUser(id: string) {
          return fetch(`/api/users/${id}`);
        }
        export function createUser(u: any) {
          return fetch('/api/users', {method: 'POST', body: JSON.stringify(u)});
        }
    """)
    _write(tmp_path / "be" / "app.py", """
        from fastapi import FastAPI
        app = FastAPI()

        @app.get("/api/users")
        def list_users():
            return []

        @app.get("/api/users/{user_id}")
        def get_user(user_id: str):
            return {"id": user_id}

        @app.post("/api/users")
        def create_user():
            return {}
    """)
    g = Graph()
    scan(str(tmp_path / "fe"), graph=g, repo="frontend")
    scan(str(tmp_path / "be"), graph=g, repo="backend")

    http_edges = [e for e in g.edges if e.kind == "calls_http"]
    pairs = {(e.source, e.target) for e in http_edges}
    fe = "frontend" + REPO_ID_SEP
    be = "backend" + REPO_ID_SEP
    assert (f"{fe}src.api.loadUsers", f"{be}app.list_users") in pairs
    assert (f"{fe}src.api.loadUser", f"{be}app.get_user") in pairs
    assert (f"{fe}src.api.createUser", f"{be}app.create_user") in pairs
    # GET fetch must not land on the POST handler (same path, wrong verb).
    assert (f"{fe}src.api.loadUsers", f"{be}app.create_user") not in pairs


def test_link_frontend_to_backend_idempotent() -> None:
    g = Graph()
    g.add_node(static.Node(
        id="fe.ui.load", label="load", kind="function",
        http_calls=[{"method": "GET", "url": "/ping", "line": 3, "client": "fetch"}],
    ))
    g.add_node(static.Node(
        id="be.api.ping", label="ping", kind="endpoint", route="GET /ping",
    ))
    n1 = link_frontend_to_backend(g)
    n2 = link_frontend_to_backend(g)
    assert n1 == 1
    assert n2 == 1
    http = [e for e in g.edges if e.kind == "calls_http"]
    assert len(http) == 1
    assert http[0].source == "fe.ui.load"
    assert http[0].target == "be.api.ping"


def test_survey_surface_show_front_to_back() -> None:
    """MCP tools the product-manager agent actually calls must
    expose the FE→BE pairs, not just bury them as raw edges."""
    from evariste.mcp.context import Context
    from evariste.mcp.dispatch import dispatch
    from evariste.graph.model import reset_active_graph, set_active_graph

    g = Graph()
    g.add_node(static.Node(
        id="frontend::ui.load", label="load", kind="function", repo="frontend",
        http_calls=[{"method": "GET", "url": "/ping", "line": 3, "client": "fetch"}],
    ))
    g.add_node(static.Node(
        id="backend::api.ping", label="ping", kind="endpoint",
        route="GET /ping", repo="backend",
    ))
    link_frontend_to_backend(g)
    token = set_active_graph(g)
    try:
        survey = dispatch(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
             "params": {"name": "survey", "arguments": {"mode": "overview"}}},
            Context(),
        )
        payload = survey["result"]["structuredContent"]
        assert payload["front_to_back_count"] == 1
        assert payload["front_to_back"][0]["from"] == "frontend::ui.load"
        assert payload["front_to_back"][0]["to"] == "backend::api.ping"
        assert payload["front_to_back"][0]["route"] == "GET /ping"

        surface = dispatch(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "surface", "arguments": {}}},
            Context(),
        )
        eps = surface["result"]["structuredContent"]["endpoints"]
        ping = next(e for e in eps if e["id"] == "backend::api.ping")
        assert ping["called_from"][0]["id"] == "frontend::ui.load"
    finally:
        reset_active_graph(token)

