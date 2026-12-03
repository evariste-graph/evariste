"""Per-connection state (local graph or remote attach) and small shared helpers."""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional

from evariste.graph.model import GRAPH, Edge, Graph, Node, current_graph
from evariste.mcp.constants import DEFAULT_LIMIT, MAX_LIMIT

if TYPE_CHECKING:
    from evariste.services.events import EventStore


def log_stderr(msg: str, *, level: str = "info") -> None:
    """Write one diagnostic line to **stderr**, never stdout.

    MCP clients parse stdout line-by-line as JSON-RPC; a stray print
    there kills the session. Using stderr is the canonical escape hatch
    for "I want to tell the operator something."
    """
    try:
        sys.stderr.write(f"[evariste-mcp {level}] {msg}\n")
        sys.stderr.flush()
    except Exception:
        pass


def clip(n: Optional[int], default: int = DEFAULT_LIMIT, cap: int = MAX_LIMIT) -> int:
    """Normalise a user-supplied limit into a sane int within ``[1, cap]``."""
    if n is None:
        return default
    try:
        n = int(n)
    except (TypeError, ValueError):
        return default
    if n <= 0:
        return default
    return min(n, cap)


def short_node_label(node_id: str) -> str:
    return node_id.rsplit(".", 1)[-1]


@dataclass
class ShownExcerpt:
    """Receipt for a symbol whose code has already been sent in this session.

    Stores only metadata + a short content hash (never the code itself).
    If the underlying file changes, ``sha1`` changes and the receipt misses
    automatically, preventing stale pointers.
    """

    node_id: str
    file: str
    start_line: int
    end_line: int
    mode: str        # "full" | "skeleton"
    source: str      # "recall" | "excerpt"
    sha1: str


@dataclass
class Context:
    """Runtime state shared by every tool handler.

    Keeping this in a dataclass (rather than module globals) makes the
    server trivially testable — construct a ``Context`` in-memory, call
    ``dispatch(req, ctx)``, assert on the response.
    """

    # Absolute path that was scanned on startup (None when we're attached
    # to a remote server instead of scanning locally).
    source_path: Optional[str] = None

    # Base URL of a running Évariste server (e.g.
    # ``http://localhost:7878`` or ``http://host:8000/__evariste__``).
    # ``None`` means "no remote — runtime tools will say so".
    server_url: Optional[str] = None

    # Optional bearer token for the remote server. Matches the
    # ``auth_token=`` kw on :func:`evariste.attach`.
    auth_token: Optional[str] = None

    # HTTP timeout for remote fetches. Short on purpose: an agent that
    # asks for runtime data expects a sub-second reply. If the user's
    # server is down we'd rather surface that as an error than hang the
    # whole MCP session.
    http_timeout: float = 3.0

    # Optional per-tenant runtime event store, set by the gateway WS
    # handler. When non-None the runtime tools (``timeline / playback /
    # pulse / currents``) read from THIS store under ``tenant_id``
    # rather than the gateway-process-local :mod:`evariste.runtime.tracer`
    # rings (which are always empty server-side). This is what makes
    # hosted runtime work end-to-end without the customer running an
    # attach-mode HTTP server of their own.
    events_store: Optional[EventStore] = None
    tenant_id: Optional[str] = None

    # Active snapshot version for this connection. Needed by write
    # tools (``annotate`` / ``forget``) so they know *which version
    # of the codebase* an agent's note refers to — a note made
    # against ``foo()`` at v1 might not even make sense at v2 if
    # ``foo`` was renamed. Annotations are keyed by (tenant, version)
    # in the DB; this field carries the version into tool handlers
    # without forcing them to re-resolve it.
    snapshot_version: Optional[str] = None
    # Callable injected by the gateway-side WS wiring to persist
    # one annotation row. Signature:
    #   ``writer(tenant_id, snapshot_version, Annotation) -> None``
    # The handler picks tenant_id and snapshot_version off ``ctx``
    # rather than letting the tool's caller supply them — that way
    # an agent literally cannot annotate a *different* tenant's
    # snapshot, even with a crafted JSON-RPC payload. ``None`` in
    # single-tenant / dev mode disables the ``annotate`` tool
    # cleanly (it returns a "persistence not configured" error
    # instead of silently doing nothing).
    annotation_writer: Optional[Any] = None
    # Inverse of ``annotation_writer`` — used by the ``forget`` tool
    # to drop a previously-written agent annotation. Same signature
    # as :meth:`Store.delete_annotation` minus the tenant + version
    # (handler reads those from ``ctx``).
    annotation_deleter: Optional[Any] = None
    # Snapshot stream of this session (``local:<hash>`` /
    # ``project:<id>``); flags are filed under it.
    stream: Optional[str] = None
    # ``writer(tenant_id, stream, snapshot_version, record) -> id`` for
    # the ``flag`` tool. ``None`` (stdio / dev) appends to
    # ``~/.evariste/flags.jsonl`` instead.
    flag_writer: Optional[Any] = None
    # Server-side repository bundle when running on the hosted gateway.
    store: Optional[Any] = None
    # Per-session / per-turn ledger of symbols whose source has already been
    # shown (from ``recall`` or an earlier ``excerpt``). Prevents the agent
    # from paying twice for the exact same unchanged lines.
    shown_excerpts: Dict[str, ShownExcerpt] = field(default_factory=dict)

    def record_shown(
        self,
        node_id: str,
        *,
        file: str,
        start_line: int,
        end_line: int,
        mode: str,
        source: str,
        sha1: str,
    ) -> None:
        """Record that ``node_id`` was sent in this session."""
        if not node_id or not sha1:
            return
        prev = self.shown_excerpts.get(node_id)
        if prev is not None and prev.sha1 == sha1:
            # Never downgrade a full body to a skeleton or shrink a covered range.
            if prev.mode == "full" and mode != "full":
                return
            if prev.mode == mode and prev.start_line <= start_line and prev.end_line >= end_line:
                return
        self.shown_excerpts[node_id] = ShownExcerpt(
            node_id=node_id,
            file=file,
            start_line=start_line,
            end_line=end_line,
            mode=mode,
            source=source,
            sha1=sha1,
        )

    def check_shown(
        self,
        node_id: str,
        *,
        start_line: int,
        end_line: int,
        want_mode: str,
        sha1: str,
    ) -> Optional[ShownExcerpt]:
        """Return an existing receipt if the request is already covered.

        A hit requires: identical content hash ``sha1``, a previously shown
        line span that encloses ``[start_line, end_line]``, and equal-or-higher
        detail (``full`` covers ``skeleton``, never the reverse).
        """
        prev = self.shown_excerpts.get(node_id)
        if prev is None or not sha1 or prev.sha1 != sha1:
            return None
        if prev.start_line > start_line or prev.end_line < end_line:
            return None
        if prev.mode != "full" and want_mode == "full":
            return None
        return prev

    def seed_shown(self, items: Iterable[Dict[str, Any]]) -> None:
        """Bulk-register receipts (e.g. blocks already injected by ``plan_turn``)."""
        for item in items:
            nid = str(item.get("id") or item.get("node_id") or "")
            sha = str(item.get("sha1") or "")
            if not nid or not sha:
                continue
            self.record_shown(
                nid,
                file=str(item.get("file") or item.get("at") or ""),
                start_line=int(item.get("start_line") or item.get("start") or 1),
                end_line=int(item.get("end_line") or item.get("end") or 1),
                mode=str(item.get("mode") or "full"),
                source=str(item.get("source") or "recall"),
                sha1=sha,
            )

    def clear_shown(self, node_id: Optional[str] = None) -> None:
        """Clear one receipt or the whole ledger (called on ``rescan``)."""
        if node_id is None:
            self.shown_excerpts.clear()
        else:
            self.shown_excerpts.pop(node_id, None)

    def http_get(self, path: str) -> Any:
        """GET ``{server_url}{path}`` and return parsed JSON.

        Raises :class:`RuntimeError` with a human-readable message on any
        failure (network, non-2xx, bad JSON). Callers turn that into a
        JSON-RPC error cleanly.
        """
        if self.server_url is None:
            raise RuntimeError(
                "runtime data unavailable: pass --server URL when starting the "
                "MCP server, pointing at your running Évariste instance "
                "(e.g. http://localhost:7878 or http://host:8000/__evariste__)"
            )
        url = self.server_url.rstrip("/") + path
        req = urllib.request.Request(url, method="GET")
        if self.auth_token:
            req.add_header("Authorization", f"Bearer {self.auth_token}")
        try:
            with urllib.request.urlopen(req, timeout=self.http_timeout) as resp:
                data = resp.read()
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"GET {url} returned {e.code}: {e.reason}") from None
        except urllib.error.URLError as e:
            raise RuntimeError(f"GET {url} failed: {e.reason}") from None
        except Exception as e:   # pragma: no cover
            raise RuntimeError(f"GET {url} failed: {e!r}") from None
        try:
            return json.loads(data.decode("utf-8"))
        except Exception as e:
            raise RuntimeError(f"GET {url} returned non-JSON body: {e!r}") from None




def _rehydrate_graph_from_payload(payload: Dict[str, Any], target: Graph) -> None:
    """Populate ``target`` from a ``{"nodes": [...], "edges": [...]}`` dict
    as produced by :meth:`Graph.to_dict`.

    We use :meth:`Graph.add_node` / :meth:`Graph.add_edge` rather than
    poking the internals so the same "upgrade" rules (placeholder →
    real, function → endpoint) apply to remote-fed data.
    """
    target.nodes.clear()
    target.edges.clear()
    target._edges_by_key.clear()
    for nd in payload.get("nodes", []):
        target.add_node(Node(**{k: v for k, v in nd.items() if k in Node.__dataclass_fields__}))
    for ed in payload.get("edges", []):
        target.add_edge(Edge(**{k: v for k, v in ed.items() if k in Edge.__dataclass_fields__}))


def fetch_remote_graph(ctx: Context) -> None:
    """Load the remote server's static graph into the local :data:`GRAPH`.

    Called once at startup in attach-mode. After this, every static tool
    reads from the same ``GRAPH`` it would in local-mode — no branching
    inside tool handlers.
    """
    payload = ctx.http_get("/api/static")
    if not isinstance(payload, dict):
        raise RuntimeError(f"/api/static returned unexpected shape: {type(payload).__name__}")
    _rehydrate_graph_from_payload(payload, GRAPH)
    log_stderr(f"loaded remote graph: {len(current_graph().nodes)} nodes, {len(current_graph().edges)} edges")
