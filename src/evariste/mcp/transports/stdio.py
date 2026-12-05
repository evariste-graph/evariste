"""MCP over stdio (Cursor, Claude Desktop): one JSON-RPC frame per line."""

from __future__ import annotations

import json
import sys
from typing import Any, Optional

from evariste.mcp.constants import E_PARSE
from evariste.mcp.context import Context, fetch_remote_graph, log_stderr
from evariste.mcp.dispatch import dispatch, error_response, wire_frame
from evariste.graph.model import current_graph
from evariste.scanner.engine import scan as _scan


def _run_stdio(ctx: Context) -> None:
    """Blocking read-parse-dispatch-write loop.

    One JSON object per line in, one per line out. Parse failures are
    reported via JSON-RPC (with ``id: null``) rather than closing the
    stream — robust clients send odd whitespace and we shouldn't die.
    """
    log_stderr(f"ready (nodes={len(current_graph().nodes)}, "
         f"server={ctx.server_url or 'local-scan'})")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            emit_frame(error_response(None, E_PARSE, f"Parse error: {e}"))
            continue

        # MCP allows batched requests (JSON array). Most clients send one
        # object per line, but the spec permits arrays — support them.
        if isinstance(req, list):
            responses = [r for r in (dispatch(item, ctx) for item in req)
                         if r is not None]
            if responses:
                emit_frame(responses)
            continue

        resp = dispatch(req, ctx)
        if resp is not None:
            emit_frame(resp)


def emit_frame(obj: Any) -> None:
    sys.stdout.write(json.dumps(wire_frame(obj), default=str, ensure_ascii=False) + "\n")
    sys.stdout.flush()




def serve_stdio(
    *,
    path: Optional[str] = None,
    server: Optional[str] = None,
    auth_token: Optional[str] = None,
) -> None:
    """Run the MCP server on stdio until stdin closes.

    Exactly one of ``path`` or ``server`` should be given:

    - ``path``: scan a local directory/file on startup. Runtime tools
      will return empty results (no process is feeding events).
    - ``server``: URL of a running Évariste server. We fetch its graph
      over HTTP and proxy runtime queries to it. This is how you get
      the "live" data-flow story.

    Both can be set — the remote graph wins.
    """
    ctx = Context(source_path=path, server_url=server, auth_token=auth_token)

    if server is not None:
        try:
            fetch_remote_graph(ctx)
        except Exception as e:
            log_stderr(f"remote graph fetch failed: {e} — falling back to local scan",
                 level="warn")
            if path is not None:
                _scan(path)
    elif path is not None:
        from pathlib import Path
        from evariste.scanner.cache import deserialize_graph, scan_cached
        from evariste.scanner.engine import GRAPH

        preloaded = Path(path) / ".evariste" / "active_graph.json"
        loaded = False
        if preloaded.is_file():
            try:
                payload = json.loads(preloaded.read_text(encoding="utf-8"))
                deserialize_graph(payload, GRAPH)
                loaded = len(GRAPH.nodes) > 0
            except Exception:
                loaded = False
        if not loaded:
            scan_cached([path], graph=GRAPH)
        # Wire local OSS SQLite persistence (.evariste/knowledge.db) so
        # ``annotate`` and ``forget`` persist across local stdio sessions.
        try:
            from evariste.graph.annotations import (
                index_by_edge,
                index_by_node,
                set_active_annotations,
                set_active_edge_annotations,
            )
            from evariste.graph.knowledge import local_knowledge_store

            local_ks = local_knowledge_store(path)
            if local_ks is not None:
                ctx.tenant_id = ctx.tenant_id or "local"
                ctx.snapshot_version = ctx.snapshot_version or "local"
                ctx.annotation_writer = lambda _tid, _ver, ann: local_ks.save_annotation(ann)
                ctx.annotation_deleter = (
                    lambda _tid, _ver, nid, lbl: local_ks.delete_annotation(nid, lbl)
                )
                saved_anns = local_ks.list_annotations()
                if saved_anns:
                    set_active_annotations(index_by_node(saved_anns))
                saved_edges = local_ks.list_edge_annotations()
                if saved_edges:
                    set_active_edge_annotations(index_by_edge(saved_edges))
        except Exception:
            pass
        log_stderr(f"scanned {path}: {len(current_graph().nodes)} nodes, {len(current_graph().edges)} edges")
    else:
        # Neither mode was chosen. Still start — agents can call ``about``
        # and get a sensible empty-state answer.
        log_stderr("no --path and no --server given; starting with empty graph",
             level="warn")

    _run_stdio(ctx)
