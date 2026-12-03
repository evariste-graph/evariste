"""MCP over WebSocket, mounted on the FastAPI app at ``/mcp/ws``.

The wire format is the stdio one (JSON-RPC 2.0, one frame per text
message), so the same :func:`dispatch` serves both. Each connection
authenticates, loads its tenant's graph, binds it for the life of the
socket, and hot-swaps to newer snapshots of its stream as they land.
"""

from __future__ import annotations

import asyncio
import json
import traceback
from contextlib import ExitStack
from typing import Any, Callable, List, Optional, Tuple

from fastapi import WebSocket, WebSocketDisconnect

from evariste.auth.tenancy import TenantError, TenantNotFound, TenantSuspended, parse_bearer
from evariste.graph.annotations import merge_annotations
from evariste.mcp.constants import E_PARSE
from evariste.mcp.context import Context, log_stderr
from evariste.mcp.dispatch import dispatch, error_response, wire_frame
from evariste.mcp.transports.bridge import ACTIVITY_NOTE, tool_frame
from evariste.services.graph_load import bind_graph_memory

# Close reasons the local bridge treats as permanent (see transports.bridge).
_CLOSE_FOR = (
    (TenantSuspended, "subscription_inactive"),
    (TenantNotFound, "invalid_key"),
    (TenantError, "unauthorized"),
)


def _frame_to_response(text: str, ctx: "Context") -> Optional[str]:
    """Decode one text frame (single request or batch), dispatch, encode.

    Returns ``None`` for notifications so the caller sends nothing.
    """
    text = text.strip()
    if not text:
        return None
    try:
        req = json.loads(text)
    except json.JSONDecodeError as e:
        return json.dumps(error_response(None, E_PARSE, f"Parse error: {e}"))
    if isinstance(req, list):
        responses = [wire_frame(r) for r in (dispatch(item, ctx) for item in req) if r is not None]
        return json.dumps(responses, default=str, ensure_ascii=False) if responses else None
    resp = dispatch(req, ctx)
    return None if resp is None else json.dumps(wire_frame(resp), default=str, ensure_ascii=False)


def register_ws_route(
    app: Any,
    *,
    path: str = "/mcp/ws",
    source_path: Optional[str] = None,
    server: Optional[str] = None,
    auth_token: Optional[str] = None,
    require_token: Optional[str] = None,
    tenant_resolver: Optional[Callable[[Optional[str]], Any]] = None,
    graph_loader: Optional[Callable[[Any, Optional[str]], Any]] = None,
    annotations_loader: Optional[Callable[[Any, Optional[str]], Tuple[List[Any], str]]] = None,
    edge_annotations_loader: Optional[Callable[[Any, Optional[str]], List[Any]]] = None,
    annotation_writer: Optional[Any] = None,
    annotation_deleter: Optional[Any] = None,
    events_store: Optional[Any] = None,
    flag_writer: Optional[Any] = None,
    store: Optional[Any] = None,
) -> None:
    """Mount an MCP-over-WebSocket endpoint on a FastAPI app or router.

    Authentication, checked before ``accept()`` so a refused client sees a
    clean close (code 1008) rather than an opened-then-closed socket:

    * ``tenant_resolver(token) -> Tenant`` — hosted multi-tenant mode. It
      raises :class:`TenantNotFound` / :class:`TenantSuspended`.
    * ``require_token`` — single shared token (loopback dev, ``attach()``).
      Ignored when ``tenant_resolver`` is set.

    The token comes from ``Authorization: Bearer …`` or, for browser clients
    that cannot set headers on upgrade, ``?token=…``.

    Graph and memory, per connection (multi-tenant mode only):

    * ``graph_loader(tenant, version) -> Graph`` raises ``FileNotFoundError``
      when the tenant has no snapshot; the socket closes ``snapshot_missing``.
    * ``annotations_loader(tenant, version) -> (rows, used_version)`` and
      ``edge_annotations_loader(tenant, version) -> rows`` supply stored
      labels; detector labels are always derived on top.

    ``source_path`` / ``server`` / ``auth_token`` are forwarded into the
    :class:`Context` for outgoing calls; they do not authenticate the socket.
    """

    def _memory(tenant: Any, graph: Any, version: Optional[str]):
        """Merged node labels, edge labels, and the version they were read at."""
        stored: List[Any] = []
        used = version
        if annotations_loader is not None:
            try:
                loaded, used = annotations_loader(tenant, version)
                stored = list(loaded or [])
            except Exception as e:  # pragma: no cover — store outage must not drop the socket
                log_stderr(f"annotations_loader failed: {e!r}", level="error")
        edges = None
        if edge_annotations_loader is not None:
            try:
                edges = edge_annotations_loader(tenant, used)
            except Exception as e:  # pragma: no cover
                log_stderr(f"edge_annotations_loader failed: {e!r}", level="error")
        return merge_annotations(graph, stored), edges, used

    async def _mcp_ws(ws: WebSocket) -> None:
        presented = parse_bearer(ws.headers.get("authorization", "")) or ws.query_params.get("token")

        tenant = None
        if tenant_resolver is not None:
            try:
                tenant = tenant_resolver(presented)
            except TenantError as e:
                reason = next(r for cls, r in _CLOSE_FOR if isinstance(e, cls))
                await ws.close(code=1008, reason=reason)
                return
            except Exception as e:  # pragma: no cover
                log_stderr(f"tenant_resolver crashed: {e!r}", level="error")
                await ws.close(code=1011, reason="internal_error")
                return
        elif require_token is not None and presented != require_token:
            await ws.close(code=1008, reason="unauthorized")
            return

        graph = None
        requested_version = ws.query_params.get("version")
        if graph_loader is not None and tenant is not None:
            try:
                graph = graph_loader(tenant, requested_version)
            except FileNotFoundError:
                await ws.close(code=1008, reason="snapshot_missing")
                return
            except Exception as e:  # pragma: no cover
                log_stderr(f"graph_loader crashed: {e!r}", level="error")
                await ws.close(code=1011, reason="graph_load_error")
                return

        await ws.accept()

        binding = ExitStack()
        resolved_version = None
        if graph is not None:
            annotations, edges, resolved_version = _memory(tenant, graph, requested_version)
            binding.enter_context(bind_graph_memory(graph, annotations, edges))

        ctx = Context(
            source_path=source_path,
            server_url=server,
            auth_token=auth_token,
            events_store=events_store,
            tenant_id=tenant.id if tenant is not None else None,
            snapshot_version=resolved_version,
            annotation_writer=annotation_writer,
            annotation_deleter=annotation_deleter,
            stream=(ws.query_params.get("stream") or "").strip() or None,
            flag_writer=flag_writer,
            store=store,
        )

        # ``evariste link``ed checkout: tool calls light the dashboard project's map.
        linked = None
        if tenant is not None and ws.query_params.get("project"):
            try:
                from evariste.services.activity import BUS
                from evariste.services.live_link import LinkedSession
                linked = LinkedSession.from_query(
                    getattr(ws.app.state, "store", None), tenant.id,
                    ws.query_params, key=str(id(ws)))
                if linked is not None:
                    BUS.bind_loop(asyncio.get_running_loop())
                    linked.open()
            except Exception as e:
                log_stderr(f"linked session setup failed: {e!r}", level="warning")
                linked = None

        # A session follows uploads of its own stream only: one account owns
        # one graph per workspace, and a rescan of one must not swap another.
        watch_q = None
        if tenant is not None:
            try:
                from evariste.services.activity import GRAPH_WATCH
                GRAPH_WATCH.bind_loop(asyncio.get_running_loop())
                watch_q = GRAPH_WATCH.subscribe(tenant.id)
            except Exception as e:
                log_stderr(f"GRAPH_WATCH subscribe failed: {e!r}", level="warning")

        async def _swap_to(version: str) -> None:
            """Rebind this socket to a newer snapshot and tell the client."""
            nonlocal binding
            if graph_loader is None or version == ctx.snapshot_version:
                return
            try:
                new_graph = graph_loader(tenant, version)
            except FileNotFoundError:
                return
            except Exception as e:
                log_stderr(f"mcp hot-swap load failed version={version}: {e!r}", level="warning")
                return
            annotations, edges, _used = _memory(tenant, new_graph, version)
            binding.close()
            binding = ExitStack()
            binding.enter_context(bind_graph_memory(new_graph, annotations, edges))
            ctx.snapshot_version = version
            try:
                await ws.send_text(json.dumps({
                    "jsonrpc": "2.0",
                    "method": "notifications/resources/updated",
                    "params": {"uri": "evariste://graph", "version": version},
                }))
            except Exception as e:
                log_stderr(f"mcp hot-swap notify failed: {e!r}", level="warning")

        async def _drain_snapshot_events() -> None:
            while True:
                try:
                    event = watch_q.get_nowait() or {}
                except asyncio.QueueEmpty:
                    return
                if (event.get("stream") or None) != ctx.stream:
                    continue
                version = str(event.get("version") or "")
                if version:
                    await _swap_to(version)

        try:
            while True:
                if watch_q is None:
                    text: Optional[str] = await ws.receive_text()
                else:
                    # Never cancel ``receive_text`` (that drops the frame); a 1 s
                    # wait picks up new snapshots without stalling the client.
                    try:
                        text = await asyncio.wait_for(ws.receive_text(), timeout=1.0)
                    except asyncio.TimeoutError:
                        text = None
                    await _drain_snapshot_events()
                if text is None:
                    continue
                if linked is not None:
                    note = tool_frame(text)
                    if note is not None:
                        try:
                            linked.note(note)
                        except Exception as e:
                            log_stderr(f"linked activity failed: {e!r}", level="warning")
                        if note.get("method") == ACTIVITY_NOTE:
                            continue
                resp = _frame_to_response(text, ctx)
                if resp is not None:
                    await ws.send_text(resp)
        except WebSocketDisconnect:
            return
        except Exception as e:  # pragma: no cover
            log_stderr(f"mcp ws crashed: {e!r}\n{traceback.format_exc(limit=3)}", level="error")
            try:
                await ws.close(code=1011)
            except Exception:
                pass
        finally:
            if linked is not None:
                try:
                    linked.close()
                except Exception:
                    pass
            if watch_q is not None:
                from evariste.services.activity import GRAPH_WATCH
                GRAPH_WATCH.unsubscribe(tenant.id, watch_q)
            binding.close()

    app.websocket(path)(_mcp_ws)
