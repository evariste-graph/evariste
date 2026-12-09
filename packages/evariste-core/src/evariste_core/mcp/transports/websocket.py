"""MCP over WebSocket, mounted on the FastAPI app at ``/mcp/ws``.

Supports both single-workspace mode (``require_token`` / no tenant) and hosted
multi-tenant mode (``tenant_resolver``). All host-app services (memory binding,
activity bus, live-link sessions, auth close reasons) are resolved through
:mod:`evariste_core.ports`.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import traceback
from contextlib import ExitStack
from typing import Any, Callable, List, Optional, Tuple

from fastapi import WebSocket, WebSocketDisconnect

from evariste_core.graph.annotations import merge_annotations
from evariste_core.mcp.constants import E_PARSE
from evariste_core.mcp.context import Context, log_stderr
from evariste_core.mcp.dispatch import dispatch, error_response, wire_frame
from evariste_core.mcp.transports.bridge import ACTIVITY_NOTE, tool_frame
from evariste_core.ports import get_hooks


def _parse_bearer(header: Optional[str]) -> Optional[str]:
    if not header:
        return None
    parts = header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    tok = parts[1].strip()
    return tok or None


def _check_auth_token(presented: Optional[str], required: Optional[str]) -> bool:
    if not required:
        return True
    return bool(presented) and hmac.compare_digest(presented, required)


def _frame_to_response(text: str, ctx: "Context") -> Optional[str]:
    """Decode one text frame (single request or batch), dispatch, encode."""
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
    graph_loader: Optional[Callable[..., Any]] = None,
    annotations_loader: Optional[Callable[..., Tuple[List[Any], str]]] = None,
    edge_annotations_loader: Optional[Callable[..., List[Any]]] = None,
    annotation_writer: Optional[Any] = None,
    annotation_deleter: Optional[Any] = None,
    events_store: Optional[Any] = None,
    flag_writer: Optional[Any] = None,
    store: Optional[Any] = None,
) -> None:
    """Mount an MCP-over-WebSocket endpoint on a FastAPI app or router."""
    multi_tenant = tenant_resolver is not None

    def _load_graph(tenant: Any, version: Optional[str]) -> Any:
        if graph_loader is None:
            return None
        return graph_loader(tenant, version) if multi_tenant else graph_loader(version)

    def _memory(tenant: Any, graph: Any, version: Optional[str]):
        """Merged node labels, edge labels, and the version they were read at."""
        stored: List[Any] = []
        used = version
        if annotations_loader is not None:
            try:
                loaded, used = (
                    annotations_loader(tenant, version)
                    if multi_tenant
                    else annotations_loader(version)
                )
                stored = list(loaded or [])
            except Exception as e:  # pragma: no cover
                log_stderr(f"annotations_loader failed: {e!r}", level="error")
        edges = None
        if edge_annotations_loader is not None:
            try:
                edges = (
                    edge_annotations_loader(tenant, used)
                    if multi_tenant
                    else edge_annotations_loader(used)
                )
            except Exception as e:  # pragma: no cover
                log_stderr(f"edge_annotations_loader failed: {e!r}", level="error")
        return merge_annotations(graph, stored), edges, used

    async def _mcp_ws(ws: WebSocket) -> None:
        hooks = get_hooks()
        presented = _parse_bearer(ws.headers.get("authorization")) or ws.query_params.get("token")

        tenant = None
        if tenant_resolver is not None:
            try:
                tenant = await asyncio.to_thread(tenant_resolver, presented)
            except Exception as e:
                reason = hooks.ws_close_reason(e)
                if reason is not None:
                    await ws.close(code=1008, reason=reason)
                    return
                log_stderr(f"tenant_resolver crashed: {e!r}", level="error")
                await ws.close(code=1011, reason="auth_error")
                return
        elif require_token is not None and not _check_auth_token(presented, require_token):
            await ws.close(code=1008, reason="unauthorized")
            return

        graph = None
        requested_version = ws.query_params.get("version")
        should_load = graph_loader is not None and (not multi_tenant or tenant is not None)
        if should_load:
            try:
                graph = await asyncio.to_thread(_load_graph, tenant, requested_version)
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
            annotations, edges, resolved_version = await asyncio.to_thread(
                _memory, tenant, graph, requested_version
            )
            binding.enter_context(hooks.bind_graph_memory(graph, annotations, edges))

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

        activity_mod = hooks.activity_module()
        linked_cls = hooks.linked_session_cls()

        linked = None
        if ws.query_params.get("project") and (not multi_tenant or tenant is not None) and linked_cls is not None:
            try:
                if multi_tenant:
                    linked = linked_cls.from_query(
                        getattr(ws.app.state, "store", None),
                        tenant.id,
                        ws.query_params,
                        key=str(id(ws)),
                    )
                else:
                    linked = linked_cls.from_query(
                        getattr(ws.app.state, "store", None),
                        ws.query_params,
                        key=str(id(ws)),
                    )
                if linked is not None and activity_mod is not None:
                    bus = getattr(activity_mod, "BUS", None)
                    if bus is not None:
                        bus.bind_loop(asyncio.get_running_loop())
                    linked.open()
            except Exception as e:
                log_stderr(f"linked session setup failed: {e!r}", level="warning")
                linked = None

        watch_q = None
        graph_watch = getattr(activity_mod, "GRAPH_WATCH", None) if activity_mod is not None else None
        if graph_watch is not None and (tenant is not None if multi_tenant else graph_loader is not None):
            try:
                graph_watch.bind_loop(asyncio.get_running_loop())
                watch_q = graph_watch.subscribe(tenant.id) if multi_tenant else graph_watch.subscribe()
            except Exception as e:
                log_stderr(f"GRAPH_WATCH subscribe failed: {e!r}", level="warning")

        async def _swap_to(version: str) -> None:
            """Rebind this socket to a newer snapshot and tell the client."""
            nonlocal binding
            if graph_loader is None or version == ctx.snapshot_version:
                return
            try:
                new_graph = await asyncio.to_thread(_load_graph, tenant, version)
            except FileNotFoundError:
                return
            except Exception as e:
                log_stderr(f"mcp hot-swap load failed version={version}: {e!r}", level="warning")
                return
            annotations, edges, _used = await asyncio.to_thread(_memory, tenant, new_graph, version)
            binding.close()
            binding = ExitStack()
            binding.enter_context(hooks.bind_graph_memory(new_graph, annotations, edges))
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
                resp = await asyncio.to_thread(_frame_to_response, text, ctx)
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
            if watch_q is not None and graph_watch is not None:
                if multi_tenant:
                    graph_watch.unsubscribe(tenant.id, watch_q)
                else:
                    graph_watch.unsubscribe(watch_q)
            binding.close()

    app.websocket(path)(_mcp_ws)
