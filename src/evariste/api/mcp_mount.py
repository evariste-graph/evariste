"""Mount MCP at ``/v1/mcp/ws`` (WebSocket) and ``/v1/mcp`` (HTTP).

Hosted mode authenticates each request with a tenant key and serves that
tenant's stored graph; the gateway never reads customer source. Dev mode
serves the in-process graph behind an optional shared token.

``POST /v1/mcp`` is Streamable HTTP: Cursor's remote MCP config is a
URL, not a local ``evariste-mcp`` process.
"""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from contextlib import ExitStack, nullcontext
from typing import Any, Callable, Dict, Optional, Tuple

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse

from evariste.auth.tenancy import (
    TenantError, TenantNotFound, TenantSuspended, parse_bearer, resolve_bearer,
)
from evariste.graph.annotations import EdgeAnnotation, merge_annotations
from evariste.mcp.constants import E_PARSE
from evariste.mcp.context import Context, ShownExcerpt
from evariste.mcp.dispatch import dispatch, error_response, wire_frame
from evariste.mcp.transports.websocket import register_ws_route
from evariste.repositories import Store
from evariste.services.events import EventStore
from evariste.services.graph_cache import GraphCache
from evariste.services.graph_load import bind_graph_memory, load_tenant_graph

MCP_WS_PATH = "/v1/mcp/ws"
MCP_HTTP_PATH = "/v1/mcp"

# Bounded TTL session ledger for Streamable HTTP MCP so consecutive HTTP
# calls within the same editor session share ``shown_excerpts`` dedup state.
_HTTP_SHOWN_TTL = 1200.0
_HTTP_SHOWN_MAX = 256
_HTTP_SHOWN: "OrderedDict[str, Tuple[float, Dict[str, ShownExcerpt]]]" = OrderedDict()


def _http_shown_ledger(session_key: Optional[str]) -> Dict[str, ShownExcerpt]:
    if not session_key:
        return {}
    now = time.monotonic()
    entry = _HTTP_SHOWN.get(session_key)
    if entry is not None and (now - entry[0]) <= _HTTP_SHOWN_TTL:
        _HTTP_SHOWN.move_to_end(session_key)
        _HTTP_SHOWN[session_key] = (now, entry[1])
        return entry[1]
    ledger: Dict[str, ShownExcerpt] = {}
    _HTTP_SHOWN[session_key] = (now, ledger)
    while len(_HTTP_SHOWN) > _HTTP_SHOWN_MAX:
        _HTTP_SHOWN.popitem(last=False)
    return ledger


def mount_tenant_mcp(app: FastAPI, store: Store, cache: GraphCache, events: EventStore) -> None:
    def graph_loader(tenant, requested_version):
        # A pin to an old or missing hash falls back to the latest snapshot;
        # no snapshot at all raises FileNotFoundError and closes the socket.
        graph, _version = load_tenant_graph(store, cache, tenant.id, requested_version)
        return graph

    def annotations_loader(tenant, requested_version):
        _graph, version = load_tenant_graph(store, cache, tenant.id, requested_version)
        return store.annotations.list(tenant.id, version), version

    def edge_annotations_loader(tenant, snapshot_version):
        if snapshot_version is None:
            return []
        return store.annotations.list_edges(tenant.id, snapshot_version)

    def annotation_writer(tenant_id, snapshot_version, annotation):
        if isinstance(annotation, EdgeAnnotation):
            store.annotations.put_edges(tenant_id, snapshot_version, [annotation])
        else:
            store.annotations.put(tenant_id, snapshot_version, [annotation])

    def annotation_deleter(tenant_id, snapshot_version, node_id, label, source):
        return store.annotations.delete(tenant_id, snapshot_version, node_id, label, source)

    def flag_writer(tenant_id, stream, version, record):
        return store.flags.put(tenant_id, stream=stream, snapshot_version=version, **record).id

    kwargs = dict(
        tenant_resolver=lambda presented: resolve_bearer(presented, store=store),
        graph_loader=graph_loader,
        annotations_loader=annotations_loader,
        edge_annotations_loader=edge_annotations_loader,
        annotation_writer=annotation_writer,
        annotation_deleter=annotation_deleter,
        events_store=events,
        flag_writer=flag_writer,
        store=store,
    )
    register_ws_route(app, path=MCP_WS_PATH, **kwargs)
    register_http_route(app, path=MCP_HTTP_PATH, **kwargs)


def mount_dev_mcp(app: FastAPI, auth_token: Optional[str]) -> None:
    register_ws_route(app, path=MCP_WS_PATH, require_token=auth_token)
    register_http_route(app, path=MCP_HTTP_PATH, require_token=auth_token)


def _payload_response(payload: Any, ctx: Context) -> Optional[Any]:
    if isinstance(payload, list):
        responses = [r for r in (dispatch(item, ctx) for item in payload) if r is not None]
        return responses or None
    return dispatch(payload, ctx)


def _bind_memory(
    tenant: Any,
    graph: Any,
    version: Optional[str],
    annotations_loader: Optional[Callable],
    edge_annotations_loader: Optional[Callable],
) -> Tuple[Any, Any, Optional[str]]:
    stored: list = []
    used = version
    if annotations_loader is not None:
        try:
            loaded, used = annotations_loader(tenant, version)
            stored = list(loaded or [])
        except Exception:
            stored = []
    edges = None
    if edge_annotations_loader is not None:
        try:
            edges = edge_annotations_loader(tenant, used)
        except Exception:
            edges = None
    return merge_annotations(graph, stored), edges, used


def register_http_route(
    app: FastAPI,
    *,
    path: str = MCP_HTTP_PATH,
    require_token: Optional[str] = None,
    tenant_resolver: Optional[Callable[[Optional[str]], Any]] = None,
    graph_loader: Optional[Callable] = None,
    annotations_loader: Optional[Callable] = None,
    edge_annotations_loader: Optional[Callable] = None,
    annotation_writer: Optional[Any] = None,
    annotation_deleter: Optional[Any] = None,
    events_store: Optional[Any] = None,
    flag_writer: Optional[Any] = None,
    store: Optional[Any] = None,
) -> None:
    """Streamable HTTP MCP: one POST of JSON-RPC, one JSON (or SSE) reply.

    Cursor remote servers are a ``url``, not a stdio command. Auth is the
    same Bearer key as the WebSocket. Each request loads the tenant graph
    and is otherwise stateless.
    """

    def _headers() -> dict:
        return {"Mcp-Session-Id": "evariste"}

    async def mcp_http(request: Request) -> Response:
        presented = parse_bearer(request.headers.get("authorization", "")) or request.query_params.get("token")
        tenant = None
        if tenant_resolver is not None:
            try:
                tenant = tenant_resolver(presented)
            except TenantSuspended:
                return JSONResponse({"detail": "subscription_inactive"}, status_code=403, headers=_headers())
            except TenantNotFound:
                return JSONResponse({"detail": "invalid_key"}, status_code=401, headers=_headers())
            except TenantError:
                return JSONResponse({"detail": "unauthorized"}, status_code=401, headers=_headers())
        elif require_token is not None and presented != require_token:
            return JSONResponse({"detail": "unauthorized"}, status_code=401, headers=_headers())

        requested_version = request.query_params.get("version")
        graph = None
        if graph_loader is not None and tenant is not None:
            try:
                graph = graph_loader(tenant, requested_version)
            except FileNotFoundError:
                graph = None

        raw = (await request.body()).decode("utf-8", errors="replace").strip()
        if not raw:
            return JSONResponse(error_response(None, E_PARSE, "empty body"), headers=_headers())
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            return JSONResponse(error_response(None, E_PARSE, f"Parse error: {exc}"), headers=_headers())

        resolved_version = requested_version
        binding: Any = nullcontext()
        if graph is not None:
            annotations, edges, resolved_version = _bind_memory(
                tenant, graph, requested_version, annotations_loader, edge_annotations_loader)
            binding = ExitStack()
            binding.enter_context(bind_graph_memory(graph, annotations, edges))

        stream_name = (request.query_params.get("stream") or "").strip() or None
        mcp_sid = (request.headers.get("mcp-session-id") or "").strip()
        shown_key = (
            f"sid:{mcp_sid}" if mcp_sid
            else (f"t:{tenant.id}:{stream_name or ''}:{resolved_version or ''}"
                  if tenant is not None else None)
        )
        ctx = Context(
            events_store=events_store,
            tenant_id=tenant.id if tenant is not None else None,
            snapshot_version=resolved_version,
            annotation_writer=annotation_writer,
            annotation_deleter=annotation_deleter,
            stream=stream_name,
            flag_writer=flag_writer,
            store=store,
            shown_excerpts=_http_shown_ledger(shown_key),
        )
        with binding:
            result = _payload_response(payload, ctx)
        if result is None:
            return Response(status_code=202, headers=_headers())
        wire = wire_frame(result)
        accept = request.headers.get("accept", "")
        if "text/event-stream" in accept and "application/json" not in accept:
            data = json.dumps(wire, default=str, ensure_ascii=False)
            return PlainTextResponse(
                f"event: message\ndata: {data}\n\n",
                media_type="text/event-stream",
                headers=_headers(),
            )
        return JSONResponse(wire, headers=_headers())

    async def mcp_http_delete(_request: Request) -> Response:
        return Response(status_code=204, headers=_headers())

    app.add_api_route(path, mcp_http, methods=["POST"], include_in_schema=False)
    app.add_api_route(path, mcp_http_delete, methods=["DELETE"], include_in_schema=False)
