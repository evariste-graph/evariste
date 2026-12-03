"""JSON-RPC 2.0 dispatch: ``initialize``, ``tools/list``, ``tools/call``."""

from __future__ import annotations

import json
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from evariste.mcp.constants import (
    E_INTERNAL,
    E_INVALID_PARAMS,
    E_INVALID_REQ,
    E_METHOD_NOT_FOUND,
    PROTOCOL_VERSION,
    SERVER_NAME,
    SERVER_VERSION,
)
from evariste.mcp.context import Context, log_stderr
from evariste.mcp.registry import (
    TOOL_ALIASES,
    TOOL_INDEX,
    Tool,
    coerce_legacy_tool_call,
    listed_tools,
)


def error_response(req_id: Any, code: int, message: str,
                   data: Optional[Any] = None) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _ok(req_id: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


# Names agents reach for instead of the schema's own. Only used when the
# schema's name is missing, so a tool that really takes ``node_id``
# keeps it.
_ARG_ALIASES: Dict[str, Tuple[str, ...]] = {
    "id": ("node_id", "node", "symbol", "symbol_id", "name"),
    "scope": ("prefix", "module", "path"),
    "query": ("q", "text", "search", "request", "prompt", "term"),
    "path": ("file", "file_path"),
}


class _ReadArgs(dict):
    """Arguments dict that remembers which keys the handler looked at."""

    def __init__(self, *a: Any, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.read: set = set()

    def __getitem__(self, key: Any) -> Any:
        self.read.add(key)
        return super().__getitem__(key)

    def get(self, key: Any, default: Any = None) -> Any:
        self.read.add(key)
        return super().get(key, default)

    def pop(self, key: Any, *default: Any) -> Any:
        self.read.add(key)
        return super().pop(key, *default)

    def __contains__(self, key: Any) -> bool:
        self.read.add(key)
        return super().__contains__(key)


def _check_args(tool: "Tool", args: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Map common aliases onto the schema; return keys the schema does not list."""
    schema = tool.input_schema or {}
    props = schema.get("properties") or {}
    for key in schema.get("required") or ():
        if key in args:
            continue
        for alias in _ARG_ALIASES.get(key, ()):
            if alias in args and alias not in props:
                args[key] = args.pop(alias)
                break
    return args, [k for k in args if props and k not in props]


def _missing_arg_text(tool: "Tool", key: str, args: Dict[str, Any]) -> Optional[str]:
    """A handler's bare ``KeyError('id')`` becomes a sentence naming the tool."""
    props = (tool.input_schema or {}).get("properties") or {}
    if key not in props or key in args:
        return None
    return (f"{tool.name}: missing required argument {key!r}. "
            f"Accepted arguments: {', '.join(sorted(props))}.")


def dispatch(req: Dict[str, Any], ctx: Context) -> Optional[Dict[str, Any]]:
    """Turn one JSON-RPC request into zero-or-one response.

    Returns ``None`` for notifications (no ``id``), which MCP defines as
    fire-and-forget — the caller does not expect a reply and sending one
    anyway is a protocol violation some clients treat as fatal.
    """
    if not isinstance(req, dict) or req.get("jsonrpc") != "2.0":
        return error_response(req.get("id") if isinstance(req, dict) else None,
                      E_INVALID_REQ, "Invalid JSON-RPC 2.0 request")

    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {}
    is_notification = "id" not in req

    try:
        if method == "initialize":
            # Version negotiation: we accept whatever the client offers,
            # but advertise our own. MCP clients either accept or fall
            # back to an older rev on their side — no need for a full
            # matrix check here.
            from evariste.mcp.menu import PROTOCOL

            result = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                "instructions": PROTOCOL,
            }
            return _ok(req_id, result)

        if method in ("notifications/initialized", "initialized", "notifications/cancelled"):
            # Fire-and-forget; nothing to do on our side.
            return None

        if method == "ping":
            return _ok(req_id, {})

        if method == "tools/list":
            return _ok(req_id, {
                "tools": [
                    {
                        "name": t.name,
                        "description": t.description,
                        "inputSchema": t.input_schema,
                    }
                    for t in listed_tools()
                ],
            })

        if method == "tools/call":
            raw_name = params.get("name")
            args = dict(params.get("arguments") or {})
            name, args = coerce_legacy_tool_call(raw_name, args)
            resolved = TOOL_ALIASES.get(name, name)
            tool = TOOL_INDEX.get(resolved)
            if tool is None:
                return error_response(req_id, E_INVALID_PARAMS,
                              f"Unknown tool: {raw_name!r}")
            args, unlisted = _check_args(tool, args)
            args = _ReadArgs(args)
            try:
                payload = tool.handler(args, ctx)
                try:
                    from evariste.agent.episodes import record_tool_step
                    record_tool_step(
                        resolved, dict(args), payload,
                        tenant_id=ctx.tenant_id, stream=ctx.stream, store=ctx.store,
                    )
                except Exception:
                    pass
                ignored = [k for k in unlisted if k not in args.read]
                if ignored and isinstance(payload, dict):
                    payload.setdefault("ignored_arguments", ignored)
            except KeyError as e:
                key = e.args[0] if e.args and isinstance(e.args[0], str) else ""
                text = _missing_arg_text(tool, key, args)
                if text:
                    return _ok(req_id, {
                        "content": [{"type": "text", "text": text}],
                        "isError": True,
                    })
                # Convention: tool handlers raise KeyError for "not found"
                # (e.g. unknown node id) so the agent gets a clean isError
                # frame rather than a JSON-RPC protocol error.
                return _ok(req_id, {
                    "content": [{"type": "text", "text": str(e)}],
                    "isError": True,
                })
            except ValueError as e:
                return _ok(req_id, {
                    "content": [{"type": "text", "text": str(e)}],
                    "isError": True,
                })
            except RuntimeError as e:
                return _ok(req_id, {
                    "content": [{"type": "text", "text": str(e)}],
                    "isError": True,
                })
            except Exception as e:
                tb = traceback.format_exc(limit=3)
                log_stderr(f"tool {raw_name!r} raised: {e!r}\n{tb}", level="error")
                return _ok(req_id, {
                    "content": [{"type": "text",
                                 "text": f"internal error in {raw_name}: {e!r}"}],
                    "isError": True,
                })

            from evariste.mcp.format import format_tool_text

            text = format_tool_text(resolved, payload)
            return _ok(req_id, {
                "content": [{"type": "text", "text": text}],
                "structuredContent": payload,
                "isError": False,
            })

        # Unknown method: notifications are silently ignored (they don't
        # expect a reply anyway); requests get a proper error.
        if is_notification:
            return None
        return error_response(req_id, E_METHOD_NOT_FOUND, f"Method not found: {method!r}")

    except Exception as e:
        tb = traceback.format_exc(limit=3)
        log_stderr(f"dispatch({method!r}) crashed: {e!r}\n{tb}", level="error")
        if is_notification:
            return None
        return error_response(req_id, E_INTERNAL, f"internal error: {e!r}")


def wire_frame(obj: Any) -> Any:
    """Strip ``structuredContent`` before writing an MCP response on the wire.

    In-process Python callers (:func:`call_tool` and unit tests) read
    ``structuredContent`` directly from :func:`dispatch`, whereas MCP wire
    transports (stdio, WebSocket, Streamable HTTP) omit ``structuredContent``
    for tools without an ``outputSchema`` so editors and LLM harnesses read the
    compact tabular ``content[0].text`` once instead of ingesting raw JSON.
    """
    if isinstance(obj, list):
        return [wire_frame(item) for item in obj]
    if not isinstance(obj, dict):
        return obj
    res = obj.get("result")
    if isinstance(res, dict) and "structuredContent" in res and "content" in res:
        slim = {k: v for k, v in res.items() if k != "structuredContent"}
        return {**obj, "result": slim}
    return obj


@dataclass
class ToolResult:
    """One in-process ``tools/call``, unwrapped from its JSON-RPC envelope.

    ``error`` is set when the call never reached a handler (unknown tool, bad
    arguments); ``ok`` is false with ``content`` when the handler reported a
    failure; otherwise ``payload`` holds the structured result.
    """

    ok: bool
    payload: Any = None
    content: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[Dict[str, Any]] = None

    @property
    def text(self) -> str:
        """First text block, the human-readable form of the result."""
        return self.content[0].get("text", "") if self.content else ""


def call_tool(ctx: Context, name: str, arguments: Dict[str, Any]) -> ToolResult:
    """Run one tool through :func:`dispatch`, the path every transport uses."""
    from evariste.core.telemetry import span

    req = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
           "params": {"name": name, "arguments": arguments}}
    try:
        with span("evariste.tool", name):
            resp = dispatch(req, ctx) or {}
    except Exception as e:  # pragma: no cover — dispatch converts handler errors itself
        return ToolResult(ok=False, error={"code": E_INTERNAL, "message": f"{type(e).__name__}: {e}"})
    if "error" in resp:
        return ToolResult(ok=False, error=resp["error"])
    result = resp.get("result") or {}
    return ToolResult(ok=not result.get("isError"), payload=result.get("structuredContent"),
                      content=result.get("content") or [])
