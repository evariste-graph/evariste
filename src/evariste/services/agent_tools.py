"""Run one Évariste MCP tool server-side for a tenant.

Used by :mod:`evariste.api.routers.agent_gateway` for ``POST /v1/agent/turn``
(hosted LLM loop) and ``POST /v1/agent/invoke-tool`` (chat CLI, HTTP clients).
"""

from __future__ import annotations

import json
from typing import Any, Dict

from evariste.mcp.context import Context
from evariste.mcp.dispatch import call_tool
from evariste.mcp.registry import LLM_RESULT_CAP, LLM_RESULT_CAPS
from evariste.repositories import Store
from evariste.services.events import EventStore
from evariste.services.graph_cache import GraphCache
from evariste.services.graph_load import bind_graph_memory, load_tenant_memory


def mcp_tool_result_text(ctx: Context, name: str, arguments: Dict[str, Any]) -> str:
    """Run ``name`` and return the text an LLM ``tool`` message carries.

    Results are capped per tool (``LLM_RESULT_CAPS``) so one large answer
    cannot fill the model's context.
    """
    result = call_tool(ctx, name, arguments)
    if result.error is not None:
        return json.dumps({"error": result.error})
    if not result.ok:
        return result.text or "error"
    if result.text:
        text = result.text
    elif result.payload is not None:
        text = json.dumps(result.payload, default=str, ensure_ascii=False, separators=(",", ":"))
    else:
        text = "{}"
    cap = LLM_RESULT_CAPS.get(name, LLM_RESULT_CAP)
    raw = text.encode("utf-8")
    if len(raw) <= cap:
        return text
    return raw[:cap].decode("utf-8", errors="ignore") + "\n… [truncated]"


def invoke_tool_for_tenant(
    store: Store,
    cache: GraphCache,
    events: EventStore,
    tenant_id: str,
    name: str,
    arguments: Dict[str, Any],
) -> str:
    """Load the tenant's latest graph and memory, run one tool against them."""
    graph, version, annotations = load_tenant_memory(store, cache, tenant_id, None)
    ctx = Context(
        source_path=None,
        server_url=None,
        auth_token=None,
        events_store=events,
        tenant_id=tenant_id,
        snapshot_version=version,
    )
    with bind_graph_memory(graph, annotations):
        return mcp_tool_result_text(ctx, name, arguments)
