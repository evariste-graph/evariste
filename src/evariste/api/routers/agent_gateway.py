"""Hosted agent turn — ``POST /v1/agent/turn``.

Lets a customer drive one **multi-step tool‑using** conversation round-trip
where:

* **Évariste Bearer token** — identifies the tenant and loads their
  uploaded graph + runtime rings (same as MCP/WebSocket).
* **BYOK ``llm_api_key``** — forwarded **only** to the chosen vendor
  (OpenAI / Anthropic / Google) for that request.  We never log it or
  write it to SQLite.

The request body uses **OpenAI-style chat messages** (``system`` /
``user`` / ``assistant`` / ``tool``) so one client can talk to every
provider; Anthropic and Gemini adapters translate under the hood.

This is intentionally minimal — a foundation for a future ``evariste``
CLI or web agent.  It is **not** a full IDE; streaming and long‑horizon
sessions can layer on later without changing the auth model.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from evariste.mcp.context import Context
from evariste.services.graph_cache import GraphCache
from evariste.services.events import EventStore
from evariste.auth.deps import make_bearer_dep
from evariste.repositories import Store
from evariste.auth.tenancy import Tenant
from evariste.services.agent_providers import (
    complete_anthropic,
    complete_gemini,
    complete_openai,
    llm_tool_specs,
    sanitize_openai_messages,
)
from evariste.services.agent_tools import invoke_tool_for_tenant, mcp_tool_result_text

_log = logging.getLogger(__name__)


def _unpack_completion(
    result: Any,
) -> tuple:
    """Accept a provider result with or without a usage dict.

    The live adapters return ``(text, tool_calls, usage)``. A test
    double that still returns the older pair is treated as a call
    the provider did not meter.
    """
    if isinstance(result, tuple) and len(result) >= 3:
        text, tcalls, usage = result[0], result[1], result[2]
    elif isinstance(result, tuple) and len(result) == 2:
        text, tcalls = result
        usage = None
    else:
        text, tcalls, usage = None, [], None
    if not isinstance(usage, dict):
        usage = {"input_tokens": 0, "output_tokens": 0}
    out = {
        "input_tokens": int(usage.get("input_tokens") or 0),
        "output_tokens": int(usage.get("output_tokens") or 0),
        "cache_read_tokens": int(usage.get("cache_read_tokens") or 0),
        "cache_write_tokens": int(usage.get("cache_write_tokens") or 0),
    }
    # OpenRouter states the call's cost in USD; billing uses it instead of a price table.
    if isinstance(usage.get("cost_usd"), (int, float)):
        out["cost_usd"] = float(usage["cost_usd"])
    return text, tcalls or [], out

ProviderName = Literal["openai", "anthropic", "gemini", "openrouter"]


class ChatMessage(BaseModel):
    role: str
    content: Optional[str] = None
    # Images and PDFs beside a user message: ``{name, kind, mime, data}``,
    # ``data`` in base64. Each provider gets them in its own block format.
    media: Optional[List[Dict[str, str]]] = Field(default=None, max_length=10)
    name: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None


class AgentTurnRequest(BaseModel):
    provider: ProviderName
    model: str = Field(..., examples=["gpt-4o", "claude-sonnet-4-20250514", "gemini-2.0-flash"])
    llm_api_key: str = Field(..., min_length=8)
    messages: List[ChatMessage]
    max_tool_rounds: int = Field(default=4, ge=1, le=200)
    reasoning: Literal["off", "low", "medium", "high"] = "off"
    max_output_tokens: Optional[int] = Field(default=None, ge=256, le=64000)
    temperature: Optional[float] = Field(default=None, ge=0, le=2)
    openai_base_url: Optional[str] = Field(
        default=None,
        description="Optional OpenAI-compatible base (OpenRouter, Azure, local proxy).",
    )


class AgentTurnResponse(BaseModel):
    message: ChatMessage
    tool_rounds_used: int
    finish_reason: str = "stop"


class InvokeToolBody(BaseModel):
    name: str = Field(..., min_length=1)
    arguments: Dict[str, Any] = Field(default_factory=dict)


class InvokeToolResponse(BaseModel):
    ok: bool = True
    text: str


def make_agent_router(
    store: Store,
    cache: GraphCache,
    events: EventStore,
) -> APIRouter:
    router = APIRouter(prefix="/v1/agent", tags=["agent"])
    bearer_dep = make_bearer_dep(store)
    tool_specs = llm_tool_specs()

    @router.post("/invoke-tool", response_model=InvokeToolResponse)
    def _invoke_tool(
        payload: InvokeToolBody,
        tenant: Tenant = Depends(bearer_dep),
    ) -> InvokeToolResponse:
        """One hosted tool call — used by ``evariste chat`` (local LLM + BYOK)."""
        try:
            text = invoke_tool_for_tenant(
                store, cache, events,
                tenant.id, payload.name, payload.arguments,
            )
        except FileNotFoundError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return InvokeToolResponse(text=text)

    @router.post("/turn", response_model=AgentTurnResponse)
    async def _turn(
        body: AgentTurnRequest,
        tenant: Tenant = Depends(bearer_dep),
    ) -> AgentTurnResponse:
        return await run_agent_turn(
            body, tenant_id=tenant.id,
            store=store, cache=cache, events=events,
            tool_specs=tool_specs,
        )

    return router


def _step_target(args: Dict[str, Any]) -> str:
    """What a tool call is about, for the live step list."""
    for key in ("path", "file", "id", "symbol", "query", "q", "name"):
        val = args.get(key)
        if isinstance(val, str) and val:
            return val[:120]
    return ""


class ProtocolGate:
    """Step 2 of the protocol, enforced: an existing file is written
    only after its nodes were inspected (or the file read) this turn.
    New files pass; ``anticipate`` covers them in the prompt."""

    _LOOK_TOOLS = frozenset({"inspect", "trace", "pinpoint", "anticipate", "excerpt"})

    def __init__(self, graph: Any) -> None:
        self._graph = graph
        self._looked: set = set()

    def _nodes_in(self, path: str) -> List[str]:
        tail = "/" + path.lstrip("./")
        nodes = getattr(self._graph, "nodes", {}) or {}
        return [nid for nid, n in nodes.items()
                if n.file and (n.file == path or n.file.endswith(tail))]

    def saw(self, name: str, args: Dict[str, Any]) -> None:
        if name == "read_file" and args.get("path"):
            self._looked.add(str(args["path"]).lstrip("./"))
        if name not in self._LOOK_TOOLS:
            return
        for key in ("path", "file"):
            if args.get(key):
                self._looked.add(str(args[key]).lstrip("./"))
        nodes = getattr(self._graph, "nodes", {}) or {}
        node = nodes.get(str(args.get("id") or ""))
        if node is not None and node.file:
            self._looked.add(node.file)

    def refuse(self, name: str, args: Dict[str, Any]) -> Optional[str]:
        if name not in ("write_file", "edit_file"):
            return None
        path = str(args.get("path") or "").lstrip("./")
        ids = self._nodes_in(path)
        if not ids:
            return None
        if any(p == path or p.endswith("/" + path) or path.endswith("/" + p)
               for p in self._looked):
            return None
        return json.dumps({
            "ok": False,
            "error": "protocol_step_2",
            "message": (f"Not written. Inspect what you change in {path} first "
                        "(or read_file it), name the links it crosses, then retry."),
            "inspect": ids[:6],
        })


# --------------------------------------------------------------- #
# Reusable agent turn loop                                        #
# --------------------------------------------------------------- #
# Extracted (Oct 2026) so the dashboard's
# ``POST /user/projects/{id}/ask`` can run the same loop without
# duplicating ~110 LOC of httpx + tool-call orchestration. Signature
# is deliberately parameterised by every piece of request state —
# no reads of ``request.app.state`` here, so unit tests and
# non-FastAPI callers can both hit it.

# How Anthropic, OpenAI and Gemini word an account with no credit left.
_NO_CREDIT = ("credit balance is too low", "insufficient_quota", "exceeded your current quota",
              "insufficient credits", "requires more credits")


def _out_of_credit(detail: str) -> bool:
    text = detail.lower()
    return any(marker in text for marker in _NO_CREDIT)


# Every round re-sends the whole history, so a result stays on the bill
# until the turn ends. One result stops at about 8k tokens; results older
# than KEEP_ROUNDS become stubs once they pass COMPACT_AT_CHARS, all at
# once, so the cached prefix breaks once per batch rather than every round.
MAX_TOOL_RESULT_CHARS = 32_000
KEEP_ROUNDS = 2
COMPACT_AT_CHARS = 120_000


def cap_tool_result(text: str, limit: int = MAX_TOOL_RESULT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return (f"{text[:limit]}\n…cut at {limit:,} of {len(text):,} characters. Read a line range "
            "(start_line/end_line) or excerpt one symbol for the rest.")


def compact_tool_results(live: List[Tuple[int, Dict[str, Any]]], round_no: int, *,
                         keep: int = KEEP_ROUNDS, at: int = COMPACT_AT_CHARS,
                         ) -> List[Tuple[int, Dict[str, Any]]]:
    """Stub, in place, the tool messages from rounds older than ``keep`` once
    they hold ``at`` characters; returns the messages still whole."""
    old = [m for r, m in live if r <= round_no - keep]
    if sum(len(str(m.get("content") or "")) for m in old) < at:
        return live
    for m in old:
        size = len(str(m.get("content") or ""))
        m["content"] = (f"[{m.get('name') or 'tool'} result from an earlier step, {size:,} "
                        "characters, dropped to save tokens. Call it again if you still need it.]")
    return [(r, m) for r, m in live if r > round_no - keep]


async def run_agent_turn(
    body: AgentTurnRequest,
    *,
    tenant_id: str,
    store: Store,
    cache: GraphCache,
    events: EventStore,
    tool_specs: Optional[List[Dict[str, Any]]] = None,
    extra_system: Optional[str] = None,
    extra_tool_specs: Optional[List[Dict[str, Any]]] = None,
    local_exec: Optional[Callable[[str, Dict[str, Any]], Optional[str]]] = None,
    tool_log: Optional[List[Dict[str, Any]]] = None,
    usage_log: Optional[List[Dict[str, int]]] = None,
    active_graph: Optional[Any] = None,
    annotations: Optional[List[Any]] = None,
    stream: Optional[str] = None,
    on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    mapped: bool = False,
    initial_shown: Optional[List[Dict[str, Any]]] = None,
) -> AgentTurnResponse:
    """Run one multi-step BYOK agent turn.

    This is the hot path for both the hosted ``/v1/agent/turn`` and
    the dashboard's ``/user/projects/{id}/ask`` proxy. The loop:

    1. Load the tenant's latest graph snapshot (``store.snapshots.load_graph``)
       and pin it as the active one so any tool call reads from it.
    2. For each round (up to ``body.max_tool_rounds``):
       a. Call the LLM provider with the current message history
          plus the tool specs.
       b. If the model returned ``tool_calls``, execute each one
          via :func:`agent_tools.mcp_tool_result_text` and append
          both the assistant message AND the tool-result message
          to the history.
       c. If no tool calls, return the final assistant message.
    3. If we hit ``max_tool_rounds`` without a plain answer,
       return a short message explaining that.

    ``extra_system`` is prepended to the messages list as an extra
    system-role message — the dashboard uses this to inject a
    "here's what this project is" brief before the first user turn.

    ``on_event`` receives the turn as it happens: ``thinking`` and
    ``text`` chunks (Anthropic streams them) and one ``step`` per
    tool call.

    ``mapped``: ``extra_system`` already carries the change map, so the
    loop does not recall the request a second time.
    """

    def _event(ev: Dict[str, Any]) -> None:
        if on_event is None:
            return
        try:
            on_event(ev)
        except Exception:
            _log.exception("on_event failed")

    def _on_delta(kind: str, text: str) -> None:
        _event({"type": kind, "text": text})
    from evariste.core.telemetry import span
    from evariste.graph.annotations import merge_annotations
    from evariste.services.graph_load import bind_graph_memory, load_tenant_memory

    def _load_graph_and_memory():
        g, _ver, mem = load_tenant_memory(store, cache, tenant_id, None)
        return g, mem

    try:
        if active_graph is not None:
            graph = active_graph
            anns = list(annotations) if annotations is not None else merge_annotations(graph)
        else:
            graph, anns = await asyncio.to_thread(_load_graph_and_memory)
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    ctx = Context(
        source_path=None,
        server_url=None,
        auth_token=None,
        events_store=events,
        tenant_id=tenant_id,
        stream=stream,
        flag_writer=lambda tid, strm, ver, rec: store.flags.put(
            tid, stream=strm, snapshot_version=ver, **rec).id,
    )
    if initial_shown:
        ctx.seed_shown(initial_shown)
    gate = ProtocolGate(graph)

    if tool_specs is None:
        tool_specs = llm_tool_specs()
    if extra_tool_specs:
        tool_specs = list(tool_specs) + list(extra_tool_specs)

    messages: List[Dict[str, Any]] = []
    user_text = ""
    dumped = [m.model_dump(exclude_none=True) for m in body.messages]
    for m in reversed(dumped):
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            user_text = m["content"]
            break
    from evariste.agent.recall import recall_card_safe
    card = "" if mapped else recall_card_safe(user_text, graph=graph, stamps=anns)
    from evariste.mcp.menu import PROTOCOL

    system = f"{PROTOCOL}\n{extra_system}" if extra_system else PROTOCOL
    if card:
        system = f"{system}\n\n{card}".strip() if system else card
    if system:
        messages.append({"role": "system", "content": system})
    messages.extend(dumped)

    rounds = 0
    whole: List[Tuple[int, Dict[str, Any]]] = []
    with bind_graph_memory(graph, anns):
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
                while rounds < body.max_tool_rounds:
                    rounds += 1
                    whole = compact_tool_results(whole, rounds)
                    # Q&A: first shot is the recall card only. Sending seek/
                    # inspect on turn one invites the model to wander and
                    # the customer pays for it. File-edit turns keep tools
                    # because write_file cannot wait.
                    round_tools = tool_specs
                    if (card or mapped) and extra_tool_specs is None and rounds == 1:
                        round_tools = []
                    with span("evariste.llm", f"{body.provider}.{body.model}", round=rounds):
                        if body.provider == "openai":
                            safe = sanitize_openai_messages(messages)
                            raw = await complete_openai(
                                client=client,
                                model=body.model,
                                messages=safe,
                                tools=round_tools,
                                api_key=body.llm_api_key,
                                base_url=body.openai_base_url or "https://api.openai.com/v1",
                                reasoning=body.reasoning,
                                max_output_tokens=body.max_output_tokens,
                                temperature=body.temperature,
                            )
                        elif body.provider == "openrouter":
                            from evariste.services.openrouter import BASE_URL as OPENROUTER_URL
                            raw = await complete_openai(
                                client=client,
                                model=body.model,
                                messages=sanitize_openai_messages(messages),
                                tools=round_tools,
                                api_key=body.llm_api_key,
                                base_url=OPENROUTER_URL,
                                reasoning=body.reasoning,
                                max_output_tokens=body.max_output_tokens,
                                temperature=body.temperature,
                                on_delta=_on_delta if on_event is not None else None,
                                openrouter=True,
                            )
                        elif body.provider == "anthropic":
                            raw = await complete_anthropic(
                                client=client,
                                model=body.model,
                                messages=messages,
                                tools=round_tools,
                                api_key=body.llm_api_key,
                                reasoning=body.reasoning,
                                max_output_tokens=body.max_output_tokens,
                                temperature=body.temperature,
                                on_delta=_on_delta if on_event is not None else None,
                            )
                        elif body.provider == "gemini":
                            raw = await complete_gemini(
                                client=client,
                                model=body.model,
                                messages=messages,
                                tools=round_tools,
                                api_key=body.llm_api_key,
                                reasoning=body.reasoning,
                                max_output_tokens=body.max_output_tokens,
                                temperature=body.temperature,
                            )
                        else:   # pragma: no cover
                            raise HTTPException(400, "unknown provider")
                    text, tcalls, usage = _unpack_completion(raw)
                    if usage_log is not None:
                        usage_log.append(usage)

                    if not tcalls:
                        return AgentTurnResponse(
                            message=ChatMessage(role="assistant", content=text or ""),
                            tool_rounds_used=rounds - 1,
                            finish_reason="stop",
                        )

                    assistant_tool_msg: Dict[str, Any] = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": tc["id"],
                                "type": "function",
                                "function": {
                                    "name": tc["name"],
                                    "arguments": json.dumps(tc["arguments"]),
                                },
                            }
                            for tc in tcalls
                        ],
                    }
                    if tcalls[0].get("thinking_blocks"):
                        assistant_tool_msg["thinking_blocks"] = tcalls[0]["thinking_blocks"]
                    if tcalls[0].get("reasoning_details"):
                        assistant_tool_msg["reasoning_details"] = tcalls[0]["reasoning_details"]
                    messages.append(assistant_tool_msg)

                    for tc in tcalls:
                        _event({"type": "step", "tool": tc["name"], "target": _step_target(tc["arguments"])})
                        handled: Optional[str] = gate.refuse(tc["name"], tc["arguments"])
                        if handled is None and local_exec is not None:
                            # Off the event loop: a file tool can run a build or
                            # the tests, and Live and every page wait on the loop.
                            with span("evariste.tool", tc["name"]):
                                handled = await asyncio.to_thread(local_exec, tc["name"], tc["arguments"])
                        gate.saw(tc["name"], tc["arguments"])
                        if handled is None:
                            out_text = await asyncio.to_thread(
                                mcp_tool_result_text, ctx, tc["name"], tc["arguments"],
                            )
                        else:
                            out_text = handled
                        if tool_log is not None:
                            # Every call: savings needs the file reads to
                            # split a round's cost and to skip files read whole.
                            tool_log.append({
                                "name": tc["name"],
                                "arguments": tc["arguments"],
                                "content": out_text,
                                "round": rounds - 1,
                            })
                        result = {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": tc["name"],
                            "content": cap_tool_result(out_text),
                        }
                        messages.append(result)
                        whole.append((rounds, result))

                return AgentTurnResponse(
                    message=ChatMessage(
                        role="assistant",
                        content=f"Stopped after {body.max_tool_rounds} tool rounds. Say continue to pick up where it left off.",
                    ),
                    tool_rounds_used=body.max_tool_rounds,
                    finish_reason="max_tool_rounds",
                )
        except httpx.HTTPStatusError as e:
            detail = e.response.text[:2000] if e.response else str(e)
            _log.warning("LLM HTTP error status=%s", e.response.status_code if e.response else "?")
            if _out_of_credit(detail):
                raise HTTPException(
                    status_code=402,
                    detail=(f"The {body.provider} account behind this key is out of credit. "
                            "Use a key that has credit, or try again later."),
                ) from e
            raise HTTPException(status_code=502, detail=detail) from e
        except httpx.RequestError as e:
            raise HTTPException(status_code=502, detail=f"LLM request failed: {e!r}") from e
