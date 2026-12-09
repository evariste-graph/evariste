"""Natural-language front door to Évariste's tool surface."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple  # noqa: F401 — Sequence used by helper signatures


# Configuration

# Hard cap on agent steps. A rogue loop can't burn unbounded dollars.
# ``evariste ask`` tasks are typically answered in 2–5 steps; 15 is slack.
DEFAULT_MAX_STEPS = 15

# Per-tool-reply cap.
DEFAULT_MAX_TOOL_BYTES = 2_000

# Default model.
DEFAULT_MODEL = os.environ.get("EV_CHAT_MODEL", "claude-sonnet-4-5")

# Per-turn max_tokens on the Anthropic ``messages.create`` call. 4k is generous for a chat answer; the loop.
DEFAULT_MAX_TOKENS_PER_TURN = 4_000


# BYOK — key resolution

_BYOK_HELP = """\
Évariste doesn't ship an LLM key. Bring your own Anthropic key:

    export ANTHROPIC_API_KEY=sk-ant-...

Get one at https://console.anthropic.com/. Costs are typically $0.01–0.10
per question with ``claude-sonnet-4-5`` (model is configurable via
EV_CHAT_MODEL or --model).

Managed mode (Évariste provides the key, bills you) is on the roadmap —
BYOK ships first because it's zero marginal cost for everyone.
"""


class ChatConfigError(RuntimeError):
    """Raised when the chat module can't start — missing key, bad repo path."""


def resolve_anthropic_key() -> str:
    """Return the user's Anthropic API key or raise :class:`ChatConfigError`."""
    key = (os.environ.get("ANTHROPIC_API_KEY") or "").strip()
    if key:
        return key

    # Secondary path: the productmanager flow saves keys under a couple of names depending on provider.
    try:
        from evariste_core.agent.product_manager import llm_key_from_env
    except Exception:   # pragma: no cover — productmanager is in-tree
        llm_key_from_env = None  # type: ignore

    if llm_key_from_env is not None:
        provider, env_key = llm_key_from_env("anthropic")
        if env_key:
            return env_key.strip()

        # Only an OpenAI or Gemini key is set — give a specific nudge.
        other, other_key = llm_key_from_env(None)
        if other_key:
            raise ChatConfigError(
                f"Found {other!r} key in environment, but ``evariste ask`` "
                "only speaks Anthropic in v1. Set ANTHROPIC_API_KEY:\n\n"
                + _BYOK_HELP
            )

    raise ChatConfigError(_BYOK_HELP)


# Tool catalog + dispatcher


# Runtime/streaming tools require a live process attached — in a one-shot ``evariste ask`` there's no such.
_RUNTIME_ONLY_TOOLS = frozenset({
    "timeline", "playback", "pulse", "currents",
    "list_runs", "get_run", "recent_events", "hot_paths",
})


def build_tool_catalog(*, include_runtime: bool = False) -> List[Dict[str, Any]]:
    """Convert ``evariste.mcp.registry.TOOLS`` to the Anthropic ``tools=`` schema."""
    from evariste_core.mcp.registry import LLM_DESC_CAP, LLM_TOOL_NAMES, TOOLS

    out: List[Dict[str, Any]] = []
    for t in TOOLS:
        if not include_runtime and t.name in _RUNTIME_ONLY_TOOLS:
            continue
        if t.name not in LLM_TOOL_NAMES:
            continue
        out.append({
            "name": t.name,
            "description": (t.description or "")[:LLM_DESC_CAP],
            "input_schema": t.input_schema,
        })
    return out


def _truncate(text: str, limit: int) -> str:
    """Cap a tool reply to ``limit`` bytes with a sentinel."""
    if text is None:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text
    trimmed = encoded[:limit].decode("utf-8", errors="ignore")
    return f"{trimmed}\n\n... [truncated to {limit} bytes — narrow your query]"


def build_dispatcher(
    ctx: Any,
    *,
    max_tool_bytes: int = DEFAULT_MAX_TOOL_BYTES,
) -> Callable[[str, Dict[str, Any]], str]:
    """Return a function that routes an Anthropic ``tool_use`` to Évariste."""
    from evariste_core.mcp.dispatch import call_tool

    def _dispatch(name: str, args: Dict[str, Any]) -> str:
        result = call_tool(ctx, name, args)
        if result.error is not None:
            payload: Any = {"isError": True,
                            "error": result.error.get("message") or "unknown JSON-RPC error",
                            "code": result.error.get("code")}
            return _truncate(json.dumps(payload, default=str), max_tool_bytes)
        if not result.ok:
            payload = {"isError": True, "content": result.content}
            return _truncate(json.dumps(payload, default=str), max_tool_bytes)
        if result.text:
            return _truncate(result.text, max_tool_bytes)
        return _truncate(json.dumps(result.payload, default=str), max_tool_bytes)

    return _dispatch


# Agent loop


@dataclass
class ChatConfig:
    """Knobs for one agent loop invocation."""

    model: str = DEFAULT_MODEL
    max_steps: int = DEFAULT_MAX_STEPS
    max_tokens_per_turn: int = DEFAULT_MAX_TOKENS_PER_TURN
    max_tool_bytes: int = DEFAULT_MAX_TOOL_BYTES
    include_runtime: bool = False
    # If True, print each tool_use as ``[seek "foo"] → 8 results`` to stderr so the user can watch what the.
    verbose: bool = False
    # System prompt override.
    system_prompt: Optional[str] = None


@dataclass
class ChatResult:
    """Everything the CLI prints after one ``ask``."""

    answer: str = ""
    steps: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    wall_ms: float = 0.0
    model: str = ""
    error: Optional[str] = None
    # Compact transcript of tool_uses + text blocks per step — handy for
    # ``--verbose`` output and for tests.
    transcript: List[str] = field(default_factory=list)


_DEFAULT_SYSTEM_PROMPT = """\
You are Évariste's command-line assistant. The developer is standing in \
their own repo asking questions about code they wrote or inherited.

You have access to Évariste's tool catalog — a graph query API over the \
repo's call graph, HTTP routes, Pydantic models, SQL schemas, env/config \
reads, and third-party integrations. Prefer graph tools over guessing:

    seek(query)        — fuzzy symbol search; use first for any "where is X" question
    inspect(id)        — file / line / complexity / annotations for one node
    links({neighbors: id}) or trace — callers, callees, impact (transitive callers)
    survey(mode=...)   — high-level map (modules, endpoints, hubs)
    audit(filename, source) — complexity + maintainability score for a file
    inventory          — DB schema, env/config reads, third-party packages
    contracts / contract_diff — HTTP contract and breaking-change detection
    excerpt(id)        — source for one node without reading the whole file
    annotate(id, label, notes) — leave a durable note on a node

The dev doesn't want a list of ids — they want a *concrete, actionable \
answer*. End with a short conclusion in plain English, with specific \
file paths or node ids as supporting evidence. Call tools iteratively; \
don't guess at identifiers you haven't seen. If a tool returns \
``isError``, read the message and adjust — don't retry blindly.

Stop when you have the answer. There is no ``submit_answer`` tool; your \
final turn's text message IS the answer the dev will read."""


def _accumulate_usage(res: "ChatResult", reply: Any) -> None:
    """Pull per-turn token counts off an Anthropic ``messages.create`` reply."""
    u = getattr(reply, "usage", None)
    if u is None:
        return
    res.input_tokens += getattr(u, "input_tokens", 0) or 0
    res.output_tokens += getattr(u, "output_tokens", 0) or 0
    res.cache_read_tokens += getattr(u, "cache_read_input_tokens", 0) or 0
    res.cache_creation_tokens += getattr(u, "cache_creation_input_tokens", 0) or 0


def _execute_tool_uses(
    tool_uses: Sequence[Any],
    dispatcher: Callable[[str, Dict[str, Any]], str],
    res: "ChatResult",
    verbose_sink: Optional[Any],
) -> List[Dict[str, Any]]:
    """Run every ``tool_use`` block the LLM produced in one turn."""
    tool_results: List[Dict[str, Any]] = []
    for tu in tool_uses:
        res.tool_calls += 1
        name = tu.name
        raw_args = tu.input or {}
        args = dict(raw_args) if isinstance(raw_args, dict) else {}

        if verbose_sink is not None:
            compact = json.dumps(args, default=str)
            if len(compact) > 120:
                compact = compact[:117] + "..."
            print(f"  → {name}({compact})", file=verbose_sink)

        try:
            payload = dispatcher(name, args)
        except Exception as e:
            payload = json.dumps(
                {"isError": True, "error": f"{type(e).__name__}: {e}"}
            )

        tool_results.append({
            "type": "tool_result",
            "tool_use_id": tu.id,
            "content": payload,
        })
    return tool_results


def _one_llm_turn(
    client: Any,
    config: ChatConfig,
    system: str,
    tools: List[Dict[str, Any]],
    msgs: List[Dict[str, Any]],
    res: "ChatResult",
) -> Tuple[Optional[Any], Optional[str]]:
    """Issue one ``messages.create`` call; return ``(reply, error_or_None)``."""
    try:
        reply = client.messages.create(
            model=config.model,
            max_tokens=config.max_tokens_per_turn,
            system=system,
            tools=tools,
            messages=msgs,
        )
    except Exception as e:
        return None, f"api_error: {type(e).__name__}: {e}"
    _accumulate_usage(res, reply)
    return reply, None


def _assemble_final_answer(final_text: List[Any], transcript: List[str]) -> str:
    """Pick the answer we actually show the user."""
    if final_text:
        joined = "\n\n".join(
            t.strip() for t in final_text if t and t.strip()
        )
        if joined:
            return joined
    if transcript:
        return transcript[-1]
    return ""


def _run_agent_loop(
    *,
    client: Any,
    tools: List[Dict[str, Any]],
    user_prompt: str,
    dispatcher: Callable[[str, Dict[str, Any]], str],
    config: ChatConfig,
    verbose_sink: Optional[Any] = None,
) -> ChatResult:
    """Drive Claude through tool_use ↔ tool_result until it stops calling tools."""
    system = config.system_prompt or _DEFAULT_SYSTEM_PROMPT
    res = ChatResult(model=config.model)
    msgs: List[Dict[str, Any]] = [{"role": "user", "content": user_prompt}]
    t0 = time.perf_counter()
    final_text: List[Any] = []

    for step in range(config.max_steps):
        res.steps = step + 1
        reply, err = _one_llm_turn(client, config, system, tools, msgs, res)
        if err is not None:
            res.error = err
            break

        # Echo the assistant turn so the next ``tool_result`` block can
        # be matched to the right ``tool_use`` by the Anthropic SDK.
        msgs.append({"role": "assistant", "content": reply.content})

        tool_uses = [b for b in reply.content if getattr(b, "type", None) == "tool_use"]
        text_parts = [
            b.text for b in reply.content
            if getattr(b, "type", None) == "text"
        ]
        if text_parts:
            step_text = " ".join(t.strip() for t in text_parts if t and t.strip())
            if step_text:
                res.transcript.append(f"[step {step}] {step_text}")
            final_text = text_parts  # keep LAST turn's text as the answer

        if not tool_uses:
            if not text_parts:
                res.error = "no_text_no_tool_use"
            break

        tool_results = _execute_tool_uses(tool_uses, dispatcher, res, verbose_sink)
        msgs.append({"role": "user", "content": tool_results})
    else:
        # ``for … else`` fires on budget exhaustion (no ``break``).
        res.error = res.error or "max_steps_exceeded"

    res.wall_ms = (time.perf_counter() - t0) * 1000
    res.answer = _assemble_final_answer(final_text, res.transcript)
    return res


# Top-level ``ask``


RepoSpec = Tuple[Optional[str], str]  # (name_or_None, absolute_path)


def _scan_repos_into_active_graph(repos: Sequence[RepoSpec]) -> Tuple[Any, Any]:
    """Scan every repo into a fresh graph, bind it to the active contextvar."""
    from evariste_core.graph.model import Graph, set_active_graph
    from evariste_core.scanner.engine import scan as _scan

    if not repos:
        raise ChatConfigError("no repo paths provided; pass at least one.")

    graph = Graph()
    for name, path in repos:
        if not path:
            raise ChatConfigError("repo spec has empty path")
        _scan(path, graph=graph, repo=name)

    token = set_active_graph(graph)
    return graph, token


def _build_context(primary_path: Optional[str]) -> Any:
    """Make an :class:`evariste.mcp.context.Context` for in-process tool handlers."""
    from evariste_core.mcp.context import Context

    return Context(
        source_path=primary_path,
        server_url=None,
        auth_token=None,
    )


def parse_repo_spec(raw: str) -> RepoSpec:
    """Parse ``name:path`` or ``path`` into a :data:`RepoSpec` tuple."""
    raw = raw.strip()
    if not raw:
        raise ChatConfigError("empty --repos entry")
    # Windows absolute paths (``C:\foo``) use a colon too; disambiguate by requiring the name to be 2–32 chars.
    if ":" in raw:
        name, _, path = raw.partition(":")
        if (
            name
            and 2 <= len(name) <= 32
            and "/" not in name
            and "\\" not in name
        ):
            return (name, path)
    return (None, raw)


def ask(
    prompt: str,
    *,
    repos: Sequence[RepoSpec],
    config: Optional[ChatConfig] = None,
    client: Any = None,
) -> ChatResult:
    """Scan ``repos``, drive one agent turn, return the answer."""
    cfg = config or ChatConfig()

    if client is None:
        try:
            import anthropic  # lazy — not needed for tests that pass a stub
        except ImportError as e:  # pragma: no cover — install hygiene
            raise ChatConfigError(
                "the ``anthropic`` package is required for ``evariste ask``. "
                "Install it with: pip install anthropic"
            ) from e
        key = resolve_anthropic_key()
        client = anthropic.Anthropic(api_key=key)

    from evariste_core.graph.model import reset_active_graph

    graph, token = _scan_repos_into_active_graph(repos)
    try:
        ctx = _build_context(repos[0][1] if repos else None)
        tools = build_tool_catalog(include_runtime=cfg.include_runtime)
        dispatcher = build_dispatcher(ctx, max_tool_bytes=cfg.max_tool_bytes)
        from evariste_core.agent.recall import recall_card_safe
        card = recall_card_safe(prompt, graph=graph)
        if card:
            base = cfg.system_prompt or _DEFAULT_SYSTEM_PROMPT
            cfg = replace(cfg, system_prompt=f"{base}\n\n{card}")
        verbose_sink = sys.stderr if cfg.verbose else None
        return _run_agent_loop(
            client=client,
            tools=tools,
            user_prompt=prompt,
            dispatcher=dispatcher,
            config=cfg,
            verbose_sink=verbose_sink,
        )
    finally:
        reset_active_graph(token)
