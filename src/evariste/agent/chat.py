"""Natural-language front door to Évariste's tool surface.

Lets a developer stand in a repo and ask free-form questions about it::

    $ evariste ask "which endpoints log nothing on failure?"
    $ evariste ask --repos web:./web api:./api "what does web import from api?"

What this module is / isn't
---------------------------

**Is.** A thin agent loop that:

1. Resolves a user's own Anthropic API key (BYOK — we never ship one).
2. Scans the requested repo(s) into an in-memory :class:`~evariste.graph.model.Graph`.
3. Installs that graph in the active contextvar so the MCP tool handlers
   in :mod:`evariste.mcp` see it exactly the way they do for the hosted
   gateway's WebSocket sessions.
4. Walks the Claude ↔ tool_use / tool_result loop in-process. Every tool
   call goes through :func:`evariste.mcp.dispatch.dispatch` with a real JSON-RPC
   envelope, so the code path is bit-for-bit the same one the hosted
   MCP serves — the LLM sees exactly what Cursor sees.

**Isn't.** A new transport, a new tool protocol, or a hosted-LLM gateway.
Managed-tier (Évariste provides the LLM) is a future addition: today the
user brings their own key. The business reason is simple — reselling
tokens has thin margins; the sticky value is the graph, not the LLM.

Why Anthropic-only in v1
------------------------

The agent loop below depends on Anthropic's SDK content-block shape
(``tool_use`` / ``tool_result`` on a ``messages.create`` reply). OpenAI
and Gemini both support tool calling but their shapes differ enough that
a clean abstraction is a day of work, not an hour. We ship the common
case first (Anthropic ships the strongest tool-use model today) and
widen later. If ``OPENAI_API_KEY`` is set but ``ANTHROPIC_API_KEY``
isn't, we emit a specific error pointing at the missing provider —
cleaner than a confusing SDK error three steps in.

Multi-repo scan
---------------

``repos`` is a list of ``(name, path)`` tuples. We call
:func:`evariste.scanner.engine.scan` once per path with ``repo=name``; node ids
get the ``{name}::`` prefix so two trees that both contain ``utils.helper``
don't collide. One repo? Pass ``[(None, path)]`` and nothing is prefixed
— identical bit-for-bit to the single-repo path everybody else uses.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple  # noqa: F401 — Sequence used by helper signatures


# --------------------------------------------------------------------------- #
# Configuration                                                               #
# --------------------------------------------------------------------------- #

# Hard cap on agent steps. A rogue loop can't burn unbounded dollars.
# ``evariste ask`` tasks are typically answered in 2–5 steps; 15 is slack.
DEFAULT_MAX_STEPS = 15

# Per-tool-reply cap. Keeps a chatty tool (e.g. a 20k-node ``survey``) from
# blowing the LLM's context window on a single call. The sentinel at the
# end teaches the model to narrow the query rather than confidently
# summarise a partial view.
DEFAULT_MAX_TOOL_BYTES = 2_000

# Default model. ``claude-sonnet-4-5`` is the sweet spot for Évariste tool
# use (cheap enough for a $0.01 question, smart enough to chain seek →
# inspect → links without hand-holding). Users can override with
# ``EV_CHAT_MODEL`` or ``--model`` on the CLI.
DEFAULT_MODEL = os.environ.get("EV_CHAT_MODEL", "claude-sonnet-4-5")

# Per-turn max_tokens on the Anthropic ``messages.create`` call. 4k is
# generous for a chat answer; the loop iterates so the LLM can split a
# long synthesis across turns if it really needs to.
DEFAULT_MAX_TOKENS_PER_TURN = 4_000


# --------------------------------------------------------------------------- #
# BYOK — key resolution                                                       #
# --------------------------------------------------------------------------- #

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
    """Raised when the chat module can't start — missing key, bad repo path.

    Separate from any Anthropic / HTTP exception so the CLI can print a
    friendly, actionable message without a stack trace.
    """


def resolve_anthropic_key() -> str:
    """Return the user's Anthropic API key or raise :class:`ChatConfigError`.

    Lookup order:

    1. ``ANTHROPIC_API_KEY`` environment variable (primary BYOK path —
       what every Anthropic SDK example tells users to set).
    2. Fallback: :func:`evariste.agent.product_manager.llm_key_from_env` in case
       the user installed via ``evariste bootstrap`` which may have
       stashed a key under a different name.

    If both miss, we raise with the full ``_BYOK_HELP`` text so the CLI
    can print it verbatim. We intentionally do NOT prompt interactively
    here — ``evariste ask "..."`` is a one-shot command and should
    either work or fail fast, no hidden I/O.
    """
    key = (os.environ.get("ANTHROPIC_API_KEY") or "").strip()
    if key:
        return key

    # Secondary path: the productmanager flow saves keys under a
    # couple of names depending on provider. We only accept Anthropic
    # here (the loop below is Anthropic-shaped) but surface a better
    # error if an OpenAI/Gemini key is sitting there alone.
    try:
        from evariste.agent.product_manager import llm_key_from_env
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


# --------------------------------------------------------------------------- #
# Tool catalog + dispatcher                                                   #
# --------------------------------------------------------------------------- #


# Runtime/streaming tools require a live process attached — in a one-shot
# ``evariste ask`` there's no such process, so they'd 500 every time.
# Pre-filter so the LLM doesn't waste a turn calling them.
_RUNTIME_ONLY_TOOLS = frozenset({
    "timeline", "playback", "pulse", "currents",
    "list_runs", "get_run", "recent_events", "hot_paths",
})


def build_tool_catalog(*, include_runtime: bool = False) -> List[Dict[str, Any]]:
    """Convert ``evariste.mcp.registry.TOOLS`` to the Anthropic ``tools=`` schema.

    MCP and Anthropic both describe tool inputs with JSON Schema, so the
    conversion is almost a rename. We only touch two fields:

    * ``description`` is capped at 1000 chars (Anthropic caps at 1024;
      the first ~600 chars always carry the punchline, our descriptions
      run long because they double as developer docs).
    * ``input_schema`` passes through verbatim.

    ``include_runtime=False`` strips the runtime tools listed in
    :data:`_RUNTIME_ONLY_TOOLS` — a chat without an attached process
    can't answer timeline questions, so hiding the tools is strictly
    better than letting the LLM try and fail.
    """
    from evariste.mcp.registry import LLM_DESC_CAP, LLM_TOOL_NAMES, TOOLS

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
    """Cap a tool reply to ``limit`` bytes with a sentinel.

    Byte-counted (``.encode``) rather than char-counted because the LLM
    tokenizer bills bytes-ish; char counting would over-trim on ASCII
    and under-trim on CJK. The sentinel is important: without it the
    model summarises a partial view confidently. With it, it narrows.
    """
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
    """Return a function that routes an Anthropic ``tool_use`` to Évariste.

    The returned callable has signature ``(tool_name, args_dict) -> str``.
    It runs through :func:`evariste.mcp.dispatch.call_tool`, the same
    dispatcher the WebSocket gateway uses, so a bug reproduced in
    ``evariste ask`` reproduces in the hosted MCP and vice versa.

    The returned string is JSON-encoded ``structuredContent`` (the
    canonical MCP tool-result payload). On error we return a JSON
    object with an ``isError`` flag — the LLM reads JSON reliably,
    bare prose errors ("tool failed") would confuse the next turn.
    """
    from evariste.mcp.dispatch import call_tool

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


# --------------------------------------------------------------------------- #
# Agent loop                                                                  #
# --------------------------------------------------------------------------- #


@dataclass
class ChatConfig:
    """Knobs for one agent loop invocation.

    Keeping these on a dataclass (not scattered module globals) means a
    test can pass a 1-step cap and verify the "no answer, max_steps_exceeded"
    branch without monkeypatching module state.
    """

    model: str = DEFAULT_MODEL
    max_steps: int = DEFAULT_MAX_STEPS
    max_tokens_per_turn: int = DEFAULT_MAX_TOKENS_PER_TURN
    max_tool_bytes: int = DEFAULT_MAX_TOOL_BYTES
    include_runtime: bool = False
    # If True, print each tool_use as ``[seek "foo"] → 8 results`` to
    # stderr so the user can watch what the agent is doing. Off by
    # default to keep ``evariste ask`` scriptable (clean stdout).
    verbose: bool = False
    # System prompt override. ``None`` → use the built-in Évariste
    # prompt below. Pass a string to replace it entirely (for testing
    # or specialized agents built on top of this module).
    system_prompt: Optional[str] = None


@dataclass
class ChatResult:
    """Everything the CLI prints after one ``ask``.

    ``answer`` is the final free-form text; ``steps`` / ``tool_calls`` /
    ``tokens`` are for diagnostics (and future billing when we add
    managed mode). ``error`` is set when the loop ended before the LLM
    produced an answer — either ``max_steps_exceeded`` or an API error.
    """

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
    """Pull per-turn token counts off an Anthropic ``messages.create`` reply.

    The SDK returns a ``.usage`` object with ``.input_tokens`` etc. as
    ints. Cache stats are missing on older model revs so we default to
    0 rather than erroring. Mutates ``res`` in place — the loop keeps
    one :class:`ChatResult` across every turn so a late failure still
    carries partial accounting into the final error message.
    """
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
    """Run every ``tool_use`` block the LLM produced in one turn.

    Returns a list of ``tool_result`` dicts ready to be wrapped in the
    next user-role turn. The loop sends those back verbatim.

    Error handling: a dispatcher raise is caught, repackaged into an
    ``isError`` JSON body, and sent as the tool_result's content — the
    LLM reads JSON errors reliably and often recovers; a stack trace
    would just confuse the next turn.
    """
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
    """Issue one ``messages.create`` call; return ``(reply, error_or_None)``.

    Pulled out of :func:`_run_agent_loop` so that the loop body stays
    focused on control flow. Error branch is the common "SDK raise"
    path: rate limit, auth, server. We stringify the exception type +
    message so the CLI shows "api_error: RateLimitError: ..." without
    a traceback.

    Also runs usage accounting on success — one atomic call per turn
    keeps the token totals coherent even if the LLM mid-turn times out.
    """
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
    """Pick the answer we actually show the user.

    Priority: non-empty text blocks from the LLM's last turn → joined
    with blank lines. Fallback: last transcript entry (so the user isn't
    staring at an empty answer when the model errored out mid-synthesis).
    Returns ``""`` only when the LLM produced nothing at all — the
    caller surfaces that via ``res.error``.
    """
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
    """Drive Claude through tool_use ↔ tool_result until it stops calling tools.

    Lifted-and-adapted from :func:`scripts.bench.llm_run._run_agent_loop`.
    Key differences from the bench version:

    * No ``submit_answer`` sentinel. The chat ends when the LLM returns
      a turn with zero ``tool_use`` blocks — its final text IS the answer.
    * Full per-step transcript on the result (bench kept last 12 only).
    * ``args`` arrives as a plain dict so tests can skip importing anthropic.
    * Three helpers absorb the per-turn boilerplate (``_one_llm_turn``,
      ``_execute_tool_uses``, ``_assemble_final_answer``) so this
      function stays focused on control flow: step budget, break
      conditions, final-answer assembly.

    Pure w.r.t. module state: no globals, no files, no network outside
    the Anthropic SDK call.
    """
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


# --------------------------------------------------------------------------- #
# Top-level ``ask``                                                           #
# --------------------------------------------------------------------------- #


RepoSpec = Tuple[Optional[str], str]  # (name_or_None, absolute_path)


def _scan_repos_into_active_graph(repos: Sequence[RepoSpec]) -> Tuple[Any, Any]:
    """Scan every repo into a fresh graph, bind it to the active contextvar.

    Returns ``(graph, token)``; the caller MUST pass ``token`` back to
    :func:`evariste.graph.model.reset_active_graph` in a ``finally`` so the
    binding doesn't leak into a subsequent request / test. We mirror
    the gateway's pattern exactly — a bug in binding here would be a
    bug there too, and the symmetry makes it easier to spot.

    Single-repo special case: when ``repos == [(None, path)]`` we scan
    without a ``repo=`` prefix, so node ids are identical to what a
    plain ``evariste audit`` or ``evariste view`` would produce. Multi-
    repo requires every entry to carry a name — otherwise two trees
    could collide on the same ``utils.helper`` id.
    """
    from evariste.graph.model import Graph, set_active_graph
    from evariste.scanner.engine import scan as _scan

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
    """Make an :class:`evariste.mcp.context.Context` for in-process tool handlers.

    We populate ``source_path`` with the primary (first) repo path so
    tools that resolve relative file references (``audit``, ``excerpt``)
    have a sane root. Runtime fields stay ``None`` — this is a one-shot
    static-only chat; a user wanting runtime data runs ``evariste mcp
    --server ...`` under a hosted-with-events gateway.
    """
    from evariste.mcp.context import Context

    return Context(
        source_path=primary_path,
        server_url=None,
        auth_token=None,
    )


def parse_repo_spec(raw: str) -> RepoSpec:
    """Parse ``name:path`` or ``path`` into a :data:`RepoSpec` tuple.

    Rules:

    * ``foo:/abs/path`` → ``("foo", "/abs/path")`` (multi-repo mode).
    * ``./relative`` (no colon) → ``(None, "./relative")`` (single-repo).
    * ``foo:`` (empty path) → :class:`ChatConfigError`.
    * ``:bar`` (empty name) → treated as single-repo with path ``":bar"``,
      which almost certainly doesn't exist and will fail at scan time
      with a clear message. We don't try to be clever here.

    The ``name`` becomes the node-id prefix (``foo::module.func``) via
    :func:`evariste.scanner.engine._apply_repo_namespace`, so pick something
    short and filesystem-safe.
    """
    raw = raw.strip()
    if not raw:
        raise ChatConfigError("empty --repos entry")
    # Windows absolute paths (``C:\foo``) use a colon too; disambiguate by
    # requiring the name to be 2–32 chars with no slashes. A single char
    # like ``C`` is almost certainly a drive letter, not a repo name, so
    # we fall through to the single-repo path in that case. Repo names of
    # length 2+ (``api``, ``web``, ``db``, …) are the common case.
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
    """Scan ``repos``, drive one agent turn, return the answer.

    ``client`` is an optional pre-built Anthropic client — tests pass a
    stub to drive the loop without hitting the network. Production
    callers (the CLI) leave it ``None`` and we construct a real one
    from the BYOK key.

    This function owns the active-graph lifecycle: it binds the scanned
    graph into the contextvar, runs the loop, and unbinds in a
    ``finally``. If anything downstream touches ``current_graph()`` after
    this returns, it sees the module-level singleton again — the
    binding does not leak across calls.
    """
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

    from evariste.graph.model import reset_active_graph

    graph, token = _scan_repos_into_active_graph(repos)
    try:
        ctx = _build_context(repos[0][1] if repos else None)
        tools = build_tool_catalog(include_runtime=cfg.include_runtime)
        dispatcher = build_dispatcher(ctx, max_tool_bytes=cfg.max_tool_bytes)
        from evariste.agent.recall import recall_card_safe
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
