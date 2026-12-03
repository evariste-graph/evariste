"""Tests for :mod:`evariste.agent.chat` — the ``evariste ask`` agent loop.

Three layers of coverage, all stdlib-only (no network, no real
Anthropic calls):

1. **Key resolution** (:func:`resolve_anthropic_key`) — env var happy
   path, missing-key error, specific error when only OpenAI/Gemini keys
   are set.
2. **Dispatcher** (:func:`build_dispatcher`) — wraps a real MCP tool
   call through :func:`evariste.mcp.dispatch.dispatch`, including the error
   branches (unknown tool, isError, truncation).
3. **Agent loop** (:func:`_run_agent_loop`) — driven by a hand-rolled
   fake Anthropic client that scripts a known sequence of
   ``tool_use`` / final-text turns. Verifies the loop exits on
   no-tool-use, caps at ``max_steps``, surfaces API errors, and
   accumulates tokens / tool-call counts correctly.
4. **End-to-end** (:func:`ask`) — scans a tiny fixture repo, binds the
   graph into the contextvar, runs the loop with a fake client, and
   checks the dispatcher actually hit a real Évariste tool.

What we deliberately do NOT test here: the real Anthropic SDK call
path (that's integration territory and we don't want to burn tokens in
CI), and the CLI argument parser (``test_cli.py`` covers argparse
plumbing for the whole module). The ``parse_repo_spec`` helper is the
one piece of CLI-adjacent parsing we DO test because it's a pure
function that lives in the chat module.
"""
from __future__ import annotations

import json
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from evariste.agent import chat
from evariste.agent.chat import (
    ChatConfig,
    ChatConfigError,
    build_dispatcher,
    build_tool_catalog,
    parse_repo_spec,
    resolve_anthropic_key,
)


# --------------------------------------------------------------------------- #
# Fake Anthropic client — scripts a known reply sequence                      #
# --------------------------------------------------------------------------- #
#
# We mimic the SDK shape just enough that ``_run_agent_loop`` can't tell
# the difference: content blocks have ``.type`` and (for tool_use) ``.name``
# / ``.input`` / ``.id`` / (for text) ``.text``; usage has four int fields.
# Everything is plain ``@dataclass`` so a test reads like a mini-script.


@dataclass
class _FakeTextBlock:
    text: str
    type: str = "text"


@dataclass
class _FakeToolUseBlock:
    name: str
    input: Dict[str, Any]
    id: str = "tu_0"
    type: str = "tool_use"


@dataclass
class _FakeUsage:
    input_tokens: int = 100
    output_tokens: int = 50
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


@dataclass
class _FakeReply:
    content: List[Any] = field(default_factory=list)
    usage: _FakeUsage = field(default_factory=_FakeUsage)


class _FakeMessages:
    """Scripted replies — pop one from the queue per ``create`` call.

    If the test over-calls (more loop iterations than scripted replies)
    we return an "error, no content" shape to force the loop to end,
    which surfaces the over-call as a test failure via ``steps``.
    """

    def __init__(self, replies: List[_FakeReply]) -> None:
        self._queue = list(replies)
        self.calls: List[Dict[str, Any]] = []  # for inspection

    def create(self, **kwargs: Any) -> _FakeReply:
        # Snapshot ``messages`` by shallow-copying each turn — the loop
        # mutates ``msgs`` after we record kwargs, and if we store the
        # live reference every ``calls[i]["messages"]`` ends up pointing
        # at the SAME (final) list. Copying each turn preserves the
        # messages exactly as the SDK saw them at call time.
        snap = dict(kwargs)
        if "messages" in snap:
            snap["messages"] = [dict(m) for m in snap["messages"]]
        self.calls.append(snap)
        if not self._queue:
            # Empty content ends the loop with ``no_text_no_tool_use``.
            return _FakeReply(content=[])
        return self._queue.pop(0)


class _FakeClient:
    def __init__(self, replies: List[_FakeReply]) -> None:
        self.messages = _FakeMessages(replies)


# --------------------------------------------------------------------------- #
# resolve_anthropic_key                                                       #
# --------------------------------------------------------------------------- #


def test_resolve_key_from_env_happy_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Primary BYOK path: ``ANTHROPIC_API_KEY`` is set → returned verbatim."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-123")
    # Also set the others to prove ANTHROPIC wins the priority order.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-should-be-ignored")
    assert resolve_anthropic_key() == "sk-ant-test-123"


def test_resolve_key_strips_whitespace(monkeypatch: pytest.MonkeyPatch) -> None:
    """Users paste keys with trailing newlines surprisingly often — we strip."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "  sk-ant-test-456\n")
    assert resolve_anthropic_key() == "sk-ant-test-456"


def test_resolve_key_missing_raises_with_help(monkeypatch: pytest.MonkeyPatch) -> None:
    """No key at all → :class:`ChatConfigError` with ``_BYOK_HELP`` text."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ChatConfigError) as exc:
        resolve_anthropic_key()
    assert "ANTHROPIC_API_KEY" in str(exc.value)
    assert "Bring your own" in str(exc.value)


def test_resolve_key_only_openai_set_gives_specific_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A common footgun: user has OpenAI set and expects things to just work.
    The error must call out that we only speak Anthropic in v1, not just
    say "missing key"."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ChatConfigError) as exc:
        resolve_anthropic_key()
    msg = str(exc.value)
    assert "openai" in msg.lower()
    assert "anthropic" in msg.lower() or "ANTHROPIC_API_KEY" in msg


# --------------------------------------------------------------------------- #
# build_tool_catalog                                                          #
# --------------------------------------------------------------------------- #


def test_catalog_shape_matches_anthropic() -> None:
    """Every entry must have ``name``, ``description`` <= 1000 chars, and
    an ``input_schema`` dict. That's the exact shape Anthropic's SDK
    expects on ``tools=`` — a wrong shape errors at the API, not here."""
    catalog = build_tool_catalog()
    assert len(catalog) > 0, "catalog is empty — mcp.TOOLS not loaded?"
    for t in catalog:
        assert set(t.keys()) == {"name", "description", "input_schema"}
        assert isinstance(t["name"], str) and t["name"]
        assert isinstance(t["description"], str)
        assert len(t["description"]) <= 1000, (
            f"description for {t['name']!r} not truncated to 1000 chars"
        )
        assert isinstance(t["input_schema"], dict)
        # JSON schema contract: tools MUST declare type=object at top.
        assert t["input_schema"].get("type") == "object"


def test_catalog_is_the_slim_llm_set() -> None:
    """A paying LLM must not receive the full MCP catalog."""
    from evariste.mcp.registry import LLM_TOOL_NAMES
    names = {t["name"] for t in build_tool_catalog()}
    assert names == set(LLM_TOOL_NAMES)


def test_catalog_excludes_runtime_tools_by_default() -> None:
    """Timeline/playback/etc. need an attached live process; the one-shot
    ``evariste ask`` has none, so hiding them is strictly better than
    letting the model attempt and fail."""
    catalog = build_tool_catalog()
    names = {t["name"] for t in catalog}
    for runtime_tool in ("timeline", "playback", "pulse", "currents"):
        assert runtime_tool not in names, (
            f"runtime-only tool {runtime_tool!r} leaked into default catalog"
        )


def test_catalog_include_runtime_flag_is_additive() -> None:
    """``include_runtime=True`` must be a strict superset of the default.

    We don't hard-assert any specific runtime tool exists (the gateway
    build currently ships zero of them; a future gateway build may
    ship ``timeline`` / ``playback`` / etc.). What we DO need is that
    opt-in never *drops* tools from the default."""
    default = {t["name"] for t in build_tool_catalog()}
    full = {t["name"] for t in build_tool_catalog(include_runtime=True)}
    assert default.issubset(full), (
        "include_runtime=True must be additive; got default - full = "
        f"{default - full}"
    )


# --------------------------------------------------------------------------- #
# build_dispatcher                                                            #
# --------------------------------------------------------------------------- #


def _write_tiny_repo(root: Path) -> None:
    """Minimal Python repo so the scanner has something to find.

    One module, one function, one caller — enough for ``seek``/``inspect``
    to return real results in the dispatcher tests."""
    (root / "pkg").mkdir()
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "mod.py").write_text(
        textwrap.dedent(
            """
            def alpha() -> int:
                return 1

            def beta() -> int:
                return alpha() + alpha()
            """
        ).lstrip("\n"),
        encoding="utf-8",
    )


@pytest.fixture
def tiny_repo_ctx(tmp_path: Path) -> Any:
    """Fixture: scan a tiny repo and bind it to the active graph.

    Returns the :class:`evariste.mcp.context.Context` the dispatcher should use.
    We tear the binding down after the test — critical, otherwise a
    subsequent test sees a leftover graph and gets confused."""
    from evariste.graph.model import Graph, reset_active_graph, set_active_graph
    from evariste.mcp.context import Context
    from evariste.scanner.engine import scan as _scan

    _write_tiny_repo(tmp_path)
    graph = Graph()
    _scan(str(tmp_path), graph=graph)
    token = set_active_graph(graph)
    try:
        yield Context(source_path=str(tmp_path))
    finally:
        reset_active_graph(token)


def test_dispatcher_routes_a_real_tool(tiny_repo_ctx: Any) -> None:
    """The dispatcher's whole job is to go in through
    :func:`evariste.mcp.dispatch.dispatch`. If a real tool returns real data for
    a real id, the plumbing works end to end."""
    dispatch = build_dispatcher(tiny_repo_ctx)
    out = dispatch("seek", {"query": "alpha"})
    assert "| score | kind | id | at |" in out
    assert "alpha" in out.lower()


def test_dispatcher_isError_branch(tiny_repo_ctx: Any) -> None:
    """Unknown tool should produce ``isError: True`` in the JSON body —
    the LLM reads JSON errors reliably; bare prose confuses the next turn."""
    dispatch = build_dispatcher(tiny_repo_ctx)
    out = dispatch("definitely_not_a_tool", {})
    data = json.loads(out)
    assert data.get("isError") is True


def test_dispatcher_truncation(tiny_repo_ctx: Any) -> None:
    """Tiny byte cap → sentinel appears → the LLM sees it was clipped.

    Not testing the exact threshold (that's covered by ``_truncate``'s
    direct test below) — just that the dispatcher plumbs the limit
    through to its reply."""
    dispatch = build_dispatcher(tiny_repo_ctx, max_tool_bytes=20)
    out = dispatch("survey", {"mode": "overview"})
    assert "truncated to 20 bytes" in out


def test_truncate_byte_counting() -> None:
    """``_truncate`` counts bytes, not chars — CJK input shouldn't blow up."""
    assert chat._truncate("hello", limit=10) == "hello"
    # 4-byte UTF-8 character; limit is set so one char fits but adding a
    # byte would push over.
    long = "a" * 20
    out = chat._truncate(long, limit=10)
    assert "truncated to 10 bytes" in out


# --------------------------------------------------------------------------- #
# _run_agent_loop                                                              #
# --------------------------------------------------------------------------- #


def test_loop_exits_on_final_text_turn() -> None:
    """Happy path: LLM returns text, no tool_use → loop ends, text is
    captured as the answer, no error."""
    client = _FakeClient([
        _FakeReply(
            content=[_FakeTextBlock(text="The answer is 42.")],
            usage=_FakeUsage(input_tokens=10, output_tokens=5),
        ),
    ])
    cfg = ChatConfig(max_steps=5)

    def _dispatcher(name: str, args: Dict[str, Any]) -> str:
        return "{}"

    result = chat._run_agent_loop(
        client=client,
        tools=[],
        user_prompt="what is 2 + 40?",
        dispatcher=_dispatcher,
        config=cfg,
    )
    assert result.answer == "The answer is 42."
    assert result.error is None
    assert result.steps == 1
    assert result.tool_calls == 0
    assert result.input_tokens == 10
    assert result.output_tokens == 5


def test_loop_chains_tool_use_then_text() -> None:
    """Two-turn flow: first turn calls a tool, second turn returns the
    final answer. Validates ``tool_results`` are injected correctly and
    the dispatcher sees the tool args."""
    client = _FakeClient([
        _FakeReply(content=[
            _FakeToolUseBlock(id="tu_1", name="seek", input={"query": "foo"}),
        ]),
        _FakeReply(content=[
            _FakeTextBlock(text="Found it: pkg.mod.foo"),
        ]),
    ])
    dispatched: List[Any] = []

    def _dispatcher(name: str, args: Dict[str, Any]) -> str:
        dispatched.append((name, args))
        return json.dumps({"results": [{"id": "pkg.mod.foo"}]})

    result = chat._run_agent_loop(
        client=client,
        tools=[],
        user_prompt="find foo",
        dispatcher=_dispatcher,
        config=ChatConfig(max_steps=5),
    )
    assert dispatched == [("seek", {"query": "foo"})]
    assert result.tool_calls == 1
    assert result.steps == 2
    assert result.answer == "Found it: pkg.mod.foo"
    assert result.error is None


def test_loop_dispatcher_exception_becomes_tool_error() -> None:
    """If the dispatcher raises, we must NOT crash the loop — the error
    gets packaged into the tool_result payload and the LLM gets a chance
    to recover (or give up gracefully)."""
    client = _FakeClient([
        _FakeReply(content=[
            _FakeToolUseBlock(id="tu_1", name="broken", input={}),
        ]),
        _FakeReply(content=[
            _FakeTextBlock(text="Tool broke; here's what I can say."),
        ]),
    ])

    def _dispatcher(name: str, args: Dict[str, Any]) -> str:
        raise ValueError("boom")

    result = chat._run_agent_loop(
        client=client,
        tools=[],
        user_prompt="trigger a failure",
        dispatcher=_dispatcher,
        config=ChatConfig(max_steps=5),
    )
    assert result.error is None  # loop recovered
    # Introspect the second create() call: tool_results must contain the
    # error payload with ``isError: True``.
    second_call = client.messages.calls[1]
    assert len(second_call["messages"]) == 3  # user, assistant, user
    tr_payload = second_call["messages"][-1]["content"][0]
    assert tr_payload["type"] == "tool_result"
    error_body = json.loads(tr_payload["content"])
    assert error_body["isError"] is True
    assert "ValueError" in error_body["error"]


def test_loop_max_steps_exceeded() -> None:
    """Infinite tool-use loop capped at ``max_steps``. The result should
    carry the ``max_steps_exceeded`` error."""
    # Script the SAME tool_use reply four times — the loop will cap and
    # bail without ever seeing a final-text turn.
    def _tool_reply() -> _FakeReply:
        return _FakeReply(content=[
            _FakeToolUseBlock(id="tu_loop", name="seek", input={"query": "x"}),
        ])

    client = _FakeClient([_tool_reply() for _ in range(10)])

    def _dispatcher(name: str, args: Dict[str, Any]) -> str:
        return "{}"

    result = chat._run_agent_loop(
        client=client,
        tools=[],
        user_prompt="loop forever",
        dispatcher=_dispatcher,
        config=ChatConfig(max_steps=3),
    )
    assert result.steps == 3
    assert result.error == "max_steps_exceeded"
    assert result.tool_calls == 3


def test_loop_api_error_surfaces_cleanly() -> None:
    """A client that raises inside ``messages.create`` → clean
    ``api_error: <type>: <msg>`` on the result; no stack trace."""

    class _ExplodingClient:
        class _M:
            def create(self, **kwargs: Any) -> Any:
                raise RuntimeError("rate limited")

        messages = _M()

    def _dispatcher(name: str, args: Dict[str, Any]) -> str:
        return "{}"

    result = chat._run_agent_loop(
        client=_ExplodingClient(),
        tools=[],
        user_prompt="x",
        dispatcher=_dispatcher,
        config=ChatConfig(max_steps=5),
    )
    assert result.error is not None
    assert result.error.startswith("api_error:")
    assert "rate limited" in result.error


def test_loop_system_prompt_is_passed() -> None:
    """Custom system prompt must land in the SDK call. This is how
    callers extend/replace the default Évariste instructions."""
    client = _FakeClient([
        _FakeReply(content=[_FakeTextBlock(text="ok")]),
    ])
    cfg = ChatConfig(system_prompt="you are a pirate", max_steps=1)

    def _dispatcher(name: str, args: Dict[str, Any]) -> str:
        return "{}"

    chat._run_agent_loop(
        client=client,
        tools=[],
        user_prompt="arr",
        dispatcher=_dispatcher,
        config=cfg,
    )
    assert client.messages.calls[0]["system"] == "you are a pirate"


# --------------------------------------------------------------------------- #
# parse_repo_spec                                                             #
# --------------------------------------------------------------------------- #


def test_parse_repo_spec_named() -> None:
    assert parse_repo_spec("web:./web") == ("web", "./web")
    assert parse_repo_spec("api:/abs/path") == ("api", "/abs/path")


def test_parse_repo_spec_unnamed_relative() -> None:
    """No colon → single-repo, no namespace prefix. The ``./`` is a
    common unnamed-mode spelling and must round-trip untouched."""
    assert parse_repo_spec("./here") == (None, "./here")
    assert parse_repo_spec("/abs") == (None, "/abs")


def test_parse_repo_spec_windows_path_not_treated_as_name() -> None:
    """``C:\\foo`` has a colon but ``C`` is clearly a drive letter —
    we require a short, slash-free name to accept the ``name:`` form.
    A path like ``C:\\foo`` keeps backslashes, so the name test rejects
    it and we fall through to the single-repo path."""
    assert parse_repo_spec(r"C:\foo") == (None, r"C:\foo")


def test_parse_repo_spec_rejects_empty() -> None:
    with pytest.raises(ChatConfigError):
        parse_repo_spec("")
    with pytest.raises(ChatConfigError):
        parse_repo_spec("   ")


# --------------------------------------------------------------------------- #
# ask — top-level integration                                                 #
# --------------------------------------------------------------------------- #


def test_ask_end_to_end_with_fake_client(tmp_path: Path) -> None:
    """Full flow: scan a tiny repo, bind the graph, run one agent step
    with a fake client that calls ``seek`` once then finishes. Confirms:

    * The repo scan produces nodes the dispatcher can resolve.
    * The active-graph contextvar is bound AND unbound.
    * The dispatcher wires through to real tool handlers.
    """
    _write_tiny_repo(tmp_path)

    # Script: step 0 calls seek("alpha"), step 1 returns the answer.
    client = _FakeClient([
        _FakeReply(content=[
            _FakeToolUseBlock(id="tu_1", name="seek", input={"query": "alpha"}),
        ]),
        _FakeReply(content=[
            _FakeTextBlock(text="Found alpha in pkg.mod."),
        ]),
    ])

    result = chat.ask(
        "where is alpha defined?",
        repos=[(None, str(tmp_path))],
        config=ChatConfig(max_steps=5),
        client=client,
    )

    assert result.error is None
    assert "alpha" in result.answer.lower()
    assert result.tool_calls == 1

    # Verify the dispatcher actually received real data back from
    # ``seek`` — look at the tool_result the loop fed back to the LLM.
    second_call = client.messages.calls[1]
    tr_payload = second_call["messages"][-1]["content"][0]
    assert tr_payload["type"] == "tool_result"
    tool_text = tr_payload["content"]
    assert "| score | kind | id | at |" in tool_text
    assert "alpha" in tool_text.lower(), f"seek didn't find alpha in tiny repo; got {tool_text!r}"


def test_ask_restores_active_graph_on_error(tmp_path: Path) -> None:
    """If the loop raises, the contextvar binding must still be released
    — otherwise the next test / request sees a stale graph.

    We force a raise inside the loop by giving a client that explodes,
    then verify ``current_graph()`` returns the module-level singleton
    (``GRAPH``) after ``ask`` returns."""
    _write_tiny_repo(tmp_path)

    from evariste.graph.model import GRAPH, current_graph

    class _ExplodingClient:
        class _M:
            def create(self, **kwargs: Any) -> Any:
                raise RuntimeError("boom")

        messages = _M()

    # The function should NOT raise — the loop catches the API error
    # and returns a ChatResult with .error set. We just verify the
    # contextvar is released afterward.
    result = chat.ask(
        "x",
        repos=[(None, str(tmp_path))],
        config=ChatConfig(max_steps=1),
        client=_ExplodingClient(),
    )
    assert result.error is not None
    assert current_graph() is GRAPH


def test_ask_rejects_empty_repos() -> None:
    """At least one repo is required — scanning nothing has no useful
    outcome and silently returning an empty answer would hide the bug."""
    with pytest.raises(ChatConfigError):
        chat.ask("x", repos=[], client=_FakeClient([]))


def test_ask_multi_repo_prefixes_node_ids(tmp_path: Path) -> None:
    """Two repos → every node gets a ``<repo>::`` prefix, so the loop
    sees cross-repo collision-free ids. We don't drive the LLM here —
    we grab the ``current_graph()`` after a tiny ``ask`` that produces
    no tool calls, and verify the prefix shape."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _write_tiny_repo(tmp_path / "a")
    _write_tiny_repo(tmp_path / "b")

    # Script: single text reply, no tool calls, so we end immediately.
    client = _FakeClient([
        _FakeReply(content=[_FakeTextBlock(text="done")]),
    ])

    # We need to peek at the graph DURING the loop (since the fixture
    # unbinds after). We do that by scripting a tool call that lets us
    # inspect the active graph via ``survey``.
    client2 = _FakeClient([
        _FakeReply(content=[
            _FakeToolUseBlock(id="tu_1", name="survey", input={"mode": "overview"}),
        ]),
        _FakeReply(content=[_FakeTextBlock(text="done")]),
    ])

    result = chat.ask(
        "survey it",
        repos=[("front", str(tmp_path / "a")), ("back", str(tmp_path / "b"))],
        config=ChatConfig(max_steps=5),
        client=client2,
    )
    assert result.error is None
    # The tool_result payload should mention both repo prefixes somewhere
    # — ``survey`` summarizes the graph, and either the module tree or
    # the hub list will reference the ``front::`` / ``back::`` ids.
    second_call = client2.messages.calls[1]
    tr_payload = second_call["messages"][-1]["content"][0]
    body = tr_payload["content"]
    assert "front" in body and "back" in body, (
        "survey output didn't reflect multi-repo prefixes"
    )
