"""The streamed Messages reply is rebuilt and relayed as it arrives."""
from __future__ import annotations

import asyncio
import json

import httpx

from evariste.services.agent_providers import complete_anthropic

_EVENTS = [
    {"type": "message_start", "message": {"usage": {"input_tokens": 42}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Need the "}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "entry point."}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Reading main."}},
    {"type": "content_block_stop", "index": 1},
    {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {}}},
    {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{\"path\": \"app/"}},
    {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "main.py\"}"}},
    {"type": "content_block_stop", "index": 2},
    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 17}},
    {"type": "message_stop"},
]


def _sse() -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in _EVENTS).encode()


def test_stream_rebuilds_tool_call_thinking_and_usage() -> None:
    sent: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return httpx.Response(200, content=_sse(), headers={"content-type": "text/event-stream"})

    deltas: list = []

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await complete_anthropic(
                client=client, model="claude-haiku-5-5",
                messages=[{"role": "user", "content": "go"}], tools=[],
                api_key="sk-ant-test", reasoning="low",
                on_delta=lambda kind, text: deltas.append((kind, text)),
            )

    text, calls, usage = asyncio.run(run())
    assert sent["stream"] is True
    assert sent["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert text is None
    assert calls[0]["name"] == "read_file"
    assert calls[0]["arguments"] == {"path": "app/main.py"}
    kept = calls[0]["thinking_blocks"][0]
    assert kept["thinking"] == "Need the entry point." and kept["signature"] == "sig"
    assert usage == {"input_tokens": 42, "output_tokens": 17, "cache_read_tokens": 0, "cache_write_tokens": 0}
    assert deltas == [("thinking", "Need the "), ("thinking", "entry point."), ("text", "Reading main.")]


def test_the_conversation_is_cached_between_rounds() -> None:
    sent: dict = {}
    events = [dict(e) for e in _EVENTS]
    events[0] = {"type": "message_start", "message": {"usage": {
        "input_tokens": 50, "cache_read_input_tokens": 9000, "cache_creation_input_tokens": 400,
    }}}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await complete_anthropic(
                client=client, model="claude-opus-5-5",
                messages=[
                    {"role": "system", "content": "protocol"},
                    {"role": "user", "content": "go"},
                ],
                tools=[{"type": "function", "function": {"name": "recall", "parameters": {"type": "object"}}}],
                api_key="sk-ant-test",
            )

    _, _, usage = asyncio.run(run())
    eph = {"type": "ephemeral"}
    assert sent["tools"][-1]["cache_control"] == eph
    assert sent["system"] == [{"type": "text", "text": "protocol", "cache_control": eph}]
    assert sent["messages"][-1]["content"] == [{"type": "text", "text": "go", "cache_control": eph}]
    assert usage == {
        "input_tokens": 9450, "output_tokens": 17,
        "cache_read_tokens": 9000, "cache_write_tokens": 400,
    }

    from evariste.services.pricing import call_cost
    # Opus 5.5 at $4/M in: 50 fresh + 9000 × 0.1 + 400 × 1.25 = 1450 billed tokens.
    assert abs(call_cost("claude-opus-5-5", 9450, 0, 9000, 400) - 1450 * 4 / 1_000_000) < 1e-12


def test_http_error_keeps_the_body() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await complete_anthropic(
                client=client, model="claude-haiku-5-5",
                messages=[{"role": "user", "content": "go"}], tools=[], api_key="sk-ant-test",
            )

    try:
        asyncio.run(run())
    except httpx.HTTPStatusError as e:
        assert "bad request" in e.response.text
    else:
        raise AssertionError("expected HTTPStatusError")


def test_an_account_without_credit_is_named() -> None:
    from evariste.api.routers.agent_gateway import _out_of_credit

    anthropic = ('{"type":"error","error":{"type":"invalid_request_error","message":"Your credit '
                 'balance is too low to access the Anthropic API."}}')
    openai = '{"error":{"code":"insufficient_quota","message":"You exceeded your current quota"}}'
    assert _out_of_credit(anthropic) and _out_of_credit(openai)
    assert not _out_of_credit('{"error":{"message":"bad request"}}')
