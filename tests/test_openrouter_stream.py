"""A hosted turn on OpenRouter: the streamed reply is rebuilt, relayed as it
arrives, and carries the cost OpenRouter states."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from evariste.services.agent_providers import complete_openai

_CHUNKS = [
    {"choices": [{"delta": {"reasoning": "Need the ", "reasoning_details": [
        {"type": "reasoning.text", "index": 0, "text": "Need the ", "format": "anthropic-claude-v1"}]}}]},
    {"choices": [{"delta": {"reasoning": "entry point.", "reasoning_details": [
        {"type": "reasoning.text", "index": 0, "text": "entry point.", "signature": "sig"}]}}]},
    {"choices": [{"delta": {"content": "Reading main."}}]},
    {"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "call_1", "type": "function",
         "function": {"name": "read_file", "arguments": "{\"path\": \"app/"}}]}}]},
    {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "main.py\"}"}}]}}]},
    {"choices": [], "usage": {"prompt_tokens": 42, "completion_tokens": 17, "cost": 0.00031}},
]


def _sse(chunks: list) -> bytes:
    body = ": OPENROUTER PROCESSING\n\n" + "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    return (body + "data: [DONE]\n\n").encode()


def _run(chunks: list, sent: dict, deltas: list, **kwargs):
    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        sent["url"] = str(request.url)
        return httpx.Response(200, content=_sse(chunks), headers={"content-type": "text/event-stream"})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await complete_openai(
                client=client, model="anthropic/claude-sonnet-5.5",
                messages=[{"role": "user", "content": "go"}], tools=[],
                api_key="sk-or-test", base_url="https://openrouter.ai/api/v1",
                on_delta=lambda kind, text: deltas.append((kind, text)),
                openrouter=True, **kwargs)

    return asyncio.run(run())


def test_stream_rebuilds_tool_call_reasoning_and_cost() -> None:
    sent: dict = {}
    deltas: list = []
    text, calls, usage = _run(_CHUNKS, sent, deltas, reasoning="low")
    assert sent["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert sent["stream"] is True and sent["usage"] == {"include": True}
    assert sent["reasoning"] == {"effort": "low"} and "reasoning_effort" not in sent
    assert text is None
    assert calls[0]["id"] == "call_1" and calls[0]["name"] == "read_file"
    assert calls[0]["arguments"] == {"path": "app/main.py"}
    # The reasoning pieces are one block again, to send back with the tool result.
    assert calls[0]["reasoning_details"] == [{
        "type": "reasoning.text", "index": 0, "text": "Need the entry point.",
        "format": "anthropic-claude-v1", "signature": "sig"}]
    assert usage == {"input_tokens": 42, "output_tokens": 17, "cost_usd": 0.00031}
    assert deltas == [("thinking", "Need the "), ("thinking", "entry point."), ("text", "Reading main.")]


def test_a_plain_answer_streams_as_text() -> None:
    sent: dict = {}
    deltas: list = []
    chunks = [{"choices": [{"delta": {"content": "It prints "}}]},
              {"choices": [{"delta": {"content": "hello."}}]},
              {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 4, "cost": 0.0}}]
    text, calls, usage = _run(chunks, sent, deltas, temperature=0.2)
    assert (text, calls) == ("It prints hello.", [])
    assert sent["temperature"] == 0.2 and "reasoning" not in sent
    assert usage["cost_usd"] == 0.0
    assert deltas == [("text", "It prints "), ("text", "hello.")]


def test_an_error_inside_the_stream_is_raised() -> None:
    chunks = [{"choices": [{"delta": {"content": "half"}}]},
              {"error": {"code": 502, "message": "provider overloaded"}}]
    with pytest.raises(httpx.HTTPStatusError, match="provider overloaded"):
        _run(chunks, {}, [])
