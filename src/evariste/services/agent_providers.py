"""Minimal multi-vendor LLM HTTP clients for :mod:`agent_gateway`.

Each function speaks **one** provider's REST API via ``httpx`` — no heavy
SDKs in the gateway image.  Request / response shapes are normalized to:

* ``text`` — assistant string when the model is done (no tool calls).
* ``tool_calls`` — list of ``{"id", "name", "arguments"}`` when the model
  wants Évariste tools executed.

Callers maintain conversation state in **OpenAI chat format** (including
``tool`` / ``tool_calls`` roles) and pass the same list to every round;
provider-specific conversion happens inside each implementation.

BYOK keys are **never** logged and should **never** be persisted — they are
forwarded straight to the vendor's API for that HTTP request only.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

# OpenAI-style tool definitions (same shape we need for OpenRouter/Azure).
ToolSpec = Dict[str, Any]
# ``on_delta("thinking" | "text", chunk)`` while a reply streams in.
OnDelta = Callable[[str, str], None]


def mcp_tools_to_openai_specs(
    tools: List[Any],
    *,
    names: Optional[Any] = None,
    desc_cap: Optional[int] = None,
) -> List[ToolSpec]:
    """Convert :class:`evariste.mcp.registry.Tool` instances to OpenAI ``tools`` JSON.

    ``names`` restricts the catalog (the BYOK path must stay small).
    Descriptions cap at :data:`evariste.mcp.registry.LLM_DESC_CAP` so we do not
    bill eight kilobytes of docstring per tool per round.
    """
    from evariste.mcp.registry import LLM_DESC_CAP

    cap = LLM_DESC_CAP if desc_cap is None else desc_cap
    want = set(names) if names is not None else None
    out: List[ToolSpec] = []
    for t in tools:
        if want is not None and t.name not in want:
            continue
        out.append({
            "type": "function",
            "function": {
                "name": t.name,
                "description": (t.description or "")[:cap],
                "parameters": t.input_schema,
            },
        })
    return out


def llm_tool_specs(tools: Optional[List[Any]] = None) -> List[ToolSpec]:
    """The catalog a paying LLM customer actually gets."""
    from evariste.mcp.registry import LLM_TOOL_NAMES, TOOLS
    return mcp_tools_to_openai_specs(tools or TOOLS, names=LLM_TOOL_NAMES)


def sanitize_openai_messages(raw: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Strip extra keys OpenAI rejects (e.g. ``name`` on tool rows), and turn
    a message's ``media`` into ``image_url`` / ``file`` content parts."""
    out: List[Dict[str, Any]] = []
    for m in raw:
        if m.get("role") == "tool":
            out.append({
                "role": "tool",
                "tool_call_id": m["tool_call_id"],
                "content": m.get("content", ""),
            })
            continue
        mm = {k: v for k, v in m.items() if k not in ("name", "media")}
        if m.get("media"):
            mm["content"] = [{"type": "text", "text": m.get("content") or ""}] + [
                _openai_media(x) for x in m["media"]]
        out.append(mm)
    return out


def _data_url(media: Dict[str, str]) -> str:
    return f"data:{media['mime']};base64,{media['data']}"


def _openai_media(media: Dict[str, str]) -> Dict[str, Any]:
    if media.get("kind") == "pdf":
        return {"type": "file", "file": {"filename": media.get("name") or "file.pdf",
                                         "file_data": _data_url(media)}}
    return {"type": "image_url", "image_url": {"url": _data_url(media)}}


def _anthropic_media(media: Dict[str, str]) -> Dict[str, Any]:
    return {"type": "document" if media.get("kind") == "pdf" else "image",
            "source": {"type": "base64", "media_type": media["mime"], "data": media["data"]}}


def _gemini_media(media: Dict[str, str]) -> Dict[str, Any]:
    return {"inline_data": {"mime_type": media["mime"], "data": media["data"]}}


def _anthropic_tools(openai_tools: List[ToolSpec]) -> List[Dict[str, Any]]:
    decl = []
    for x in openai_tools:
        fn = x["function"]
        decl.append({
            "name": fn["name"],
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters", {"type": "object"}),
        })
    return decl


REASONING_LEVELS = ("low", "medium", "high")
GEMINI_THINKING_BUDGET = {"low": 1024, "medium": 8192, "high": 24576}


def _openai_history_to_anthropic(
    messages: List[Dict[str, Any]],
) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Split optional leading ``system`` from the rest for Anthropic."""
    system: Optional[str] = None
    rest: List[Dict[str, Any]] = []
    for m in messages:
        if m["role"] == "system" and system is None:
            c = m.get("content")
            system = c if isinstance(c, str) else json.dumps(c)
            continue
        rest.append(m)
    # Anthropic expects alternating user/assistant; merge consecutive
    # tool results into one user block with multiple tool_result parts.
    anth_msgs: List[Dict[str, Any]] = []
    i = 0
    while i < len(rest):
        m = rest[i]
        if m["role"] == "user":
            if m.get("media"):
                content = [{"type": "text", "text": m.get("content") or ""}] + [
                    _anthropic_media(x) for x in m["media"]]
                anth_msgs.append({"role": "user", "content": content})
            else:
                anth_msgs.append({"role": "user", "content": m.get("content", "")})
            i += 1
        elif m["role"] == "assistant":
            content: List[Dict[str, Any]] = list(m.get("thinking_blocks") or [])
            c = m.get("content")
            if c:
                content.append({"type": "text", "text": c})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw) if isinstance(raw, str) else raw
                except json.JSONDecodeError:
                    args = {}
                content.append({
                    "type": "tool_use",
                    "id": tc.get("id") or str(uuid.uuid4()),
                    "name": fn.get("name", ""),
                    "input": args if isinstance(args, dict) else {},
                })
            anth_msgs.append({"role": "assistant", "content": content})
            i += 1
        elif m["role"] == "tool":
            # Batch consecutive tool rows into one Anthropic user message.
            parts: List[Dict[str, Any]] = []
            while i < len(rest) and rest[i]["role"] == "tool":
                tm = rest[i]
                parts.append({
                    "type": "tool_result",
                    "tool_use_id": tm["tool_call_id"],
                    "content": tm.get("content", ""),
                })
                i += 1
            anth_msgs.append({"role": "user", "content": parts})
        else:
            i += 1
    return system, anth_msgs


def parse_provider_usage(payload: Dict[str, Any]) -> Dict[str, int]:
    """Normalize the token counts a BYOK response already paid for.

    OpenAI chat completions report ``usage.prompt_tokens`` and
    ``usage.completion_tokens``. Anthropic reports ``input_tokens``
    and ``output_tokens``; cache read and cache creation are part of
    the prompt the next round replaces, so they are folded into the
    input count. Gemini reports ``usageMetadata.promptTokenCount``
    and ``candidatesTokenCount``. A body with no usage block is
    zeros — the caller then records no saving.
    """
    usage = payload.get("usage")
    if isinstance(usage, dict):
        if "input_tokens" in usage or "output_tokens" in usage:
            cache_read = int(usage.get("cache_read_input_tokens") or 0)
            cache_write = int(usage.get("cache_creation_input_tokens") or 0)
            return {
                "input_tokens": int(usage.get("input_tokens") or 0) + cache_read + cache_write,
                "output_tokens": int(usage.get("output_tokens") or 0),
                # Parts of ``input_tokens``, priced differently.
                "cache_read_tokens": cache_read,
                "cache_write_tokens": cache_write,
            }
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        if prompt or completion:
            out: Dict[str, Any] = {"input_tokens": prompt, "output_tokens": completion}
            # OpenRouter states what the call cost, in USD; billing uses it as is.
            if isinstance(usage.get("cost"), (int, float)):
                out["cost_usd"] = float(usage["cost"])
            return out
        total = int(usage.get("total_tokens") or 0)
        if total:
            return {"input_tokens": total, "output_tokens": 0}
    meta = payload.get("usageMetadata")
    if isinstance(meta, dict):
        return {
            "input_tokens": int(meta.get("promptTokenCount") or 0),
            "output_tokens": int(meta.get("candidatesTokenCount") or 0),
        }
    return {"input_tokens": 0, "output_tokens": 0}


def _merge_reasoning(parts: List[Dict[str, Any]], chunk: Dict[str, Any]) -> None:
    """Fold one streamed ``reasoning_details`` chunk into ``parts``: chunks
    with the same index are one block whose text arrives in pieces."""
    idx = chunk.get("index")
    block = next((p for p in parts if p.get("index") == idx and p.get("type") == chunk.get("type")), None)
    if block is None or idx is None:
        parts.append(dict(chunk))
        return
    for k, v in chunk.items():
        if k in ("text", "summary", "data") and isinstance(v, str):
            block[k] = (block.get(k) or "") + v
        elif v is not None:
            block[k] = v


async def _read_openai_stream(
    resp: httpx.Response, on_delta: Optional[OnDelta],
) -> Dict[str, Any]:
    """Rebuild a chat completion from its server-sent events (OpenRouter).

    Text and reasoning deltas go to ``on_delta(kind, text)`` as they arrive;
    the returned dict has the non-streamed shape (``choices`` + ``usage``).
    """
    text: List[str] = []
    calls: Dict[int, Dict[str, Any]] = {}
    reasoning: List[Dict[str, Any]] = []
    usage: Dict[str, Any] = {}
    async for line in resp.aiter_lines():
        if not line.startswith("data:"):
            continue  # blank lines and ``: OPENROUTER PROCESSING`` keep-alives
        body = line[5:].strip()
        if body == "[DONE]":
            break
        try:
            ev = json.loads(body)
        except json.JSONDecodeError:
            continue
        if isinstance(ev.get("error"), dict):
            err = ev["error"]
            raise httpx.HTTPStatusError(
                f"model stream error: {err.get('code')}: {err.get('message')}",
                request=resp.request, response=resp,
            )
        if isinstance(ev.get("usage"), dict):
            usage = ev["usage"]
        for choice in ev.get("choices") or []:
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str) and delta["content"]:
                text.append(delta["content"])
                _emit(on_delta, "text", delta["content"])
            if isinstance(delta.get("reasoning"), str):
                _emit(on_delta, "thinking", delta["reasoning"])
            for chunk in delta.get("reasoning_details") or []:
                if isinstance(chunk, dict):
                    _merge_reasoning(reasoning, chunk)
            for tc in delta.get("tool_calls") or []:
                call = calls.setdefault(int(tc.get("index") or 0),
                                        {"id": None, "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    call["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    call["function"]["name"] = fn["name"]
                if isinstance(fn.get("arguments"), str):
                    call["function"]["arguments"] += fn["arguments"]
    message: Dict[str, Any] = {"content": "".join(text)}
    if calls:
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
    if reasoning:
        message["reasoning_details"] = reasoning
    return {"choices": [{"message": message}], "usage": usage}


async def complete_openai(
    *,
    client: httpx.AsyncClient,
    model: str,
    messages: List[Dict[str, Any]],
    tools: List[ToolSpec],
    api_key: str,
    base_url: str = "https://api.openai.com/v1",
    reasoning: str = "off",
    max_output_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    on_delta: Optional[OnDelta] = None,
    openrouter: bool = False,
) -> Tuple[Optional[str], List[Dict[str, Any]], Dict[str, int]]:
    """One chat completion on an OpenAI-shaped API.

    ``openrouter``: the reply streams (``on_delta``), carries its cost in
    USD, and takes OpenRouter's one reasoning setting for every vendor.
    """
    url = base_url.rstrip("/") + "/chat/completions"
    payload: Dict[str, Any] = {"model": model, "messages": messages}
    headers = {"Authorization": f"Bearer {api_key}"}
    if openrouter:
        thinking = reasoning in REASONING_LEVELS
        payload["max_tokens"] = max_output_tokens or (32000 if thinking else 8192)
        if thinking:
            payload["reasoning"] = {"effort": reasoning}
        elif temperature is not None:
            payload["temperature"] = temperature
        payload["usage"] = {"include": True}
        payload["stream"] = True
        headers.update({"HTTP-Referer": "https://evariste.co", "X-Title": "Evariste"})
    # Reasoning models take ``reasoning_effort`` and
    # ``max_completion_tokens`` and reject ``temperature``.
    elif reasoning in REASONING_LEVELS:
        payload["reasoning_effort"] = reasoning
        payload["max_completion_tokens"] = max_output_tokens or 16000
    else:
        payload["max_tokens"] = max_output_tokens or 4096
        if temperature is not None:
            payload["temperature"] = temperature
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if openrouter:
        async with client.stream("POST", url, json=payload, headers=headers) as r:
            if r.status_code >= 400:
                await r.aread()
                r.raise_for_status()
            data = await _read_openai_stream(r, on_delta)
    else:
        r = await client.post(url, json=payload, headers=headers)
        r.raise_for_status()
        data = r.json()
    usage = parse_provider_usage(data)
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    tcalls = msg.get("tool_calls") or []
    if tcalls:
        out = []
        for tc in tcalls:
            fn = tc.get("function") or {}
            raw = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else {}
            except json.JSONDecodeError:
                args = {}
            out.append({
                "id": tc.get("id") or str(uuid.uuid4()),
                "name": fn.get("name", ""),
                "arguments": args if isinstance(args, dict) else {},
            })
        # Reasoning that led to a tool call goes back with the tool result.
        if msg.get("reasoning_details"):
            out[0]["reasoning_details"] = msg["reasoning_details"]
        return None, out, usage
    txt = msg.get("content")
    if isinstance(txt, str):
        return txt, [], usage
    if txt is None:
        return "", [], usage
    return str(txt), [], usage


async def _read_anthropic_stream(
    resp: httpx.Response, on_delta: Optional[OnDelta],
) -> Dict[str, Any]:
    """Rebuild a Messages response from its server-sent events.

    Text and thinking deltas go to ``on_delta(kind, text)`` as they
    arrive; the returned dict has the non-streamed shape
    (``content`` blocks + ``usage``).
    """
    blocks: Dict[int, Dict[str, Any]] = {}
    partial_json: Dict[int, str] = {}
    usage: Dict[str, int] = {"input_tokens": 0, "output_tokens": 0}
    async for line in resp.aiter_lines():
        if not line.startswith("data:"):
            continue
        try:
            ev = json.loads(line[5:])
        except json.JSONDecodeError:
            continue
        kind = ev.get("type")
        if kind == "message_start":
            u = (ev.get("message") or {}).get("usage") or {}
            for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                usage[k] = int(u.get(k) or 0)
        elif kind == "content_block_start":
            blocks[ev["index"]] = dict(ev.get("content_block") or {})
        elif kind == "content_block_delta":
            block = blocks.setdefault(ev["index"], {})
            d = ev.get("delta") or {}
            dt = d.get("type")
            if dt == "text_delta":
                block["text"] = block.get("text", "") + d.get("text", "")
                _emit(on_delta, "text", d.get("text", ""))
            elif dt == "thinking_delta":
                block["thinking"] = block.get("thinking", "") + d.get("thinking", "")
                _emit(on_delta, "thinking", d.get("thinking", ""))
            elif dt == "signature_delta":
                block["signature"] = d.get("signature", "")
            elif dt == "input_json_delta":
                partial_json[ev["index"]] = partial_json.get(ev["index"], "") + d.get("partial_json", "")
        elif kind == "content_block_stop":
            idx = ev.get("index")
            if idx in partial_json:
                try:
                    blocks[idx]["input"] = json.loads(partial_json.pop(idx) or "{}")
                except json.JSONDecodeError:
                    blocks[idx]["input"] = {}
        elif kind == "message_delta":
            u = ev.get("usage") or {}
            if u.get("output_tokens") is not None:
                usage["output_tokens"] = int(u["output_tokens"])
        elif kind == "error":
            err = ev.get("error") or {}
            raise httpx.HTTPStatusError(
                f"anthropic stream error: {err.get('type')}: {err.get('message')}",
                request=resp.request, response=resp,
            )
    return {"content": [blocks[i] for i in sorted(blocks)], "usage": usage}


_CACHE = {"type": "ephemeral"}


def _mark_cache(payload: Dict[str, Any]) -> None:
    """Put cache breakpoints on the tools, the system prompt and the newest turn.

    Each tool round resends the whole conversation. With a breakpoint
    on the last message, the next round reads everything before it
    from Anthropic's prompt cache at a tenth of the input price.
    Anthropic allows four breakpoints; this uses at most three.
    """
    tools = payload.get("tools")
    if tools:
        tools[-1]["cache_control"] = _CACHE
    system = payload.get("system")
    if system:
        system[-1]["cache_control"] = _CACHE
    messages = payload.get("messages") or []
    if not messages:
        return
    last = messages[-1]
    content = last.get("content")
    if isinstance(content, str):
        if not content:
            return
        last["content"] = [{"type": "text", "text": content}]
        content = last["content"]
    if isinstance(content, list) and content:
        content[-1] = {**content[-1], "cache_control": _CACHE}


def _emit(on_delta: Optional[OnDelta], kind: str, text: str) -> None:
    if on_delta is not None and text:
        on_delta(kind, text)


async def complete_anthropic(
    *,
    client: httpx.AsyncClient,
    model: str,
    messages: List[Dict[str, Any]],
    tools: List[ToolSpec],
    api_key: str,
    reasoning: str = "off",
    max_output_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    on_delta: Optional[OnDelta] = None,
) -> Tuple[Optional[str], List[Dict[str, Any]], Dict[str, int]]:
    system, anth_msgs = _openai_history_to_anthropic(messages)
    url = "https://api.anthropic.com/v1/messages"
    thinking = reasoning in REASONING_LEVELS
    payload: Dict[str, Any] = {
        "model": model,
        "max_tokens": max_output_tokens or (32000 if thinking else 8192),
        "messages": anth_msgs,
        "stream": True,
    }
    # Claude 4.7+ only takes adaptive thinking, steered by effort, and
    # rejects ``temperature``; ``temperature`` is accepted for the
    # signature only. Thinking text is omitted unless ``display`` asks
    # for the summary.
    del temperature
    if thinking:
        payload["thinking"] = {"type": "adaptive", "display": "summarized"}
        payload["output_config"] = {"effort": reasoning}
    if system:
        payload["system"] = [{"type": "text", "text": system}]
    if tools:
        payload["tools"] = _anthropic_tools(tools)
    _mark_cache(payload)
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    async with client.stream("POST", url, json=payload, headers=headers) as r:
        if r.status_code >= 400:
            await r.aread()
            r.raise_for_status()
        data = await _read_anthropic_stream(r, on_delta)
    usage = parse_provider_usage(data)
    blocks = data.get("content") or []
    tcalls: List[Dict[str, Any]] = []
    text_parts: List[str] = []
    # Thinking that led to a tool call goes back with the tool result.
    kept = [b for b in blocks if b.get("type") in ("thinking", "redacted_thinking")]
    for b in blocks:
        if b.get("type") == "tool_use":
            tcalls.append({
                "id": b.get("id", str(uuid.uuid4())),
                "name": b.get("name", ""),
                "arguments": b.get("input") if isinstance(b.get("input"), dict) else {},
            })
        elif b.get("type") == "text":
            text_parts.append(b.get("text") or "")
    if tcalls:
        if kept:
            tcalls[0]["thinking_blocks"] = kept
        return None, tcalls, usage
    return "".join(text_parts), [], usage


def _gemini_tools(openai_tools: List[ToolSpec]) -> List[Dict[str, Any]]:
    decl = []
    for x in openai_tools:
        fn = x["function"]
        decl.append({
            "name": fn["name"],
            "description": fn.get("description", ""),
            "parameters": fn.get("parameters", {"type": "object"}),
        })
    return [{"functionDeclarations": decl}]


async def complete_gemini(
    *,
    client: httpx.AsyncClient,
    model: str,
    messages: List[Dict[str, Any]],
    tools: List[ToolSpec],
    api_key: str,
    reasoning: str = "off",
    max_output_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
) -> Tuple[Optional[str], List[Dict[str, Any]], Dict[str, int]]:
    """Google AI ``generateContent`` (v1beta).  Model id without ``models/`` prefix."""
    m = model.strip()
    if m.startswith("models/"):
        m = m[7:]
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{m}:generateContent?key={api_key}"
    )
    # Gemini "contents" = role parts; map OpenAI history coarsely.
    contents: List[Dict[str, Any]] = []
    system_instruction: Optional[str] = None
    for msg in messages:
        role = msg["role"]
        if role == "system":
            c = msg.get("content")
            system_instruction = c if isinstance(c, str) else json.dumps(c)
            continue
        gr = "user" if role in ("user", "tool") else "model"
        parts: List[Dict[str, Any]] = []
        if role == "tool":
            parts.append({
                "functionResponse": {
                    "name": msg.get("name", "unknown"),
                    "response": {"result": msg.get("content", "")},
                },
            })
        elif role == "assistant":
            c = msg.get("content")
            if c:
                parts.append({"text": c})
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw) if isinstance(raw, str) else {}
                except json.JSONDecodeError:
                    args = {}
                parts.append({
                    "functionCall": {
                        "name": fn.get("name", ""),
                        "args": args,
                    },
                })
        else:
            parts.append({"text": str(msg.get("content", ""))})
            parts += [_gemini_media(x) for x in msg.get("media") or []]
        contents.append({"role": gr, "parts": parts})

    body: Dict[str, Any] = {"contents": contents}
    if system_instruction:
        body["systemInstruction"] = {"parts": [{"text": system_instruction}]}
    if tools:
        body["tools"] = _gemini_tools(tools)
    gen: Dict[str, Any] = {}
    if max_output_tokens:
        gen["maxOutputTokens"] = max_output_tokens
    if temperature is not None:
        gen["temperature"] = temperature
    if reasoning in REASONING_LEVELS:
        gen["thinkingConfig"] = {"thinkingBudget": GEMINI_THINKING_BUDGET[reasoning]}
    if gen:
        body["generationConfig"] = gen

    r = await client.post(url, json=body)
    r.raise_for_status()
    data = r.json()
    usage = parse_provider_usage(data)
    tcalls: List[Dict[str, Any]] = []
    texts: List[str] = []
    for cand in data.get("candidates") or []:
        for part in (cand.get("content") or {}).get("parts") or []:
            if "functionCall" in part:
                fc = part["functionCall"]
                nm = fc.get("name", "")
                args = fc.get("args") if isinstance(fc.get("args"), dict) else {}
                tcalls.append({
                    "id": str(uuid.uuid4()),
                    "name": nm,
                    "arguments": args,
                })
            if "text" in part:
                texts.append(part["text"])
    if tcalls:
        return None, tcalls, usage
    return "".join(texts), [], usage
