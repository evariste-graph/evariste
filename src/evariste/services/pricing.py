"""Model pricing helpers for token usage estimation."""
from __future__ import annotations

import json
import os
from typing import Dict, Iterable, Mapping, Optional, Tuple

PRICES: Dict[str, Tuple[float, float]] = {
    "claude-fable-5-1": (10.0, 50.0),
    "claude-fable-5": (10.0, 50.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-opus-4-5": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-sonnet-4-5": (3.0, 15.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.0, 5.0),
}

# Haiku 5.5 charges more once a single prompt passes 100k input tokens.
LONG_PROMPT: Dict[str, Tuple[int, float, float]] = {
    "claude-haiku-5-5": (100_000, 0.50, 2.50),
}

HOSTED_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
}

PAID_STATUSES = ("active", "trialing")


def markup() -> float:
    try:
        return max(1.0, float(os.environ.get("EVARISTE_TOKEN_MARKUP", "1.3")))
    except ValueError:
        return 1.3


def _prices() -> Dict[str, Tuple[float, float]]:
    table = dict(PRICES)
    raw = os.environ.get("EVARISTE_LLM_PRICES")
    if raw:
        try:
            for model, pair in json.loads(raw).items():
                table[str(model)] = (float(pair[0]), float(pair[1]))
        except (ValueError, TypeError, IndexError, AttributeError):
            pass
    return table


def _base(model: str) -> str:
    """``claude-haiku-4-5-20251001`` prices as ``claude-haiku-4-5``."""
    head, _, tail = model.rpartition("-")
    return head if tail.isdigit() and len(tail) == 8 else model


def price_for(model: str) -> Optional[Tuple[float, float]]:
    table = _prices()
    hit = table.get(model) or table.get(_base(model))
    if hit is None and "/" in model:
        # ``vendor/model``: an OpenRouter id, priced from its live list.
        from evariste.services import openrouter

        hit = openrouter.price_for(model)
    return hit


# Anthropic prompt caching: a cache read costs a tenth of the input
# price, writing the cache a quarter more.
CACHE_READ_RATE = 0.1
CACHE_WRITE_RATE = 1.25


def call_cost(
    model: str, input_tokens: int, output_tokens: int,
    cache_read: int = 0, cache_write: int = 0,
) -> float:
    """Vendor cost in USD for one completion call.

    ``cache_read`` and ``cache_write`` are parts of ``input_tokens``.
    """
    pair = price_for(model)
    if pair is None:
        return 0.0
    p_in, p_out = pair
    long = LONG_PROMPT.get(_base(model))
    if long and input_tokens > long[0]:
        p_in, p_out = long[1], long[2]
    fresh = max(0, input_tokens - cache_read - cache_write)
    prompt = fresh + cache_read * CACHE_READ_RATE + cache_write * CACHE_WRITE_RATE
    return (prompt * p_in + output_tokens * p_out) / 1_000_000


def turn_cost(model: str, calls: Iterable[Mapping[str, float]]) -> Tuple[int, int, float]:
    """Sum a turn's ``usage_log``: (input tokens, output tokens, vendor USD).
    A call that states its own cost (``cost_usd``, from OpenRouter) is taken
    at that cost; the others are priced from the table."""
    t_in = t_out = 0
    cost = 0.0
    for call in calls:
        i = int(call.get("input_tokens") or 0)
        o = int(call.get("output_tokens") or 0)
        t_in += i
        t_out += o
        stated = call.get("cost_usd")
        if stated is not None:
            cost += float(stated)
            continue
        cost += call_cost(
            model, i, o,
            int(call.get("cache_read_tokens") or 0),
            int(call.get("cache_write_tokens") or 0),
        )
    return t_in, t_out, cost


def hosted_key(provider: str) -> Optional[str]:
    if provider == "openrouter":
        from evariste.services import openrouter

        return openrouter.key()
    name = HOSTED_KEY_ENV.get(provider)
    key = os.environ.get(name, "").strip() if name else ""
    return key or None


def plan_allows_hosted(plan: Optional[str], sub_status: Optional[str]) -> bool:
    return (plan or "free") != "free" and (sub_status or "") in PAID_STATUSES
