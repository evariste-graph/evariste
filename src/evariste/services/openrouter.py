"""OpenRouter: the vendor behind Évariste's hosted models.

One key (``OPENROUTER_API_KEY``, or ``OPENROUTER_SECRET_KEY``) reaches
every model through an OpenAI-shaped API. A hosted turn is billed at
what OpenRouter charged for it (``usage.cost`` on the reply) times
:func:`evariste.services.pricing.markup`. The per-million prices listed
here are shown to the customer, and price a reply that carried no cost.

``EVARISTE_HOSTED_MODELS`` (comma-separated OpenRouter ids) replaces the
offered list; a model OpenRouter no longer lists is dropped.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

BASE_URL = "https://openrouter.ai/api/v1"
CACHE_S = 6 * 3600

# Offered by default, best coding models first. ``(label, $ in, $ out)`` per
# million tokens is the list price on 2026-11-19, used until the live list loads.
DEFAULT_MODELS: Dict[str, Tuple[str, float, float]] = {
    "anthropic/claude-sonnet-5.5": ("Claude Sonnet 5.5", 2.0, 10.0),
    "anthropic/claude-opus-5.5": ("Claude Opus 5.5", 4.0, 20.0),
    "anthropic/claude-haiku-5.5": ("Claude Haiku 5.5", 0.10, 0.50),
    "anthropic/claude-fable-5.2": ("Claude Fable 5.2", 8.0, 40.0),
    "openai/gpt-6.2-sol": ("GPT-6.2 Sol", 2.0, 10.0),
    "openai/gpt-6-luna": ("GPT-6 Luna", 0.10, 0.50),
    "google/gemini-4-carbon": ("Gemini 4 Carbon", 2.0, 10.0),
    "x-ai/grok-4.7": ("Grok 4.7", 2.0, 6.0),
    "qwen/qwen4-max": ("Qwen4 Max", 1.42, 4.27),
    "deepseek/deepseek-v4.1-flash": ("DeepSeek V4.1 Flash", 0.0507, 0.203),
}

_lock = threading.Lock()
_cache: Dict[str, Any] = {"at": 0.0, "models": None}


def key() -> Optional[str]:
    for name in ("OPENROUTER_API_KEY", "OPENROUTER_SECRET_KEY"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


def offered_ids() -> List[str]:
    raw = os.environ.get("EVARISTE_HOSTED_MODELS", "").strip()
    return [m.strip() for m in raw.split(",") if m.strip()] if raw else list(DEFAULT_MODELS)


def _label(name: str) -> str:
    """``Anthropic: Claude Sonnet 5.5`` reads as ``Claude Sonnet 5.5``."""
    return name.split(": ", 1)[1] if ": " in name else name


def _fallback() -> List[Dict[str, Any]]:
    return [{"id": mid, "label": DEFAULT_MODELS[mid][0], "input_usd": DEFAULT_MODELS[mid][1],
             "output_usd": DEFAULT_MODELS[mid][2], "reasoning": True}
            for mid in offered_ids() if mid in DEFAULT_MODELS]


def _fetch() -> List[Dict[str, Any]]:
    import httpx

    resp = httpx.get(f"{BASE_URL}/models", timeout=8.0)
    resp.raise_for_status()
    listed = {m.get("id"): m for m in resp.json().get("data", []) if isinstance(m, dict)}
    out: List[Dict[str, Any]] = []
    for mid in offered_ids():
        m = listed.get(mid)
        if m is None:
            continue
        pricing = m.get("pricing") or {}
        try:
            p_in = float(pricing.get("prompt")) * 1_000_000
            p_out = float(pricing.get("completion")) * 1_000_000
        except (TypeError, ValueError):
            continue
        params = m.get("supported_parameters") or []
        if "tools" not in params:
            continue  # the chat edits files through tool calls
        out.append({"id": mid, "label": _label(str(m.get("name") or mid)),
                    "input_usd": round(p_in, 6), "output_usd": round(p_out, 6),
                    "reasoning": "reasoning" in params})
    return out


def models() -> List[Dict[str, Any]]:
    """The offered models with OpenRouter's current price per million tokens.
    Refreshed every six hours; the last good list is kept through an outage."""
    with _lock:
        fresh = _cache["models"] is not None and time.time() - _cache["at"] < CACHE_S
        if fresh:
            return _cache["models"]
        try:
            found = _fetch()
        except Exception as exc:
            log.warning("OpenRouter model list failed: %s", exc)
            found = []
        if found:
            _cache.update(at=time.time(), models=found)
        elif _cache["models"] is None:
            # Retry in five minutes instead of on every call.
            _cache.update(at=time.time() - CACHE_S + 300, models=_fallback())
        else:
            _cache["at"] = time.time() - CACHE_S + 300
        return _cache["models"]


def price_for(model: str) -> Optional[Tuple[float, float]]:
    """``(input, output)`` USD per million tokens, or None when not offered."""
    for m in models():
        if m["id"] == model:
            return float(m["input_usd"]), float(m["output_usd"])
    return None
