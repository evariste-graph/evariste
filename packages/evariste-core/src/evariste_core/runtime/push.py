"""Client-side runtime push — ``evariste.attach_runtime()``."""

from __future__ import annotations

import json
import os
import queue
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Optional

from evariste_core.runtime import tracer as runtime


# Batch size for outbound POST. 256 events @ ~200 bytes each = ~50 KB per request, well under any sensible.
_BATCH_SIZE = 256

# Max time to wait between flushes.
_FLUSH_INTERVAL_SEC = 1.0

# Per-request timeout.
_HTTP_TIMEOUT_SEC = 5.0


@dataclass
class _Sender:
    """Live state of a single attach_runtime() invocation."""

    server_url: str       # http(s) base, e.g. http://127.0.0.1:8080
    api_key: str
    session_id: str
    sub_queue: "queue.Queue[dict]"   # owned by runtime, returned from subscribe()
    thread: threading.Thread
    stop_event: threading.Event


# Module singleton — protects against accidental double-attach.
_active: Optional[_Sender] = None
_active_lock = threading.Lock()


def attach_runtime(
    *,
    server_url: Optional[str] = None,
    api_key: Optional[str] = None,
    session_id: Optional[str] = None,
) -> bool:
    """Start streaming runtime events to the configured Évariste gateway."""
    global _active

    if os.getenv("EVARISTE_RUNTIME_DISABLED") == "1":
        return False

    with _active_lock:
        if _active is not None:
            return False  # idempotent: a second call is a no-op

        url, key = _resolve_target(server_url, api_key)
        if not url or not key:
            return False

        # Convert any ws:// / wss:// to http:// / https:// — we serve
        # the same hostname for both transports, but the user might
        # have passed the WebSocket URL by mistake. Helpful default.
        url = _to_http_base(url)

        sid = session_id or _new_session_id()

        # ``runtime.subscribe`` returns a Queue that the runtime's ``_publish`` writes into (with put_nowait — drops.
        sub_q = runtime.subscribe()
        stop = threading.Event()

        t = threading.Thread(
            target=_sender_loop,
            args=(url, key, sid, sub_q, stop),
            name="evariste-runtime-sender",
            daemon=True,
        )
        t.start()
        _active = _Sender(
            server_url=url,
            api_key=key,
            session_id=sid,
            sub_queue=sub_q,
            thread=t,
            stop_event=stop,
        )
        return True


def detach_runtime() -> None:
    """Stop the sender thread (best-effort). Mostly useful in tests."""
    global _active
    with _active_lock:
        if _active is None:
            return
        _active.stop_event.set()
        runtime.unsubscribe(_active.sub_queue)
        # Don't join — the sender uses bounded sleeps so it'll exit within ``_FLUSH_INTERVAL_SEC``.
        _active = None


# Internals


def _resolve_target(server_url: Optional[str],
                    api_key: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Resolve (server_url, api_key) from args -> env -> config file."""
    if server_url and api_key:
        return server_url, api_key

    url = server_url or os.getenv("EVARISTE_SERVER_URL")
    key = api_key or os.getenv("EVARISTE_API_KEY")
    if url and key:
        return url, key

    # Fall through to ~/.evariste/config.json.
    try:
        from evariste_core import config as _cfg
        cfg = _cfg.load()
        return url or cfg.server_url, key or cfg.api_key
    except Exception:                                                # pragma: no cover
        return url, key


def _to_http_base(url: str) -> str:
    """``ws[s]://host/...`` → ``http[s]://host``. Pass-through for http(s)."""
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme
    if scheme == "ws":
        scheme = "http"
    elif scheme == "wss":
        scheme = "https"
    if not scheme:                                                   # pragma: no cover
        scheme = "https"
    netloc = parsed.netloc or parsed.path
    return f"{scheme}://{netloc}"


def _new_session_id() -> str:
    """A short opaque per-attach id."""
    return f"s{int(time.time() * 1000):x}-{random.randint(0, 0xffff):04x}"


def _sender_loop(server_url: str,
                 api_key: str,
                 session_id: str,
                 q: "queue.Queue[dict]",
                 stop: threading.Event) -> None:
    """Daemon thread — pulls events, batches, POSTs to the gateway."""
    endpoint = server_url.rstrip("/") + "/v1/events"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "X-Evariste-Session": session_id,
    }

    while not (stop.is_set() and q.empty()):
        batch: list[dict] = []
        # Pull one event with a short timeout so we wake regularly to
        # check ``stop``. Subsequent events are pulled non-blocking.
        try:
            batch.append(q.get(timeout=_FLUSH_INTERVAL_SEC))
        except queue.Empty:
            continue

        while len(batch) < _BATCH_SIZE:
            try:
                batch.append(q.get_nowait())
            except queue.Empty:
                break

        body = json.dumps({"events": batch}, default=str).encode("utf-8")
        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT_SEC) as resp:
                resp.read()  # drain & close; status is in resp.status
        except urllib.error.HTTPError as e:
            # 401/402 = creds issue.
            if e.code in (401, 402, 403):
                stop.set()
        except (urllib.error.URLError, OSError):
            # Network blip — sleep briefly then continue.
            time.sleep(0.25 + random.random() * 0.25)
        except Exception:                                            # pragma: no cover
            # Defensive: never let an unexpected exception kill the
            # sender thread.
            time.sleep(0.5)
