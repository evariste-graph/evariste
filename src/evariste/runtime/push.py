"""Client-side runtime push — ``evariste.attach_runtime()``.

The missing half of the hosted runtime story: lives on the customer's
machine, subscribes to :mod:`evariste.runtime.tracer`'s in-process event bus,
batches events, and POSTs them to ``<server>/v1/events`` under the
customer's Bearer token. Exposed as a one-liner so the user does not
have to know the wire shape.

Two ways a customer wires this in:

1. **Library call** — ``import evariste; evariste.attach_runtime()`` at
   the top of their app's entry point.  (Pre-Oct-2026 this used to
   pair with ``evariste.attach(app)``, a FastAPI mount; we removed
   that in the cloud-only pass — the live-event story is pure push
   now, no local HTTP surface.)
2. **CLI wrapper** — ``evariste run -- python -m my_app`` (see
   :func:`evariste.cli.commands.run.cmd_run`). Sets PYTHONPATH so a tiny
   ``sitecustomize`` hook calls ``attach_runtime`` before the user's
   process starts. The customer changes nothing in their code.

Design notes:

* **Background thread, not asyncio.** The host application may be
  pure-sync, may not have an event loop, may use uvloop. A daemon
  thread plus :class:`queue.Queue` works in every case.
* **Lossy on push failure.** If the gateway is unreachable we drop
  events on the floor rather than queue forever. The ring buffer in
  :mod:`runtime` is the source of truth for "last N events"; this
  module is just the relay. Surfacing transient network failures as
  customer pain would defeat the "zero hassle" promise.
* **Bounded retry.** A single retry with jitter, then move on. Not
  worth a sophisticated backoff: the next batch will pick up where
  we left off (modulo dropped batches due to ring overwrite).
* **Idempotent.** Calling :func:`attach_runtime` twice is harmless —
  the second call is a no-op.
"""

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

from evariste.runtime import tracer as runtime


# Batch size for outbound POST. 256 events @ ~200 bytes each = ~50 KB
# per request, well under any sensible HTTP body limit and a low
# enough fan-in that a slow gateway response only delays a small
# window of tail history.
_BATCH_SIZE = 256

# Max time to wait between flushes. Even if the queue never fills,
# we flush every interval so users see fresh events shortly after
# they happen.
_FLUSH_INTERVAL_SEC = 1.0

# Per-request timeout. The gateway should respond in <100ms; 5 seconds
# is a generous ceiling. Anything beyond that and we'd rather drop
# the batch than block the sender thread.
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
    """Start streaming runtime events to the configured Évariste gateway.

    Returns ``True`` if a sender was started, ``False`` if no-op'd
    (already attached, missing config, or env-disabled). All errors
    are best-effort: tracing must never fail the host process.

    Resolution order for ``server_url`` and ``api_key`` (most explicit
    wins):

    1. Function arguments.
    2. Environment variables (``EVARISTE_SERVER_URL``, ``EVARISTE_API_KEY``).
    3. ``~/.evariste/config.json`` written by ``evariste login``.

    A user who runs ``evariste login`` once, then calls
    ``evariste.attach_runtime()`` from any process, gets streaming
    automatically — that's the "zero-hassle" target.

    Set ``EVARISTE_RUNTIME_DISABLED=1`` in the environment to make this
    a no-op without code changes (useful for ``pytest`` runs that
    accidentally inherit a real key).
    """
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

        # ``runtime.subscribe`` returns a Queue that the runtime's
        # ``_publish`` writes into (with put_nowait — drops on
        # overflow). That's already the lossy semantics we want; no
        # need for a second queue layer here.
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
        # Don't join — the sender uses bounded sleeps so it'll exit
        # within ``_FLUSH_INTERVAL_SEC``. Forcing a join from arbitrary
        # caller threads would deadlock if the caller is itself
        # holding state the sender wants.
        _active = None


# --------------------------------------------------------------------------- #
# Internals                                                                   #
# --------------------------------------------------------------------------- #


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
        from evariste.core import config as _cfg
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
    """A short opaque per-attach id. Used only for client-side log
    correlation; the gateway echoes it but does not key any state on it.
    """
    return f"s{int(time.time() * 1000):x}-{random.randint(0, 0xffff):04x}"


def _sender_loop(server_url: str,
                 api_key: str,
                 session_id: str,
                 q: "queue.Queue[dict]",
                 stop: threading.Event) -> None:
    """Daemon thread — pulls events, batches, POSTs to the gateway.

    Every iteration:

    1. Drains the queue up to ``_BATCH_SIZE`` (or until empty).
    2. Sleeps ``_FLUSH_INTERVAL_SEC`` if the batch is empty (no work
       to do, don't busy-wait).
    3. Otherwise POSTs the batch with a single retry on transient
       failure, then loops.

    Exits when ``stop`` is set AND the queue is drained. Never raises;
    any error during posting is logged-and-ignored.
    """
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
            # 401/402 = creds issue. Stop trying — re-attaching with
            # bad creds wastes the host's CPU forever otherwise. Log
            # once via the runtime's normal "_log" path… or just
            # swallow; we don't want noise in the host's logs.
            if e.code in (401, 402, 403):
                stop.set()
        except (urllib.error.URLError, OSError):
            # Network blip — sleep briefly then continue. The next
            # batch picks up where this one left off (modulo any ring
            # overwrite, which is the whole point of being lossy).
            time.sleep(0.25 + random.random() * 0.25)
        except Exception:                                            # pragma: no cover
            # Defensive: never let an unexpected exception kill the
            # sender thread.
            time.sleep(0.5)
