"""Tests for :func:`evariste.mcp.transports.bridge.bridge_stdio_ws` reconnect semantics.

The bridge has to survive a Fly deploy (gateway restarts, drops the
WS connection) without taking the editor's MCP panel down with it.
These tests pin two behaviours:

1. ``is_permanent_close`` recognises the auth/subscription/snapshot
   reasons that should *not* be retried — exhaustively, by name, so
   we don't accidentally extend the allowlist without thinking.
2. End-to-end: a server that drops the first connection with code
   1011 (transient) gets a *second* handshake from the same bridge
   process, with the editor's ``initialize`` frame replayed.
"""

from __future__ import annotations

import asyncio
import io
import json
import queue
import sys
import threading
from typing import Any, Dict, List, Optional

import pytest


# --------------------------------------------------------------------------- #
# Permanent-close classifier                                                  #
# --------------------------------------------------------------------------- #


def test_permanent_close_allowlist_is_stable() -> None:
    """Documents the contract: only these reasons skip reconnect.
    Adding to this set has product implications (we stop retrying for
    that customer's session) — do it deliberately, not by accident.
    """
    from evariste.mcp.transports.bridge import PERMANENT_CLOSE_REASONS

    assert PERMANENT_CLOSE_REASONS == frozenset({
        "invalid_key",
        "unauthorized",
        "subscription_inactive",
        "snapshot_missing",
    })


def test_is_permanent_close_recognises_each_reason() -> None:
    from evariste.mcp.transports.bridge import PERMANENT_CLOSE_REASONS, is_permanent_close

    class _FakeClose(Exception):
        def __init__(self, reason: str) -> None:
            self.reason = reason

    for reason in PERMANENT_CLOSE_REASONS:
        assert is_permanent_close(_FakeClose(reason)), (
            f"{reason!r} must be treated as permanent"
        )


def test_is_permanent_close_treats_network_as_transient() -> None:
    """Network errors, 1011 (internal error), 1012 (service restart),
    and bare ``ConnectionRefusedError`` from a not-yet-up server all
    fall through to the reconnect loop — *without* this the bridge
    would die on every Fly deploy, which is the bug we're fixing.
    """
    from evariste.mcp.transports.bridge import is_permanent_close

    class _FakeClose(Exception):
        def __init__(self, reason: str) -> None:
            self.reason = reason

    assert not is_permanent_close(_FakeClose("internal_error"))
    assert not is_permanent_close(_FakeClose(""))
    assert not is_permanent_close(_FakeClose("graph_load_error"))
    # OS-level connection refused (server not yet listening on the
    # port) — definitely transient.
    assert not is_permanent_close(ConnectionRefusedError("nope"))
    # Connection reset is what a customer sees when Fly stops the
    # machine before the deploy's replacement is ready. Must be
    # transient.
    assert not is_permanent_close(OSError("connection reset by peer"))


def test_is_permanent_close_treats_http_4xx_as_permanent() -> None:
    """When the gateway rejects a WS upgrade *before* ``ws.accept()``
    (auth failure, bad route, suspended subscription that bypassed the
    close-frame path), Starlette emits an HTTP 4xx and the
    ``websockets`` library raises ``InvalidStatus``. Tight-looping on
    that just hammers the gateway with the same broken handshake; we
    bail out instead and surface the auth failure to the editor.

    Regression for the "still this, just bugs" flake on 2026-05-12,
    where a forward-compat snapshot deserialisation failure showed up
    as repeated ``reconnecting after InvalidStatus…`` log lines.
    """
    from evariste.mcp.transports.bridge import is_permanent_close

    class _FakeResponse:
        def __init__(self, status: int) -> None:
            self.status_code = status

    class _FakeInvalidStatus(Exception):
        """Mimics ``websockets.exceptions.InvalidStatus`` (>=12.x)."""
        def __init__(self, status: int) -> None:
            self.response = _FakeResponse(status)

    class _FakeInvalidStatusCode(Exception):
        """Mimics the older ``websockets.exceptions.InvalidStatusCode``
        (<12.x) which carried ``status_code`` directly on the exception
        rather than on a nested ``response``."""
        def __init__(self, status: int) -> None:
            self.status_code = status

    # 401 / 403 / 404 / 429 — all "your request, your problem"; bail.
    for status in (400, 401, 403, 404, 429):
        assert is_permanent_close(_FakeInvalidStatus(status)), (
            f"HTTP {status} (new InvalidStatus shape) must be permanent"
        )
        assert is_permanent_close(_FakeInvalidStatusCode(status)), (
            f"HTTP {status} (legacy InvalidStatusCode shape) must be permanent"
        )

    # 5xx — gateway crashed, give it a moment. Transient.
    for status in (500, 502, 503, 504):
        assert not is_permanent_close(_FakeInvalidStatus(status)), (
            f"HTTP {status} must be transient (server-side, gateway "
            f"may recover on retry)"
        )


def test_reconnect_has_no_wall_clock_deadline() -> None:
    """The bridge used to give up after 30s of failed connect attempts,
    which exited the subprocess on every laptop wake (Wi-Fi often takes
    longer than 30s to renegotiate after a sleep cycle). Pin that the
    deadline is gone so a future refactor doesn't silently bring it
    back.
    """
    import inspect

    from evariste.mcp.transports import bridge

    src = inspect.getsource(bridge)

    # The old code path:
    #     deadline = now + _RECONNECT_DEADLINE_SEC
    #     if now >= deadline:
    #         _emit(_error(..., "reconnect deadline exceeded ..."))
    #         return 1
    # ...is what we explicitly do NOT want anymore.
    assert "reconnect deadline" not in src.lower(), (
        "bridge_stdio_ws should not enforce a wall-clock reconnect "
        "budget (laptop-wake regression)"
    )

    # The back-off cap should be 30s (was 5s); a long outage should
    # generate slow-paced log lines, not 100s of them.
    assert bridge._BACKOFF_CAP == 30.0 and "min(backoff * 2, _BACKOFF_CAP)" in src, (
        "back-off cap should be 30.0s; bumping it lower will spam "
        "stderr during long outages"
    )


# --------------------------------------------------------------------------- #
# End-to-end: real WS server bounces, bridge reconnects                       #
# --------------------------------------------------------------------------- #


class _FakeStdin:
    """Minimal blocking stdin replacement.

    The bridge reads stdin via ``run_in_executor(None, sys.stdin.readline)``
    in a worker thread. We mirror that contract: ``readline`` blocks
    until either a line is queued or ``close()`` is called (returning
    ``""`` to signal EOF). A real ``io.StringIO`` would return ``""``
    immediately and the bridge would shut down before our test
    sequence runs.
    """

    def __init__(self) -> None:
        self._lines: "queue.Queue[str]" = queue.Queue()
        self._eof = False

    def feed(self, line: str) -> None:
        self._lines.put(line)

    def close(self) -> None:
        self._eof = True
        # Sentinel so a thread blocked on ``get`` wakes up.
        self._lines.put("")

    def readline(self) -> str:
        if self._eof and self._lines.empty():
            return ""
        line = self._lines.get()
        if line == "" and self._eof:
            return ""
        return line + ("\n" if not line.endswith("\n") else "")


class _CapturedStdout(io.TextIOBase):
    """Thread-safe stdout capture. ``sys.stdout`` would not normally
    be touched by multiple threads but the bridge's ``_pump_ws_to_stdout``
    runs on the asyncio loop while the test runs on the main thread —
    a plain list write needs the lock to avoid lost frames on macOS."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buf: List[str] = []

    def write(self, s: str) -> int:
        with self._lock:
            self._buf.append(s)
        return len(s)

    def flush(self) -> None:  # pragma: no cover — no-op
        return None

    def lines(self) -> List[str]:
        with self._lock:
            return "".join(self._buf).splitlines()


@pytest.mark.asyncio
async def test_bridge_reconnects_after_transient_close(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """The smoking-gun test. Server drops the first connection with
    code 1011 right after replying to ``initialize``; the bridge must
    open a *second* connection and replay ``initialize`` so the next
    ``tools/call`` lands on a freshly-initialised gateway session.
    """
    websockets = pytest.importorskip("websockets")

    init_count = 0
    call_count = 0
    handshake_event = asyncio.Event()
    second_call_event = asyncio.Event()

    async def _handler(websocket) -> None:
        nonlocal init_count, call_count
        my_handshake = init_count + 1  # 1 for first conn, 2 for second
        try:
            async for raw in websocket:
                msg = json.loads(raw)
                if msg.get("method") == "initialize":
                    init_count += 1
                    await websocket.send(json.dumps({
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "result": {"serverInfo": {
                            "name": "fake", "version": str(my_handshake),
                        }},
                    }))
                    if my_handshake == 1:
                        # Mid-deploy bounce: close right after the
                        # editor's first init reply has been delivered.
                        await asyncio.sleep(0.05)
                        await websocket.close(
                            code=1011, reason="restarting",
                        )
                        return
                    handshake_event.set()
                else:
                    call_count += 1
                    await websocket.send(json.dumps({
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "result": {"echo": msg.get("method")},
                    }))
                    second_call_event.set()
        except websockets.ConnectionClosed:
            return

    # Bind on an ephemeral port so concurrent test runs don't collide.
    server = await websockets.serve(_handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    url = f"ws://127.0.0.1:{port}"

    fake_stdin = _FakeStdin()
    captured = _CapturedStdout()
    monkeypatch.setattr(sys, "stdin", fake_stdin)
    monkeypatch.setattr(sys, "stdout", captured)

    from evariste.mcp.transports.bridge import bridge_stdio_ws

    # Run the (synchronous) bridge in a worker thread — it owns its
    # own event loop via ``asyncio.run`` and would conflict with the
    # pytest-asyncio one if invoked directly.
    exit_code: List[Optional[int]] = [None]

    def _run_bridge() -> None:
        exit_code[0] = bridge_stdio_ws(url, open_timeout=2.0)

    bridge_thread = threading.Thread(target=_run_bridge, daemon=True)
    bridge_thread.start()

    # 1) Send initialize. Server replies, then closes the socket.
    fake_stdin.feed(json.dumps({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2024-11-05"},
    }))

    # Wait for the *second* handshake (the reconnect). If reconnect is
    # broken, this times out — which is exactly the regression we're
    # guarding against.
    await asyncio.wait_for(handshake_event.wait(), timeout=5.0)
    assert init_count == 2, (
        f"expected reconnect → second initialize; got {init_count}"
    )

    # 2) Send a tools/call on the *post-reconnect* connection. It
    # must reach the server and produce a stdout response — proving
    # the bridge survived end-to-end, not just got a fresh socket.
    fake_stdin.feed(json.dumps({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "noop", "arguments": {}},
    }))
    await asyncio.wait_for(second_call_event.wait(), timeout=5.0)
    assert call_count == 1

    # 3) Tear down: close stdin → bridge exits cleanly, exit_code 0.
    # Budget covers the bridge's 2s close-handshake timeout + asyncio
    # executor shutdown; anything beyond that is a regression in the
    # cleanup path.
    fake_stdin.close()
    bridge_thread.join(timeout=8.0)
    assert not bridge_thread.is_alive(), "bridge did not exit on stdin EOF"
    assert exit_code[0] == 0, f"expected clean exit, got {exit_code[0]}"

    # And the responses for *both* requests reached stdout.
    out_lines = captured.lines()
    out_msgs = [json.loads(line) for line in out_lines if line.startswith("{")]
    ids = [m.get("id") for m in out_msgs]
    assert 1 in ids and 2 in ids, (
        f"missing response: ids={ids}, raw={out_lines}"
    )

    server.close()
    await server.wait_closed()


# --------------------------------------------------------------------------- #
# In-flight request replay                                                    #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_bridge_replays_inflight_request_after_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The "loading tools dies, then works again" regression.

    Setup the failure mode customers actually hit on Fly's auto-stopped
    machines: editor sends ``tools/list`` (or any request with an
    ``id``), the bridge forwards it, then the gateway closes the WS
    *before* responding (machine stopped mid-request, proxy 1011, etc.).

    The contract under test: the bridge MUST treat any request with an
    ``id`` as in-flight until a matching response arrives, and resend
    every still-in-flight request on reconnect — otherwise the editor
    waits forever for a reply that the bridge silently dropped.

    Without the fix the second ``tools/list`` never reaches the server
    and ``second_request_event`` times out.
    """
    websockets = pytest.importorskip("websockets")

    handshake_count = 0
    request_log: List[Dict[str, Any]] = []
    second_request_event = asyncio.Event()

    async def _handler(websocket) -> None:
        nonlocal handshake_count
        my_handshake = handshake_count + 1
        try:
            async for raw in websocket:
                msg = json.loads(raw)
                method = msg.get("method")
                if method == "initialize":
                    handshake_count += 1
                    await websocket.send(json.dumps({
                        "jsonrpc": "2.0", "id": msg["id"],
                        "result": {"serverInfo": {
                            "name": "fake", "version": str(my_handshake),
                        }},
                    }))
                    continue
                request_log.append({
                    "handshake": my_handshake,
                    "id": msg.get("id"),
                    "method": method,
                })
                if my_handshake == 1:
                    # Receive the request, then close *without*
                    # responding — the in-flight loss scenario. 1011 is
                    # what Fly's edge sends when the backend goes away
                    # mid-request.
                    await websocket.close(code=1011, reason="restarting")
                    return
                # Post-reconnect: reply normally so the editor sees the
                # response that was previously dropped.
                await websocket.send(json.dumps({
                    "jsonrpc": "2.0", "id": msg["id"],
                    "result": {"echo": method},
                }))
                second_request_event.set()
        except websockets.ConnectionClosed:
            return

    server = await websockets.serve(_handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    url = f"ws://127.0.0.1:{port}"

    fake_stdin = _FakeStdin()
    captured = _CapturedStdout()
    monkeypatch.setattr(sys, "stdin", fake_stdin)
    monkeypatch.setattr(sys, "stdout", captured)

    from evariste.mcp.transports.bridge import bridge_stdio_ws

    exit_code: List[Optional[int]] = [None]

    def _run_bridge() -> None:
        exit_code[0] = bridge_stdio_ws(url, open_timeout=2.0)

    bridge_thread = threading.Thread(target=_run_bridge, daemon=True)
    bridge_thread.start()

    # Editor handshake.
    fake_stdin.feed(json.dumps({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2024-11-05"},
    }))

    # Editor's tools/list — the request that the gateway will eat then
    # silently fail to answer on the first connection.
    fake_stdin.feed(json.dumps({
        "jsonrpc": "2.0", "id": 2, "method": "tools/list",
    }))

    # The bridge must (a) reconnect after the 1011 close, (b) replay
    # ``initialize`` *and* the lost ``tools/list``, and (c) deliver the
    # post-reconnect response back to the editor over stdout.
    await asyncio.wait_for(second_request_event.wait(), timeout=5.0)

    # The replay path must NOT keep retrying once the response lands —
    # we expect exactly one tools/list reaching the second handshake.
    # (Plus exactly one on the first handshake before the close.)
    methods_per_handshake = {
        h: [r["method"] for r in request_log if r["handshake"] == h]
        for h in (1, 2)
    }
    assert methods_per_handshake[1] == ["tools/list"], (
        f"first handshake should see exactly one tools/list, got "
        f"{methods_per_handshake[1]!r}"
    )
    assert methods_per_handshake[2] == ["tools/list"], (
        f"second handshake should see the replayed tools/list, got "
        f"{methods_per_handshake[2]!r}"
    )

    fake_stdin.close()
    bridge_thread.join(timeout=8.0)
    assert not bridge_thread.is_alive(), "bridge did not exit on stdin EOF"
    assert exit_code[0] == 0, f"expected clean exit, got {exit_code[0]}"

    out_lines = captured.lines()
    out_msgs = [json.loads(line) for line in out_lines if line.startswith("{")]
    ids = [m.get("id") for m in out_msgs]
    # Editor sees responses for both the initialize (id=1) and the
    # replayed tools/list (id=2). If the bridge reused an old reply
    # cached on the first connection there would be no id=2 here, and
    # if the bridge double-delivered we'd see id=2 twice.
    assert ids.count(2) == 1, (
        f"expected exactly one id=2 reply, got ids={ids}"
    )

    server.close()
    await server.wait_closed()


@pytest.mark.asyncio
async def test_bridge_does_not_replay_completed_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Counterpoint to the in-flight replay test: requests the gateway
    already answered must NOT be replayed on reconnect, otherwise an
    idle drop after a slow editor session would re-execute every tool
    call from the lifetime of the connection.

    Sequence: initialize → tools/list (server replies) → server closes
    → on reconnect, server only sees a fresh ``initialize`` and nothing
    else until the editor sends a new request. The fixed bridge tracks
    completion via the response's ``id`` and clears the pending entry.
    """
    websockets = pytest.importorskip("websockets")

    handshake_count = 0
    request_log: List[Dict[str, Any]] = []
    first_reply_sent = asyncio.Event()

    async def _handler(websocket) -> None:
        nonlocal handshake_count
        my_handshake = handshake_count + 1
        try:
            async for raw in websocket:
                msg = json.loads(raw)
                method = msg.get("method")
                if method == "initialize":
                    handshake_count += 1
                    await websocket.send(json.dumps({
                        "jsonrpc": "2.0", "id": msg["id"],
                        "result": {"serverInfo": {"name": "fake"}},
                    }))
                    continue
                request_log.append({
                    "handshake": my_handshake,
                    "id": msg.get("id"),
                    "method": method,
                })
                if my_handshake == 1 and method == "tools/list":
                    # Reply, then drop — completed before the close.
                    await websocket.send(json.dumps({
                        "jsonrpc": "2.0", "id": msg["id"],
                        "result": {"tools": []},
                    }))
                    first_reply_sent.set()
                    await asyncio.sleep(0.05)
                    await websocket.close(code=1011, reason="restarting")
                    return
        except websockets.ConnectionClosed:
            return

    server = await websockets.serve(_handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    url = f"ws://127.0.0.1:{port}"

    fake_stdin = _FakeStdin()
    captured = _CapturedStdout()
    monkeypatch.setattr(sys, "stdin", fake_stdin)
    monkeypatch.setattr(sys, "stdout", captured)

    from evariste.mcp.transports.bridge import bridge_stdio_ws

    exit_code: List[Optional[int]] = [None]

    def _run_bridge() -> None:
        exit_code[0] = bridge_stdio_ws(url, open_timeout=2.0)

    bridge_thread = threading.Thread(target=_run_bridge, daemon=True)
    bridge_thread.start()

    fake_stdin.feed(json.dumps({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2024-11-05"},
    }))
    fake_stdin.feed(json.dumps({
        "jsonrpc": "2.0", "id": 2, "method": "tools/list",
    }))

    # Wait for the first reply to actually be delivered so we know the
    # request is "completed" before the server closes.
    await asyncio.wait_for(first_reply_sent.wait(), timeout=5.0)

    # Give the bridge time to reconnect and re-handshake, then make sure
    # nothing was replayed onto the second handshake. We poll
    # ``handshake_count`` rather than using a sentinel event so the test
    # is symmetric with the replay test above.
    for _ in range(50):
        if handshake_count >= 2:
            break
        await asyncio.sleep(0.1)
    assert handshake_count >= 2, "bridge never reconnected"
    # Small grace window to catch a stray replay that lands just after
    # the second initialize.
    await asyncio.sleep(0.2)

    second_handshake_methods = [
        r["method"] for r in request_log if r["handshake"] == 2
    ]
    assert second_handshake_methods == [], (
        f"completed requests must not be replayed, got "
        f"{second_handshake_methods!r}"
    )

    fake_stdin.close()
    bridge_thread.join(timeout=8.0)
    assert not bridge_thread.is_alive()
    assert exit_code[0] == 0

    server.close()
    await server.wait_closed()
