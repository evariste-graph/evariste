"""Keeping the MCP graph fresh: ``LiveScanner`` + the bridge's ``rescan``
tool and file watcher."""
from __future__ import annotations

import asyncio
import io
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from evariste.agent import local as agent_local
from evariste.agent.local import LiveScanner, source_fingerprint


# --------------------------------------------------------------------------- #
# LiveScanner                                                                 #
# --------------------------------------------------------------------------- #

def _fake_upload(monkeypatch: pytest.MonkeyPatch, calls: List[str]) -> None:
    """Stand-in for scan_and_upload: version = fingerprint of the repo."""
    def fake(*, repo_path: str, ws_url: str, api_key: str, repos=None,
             stats: Optional[Dict[str, Any]] = None, **_: Any) -> str:
        calls.append(repo_path)
        if stats is not None:
            stats.update(nodes=3, edges=2, uploaded=True)
        return "v-" + source_fingerprint([repo_path])[:8]
    monkeypatch.setattr(agent_local, "scan_and_upload", fake)


def test_refresh_skips_when_nothing_changed(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "a.py").write_text("def f(): pass\n")
    calls: List[str] = []
    _fake_upload(monkeypatch, calls)
    live = LiveScanner(repo_path=str(tmp_path), ws_url="wss://g/v1/mcp/ws", api_key="k")

    first = live.refresh(force=True)
    assert first["scanned"] and first["changed"] and first["previous_version"] is None
    assert live.pinned_url() == (
        f"wss://g/v1/mcp/ws?stream={live.stream.replace(':', '%3A')}"
        f"&version={first['version']}")

    again = live.refresh()
    assert again == {**again, "scanned": False, "changed": False}
    assert len(calls) == 1
    assert not live.is_stale()


def test_refresh_after_edit_moves_version(tmp_path: Path, monkeypatch) -> None:
    src = tmp_path / "a.py"
    src.write_text("def f(): pass\n")
    calls: List[str] = []
    _fake_upload(monkeypatch, calls)
    live = LiveScanner(repo_path=str(tmp_path), ws_url="wss://g/ws", api_key="k")
    v1 = live.refresh(force=True)["version"]

    src.write_text("def f(): pass\ndef g(): pass\n")
    os.utime(src, ns=(time.time_ns() + 10**9, time.time_ns() + 10**9))
    assert live.is_stale()
    info = live.refresh()
    assert info["scanned"] and info["changed"]
    assert info["previous_version"] == v1 and info["version"] != v1
    assert info["nodes"] == 3 and info["uploaded"] is True


def test_fingerprint_ignores_skipped_dirs(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    before = source_fingerprint([str(tmp_path)])
    nm = tmp_path / "node_modules" / "pkg"
    nm.mkdir(parents=True)
    (nm / "index.js").write_text("module.exports = 1\n")
    (tmp_path / "notes.txt").write_text("not source\n")
    assert source_fingerprint([str(tmp_path)]) == before


# --------------------------------------------------------------------------- #
# Bridge: rescan tool, re-pinning, watcher                                    #
# --------------------------------------------------------------------------- #

class _FakeStdin:
    def __init__(self) -> None:
        self._lines: "queue.Queue[str]" = queue.Queue()
        self._eof = False

    def feed(self, obj: Dict[str, Any]) -> None:
        self._lines.put(json.dumps(obj))

    def close(self) -> None:
        self._eof = True
        self._lines.put("")

    def readline(self) -> str:
        line = self._lines.get()
        if line == "" and self._eof:
            return ""
        return line + "\n"


class _CapturedStdout(io.TextIOBase):
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buf: List[str] = []

    def write(self, s: str) -> int:
        with self._lock:
            self._buf.append(s)
        return len(s)

    def flush(self) -> None:
        return None

    def messages(self) -> List[Dict[str, Any]]:
        with self._lock:
            text = "".join(self._buf)
        return [json.loads(x) for x in text.splitlines() if x.startswith("{")]


class _FakeLive:
    """Behaves like LiveScanner without scanning anything."""

    def __init__(self, base: str, *, stale_after: Optional[float] = None) -> None:
        self.base = base
        self.version = "v1"
        self.refreshes = 0
        self._stale_after = stale_after
        self._t0 = time.time()

    def pinned_url(self) -> str:
        return f"{self.base}?version={self.version}"

    def is_stale(self) -> bool:
        return (self._stale_after is not None and self.version == "v1"
                and time.time() - self._t0 > self._stale_after)

    def refresh(self, *, force: bool = False) -> Dict[str, Any]:
        self.refreshes += 1
        prev, self.version = self.version, "v2"
        return {"changed": prev != "v2", "version": "v2", "previous_version": prev,
                "scanned": True, "uploaded": True, "nodes": 10, "edges": 4,
                "seconds": 0.01}


async def _serve(versions: List[str], tool_calls: List[str], port: int = 0):
    websockets = pytest.importorskip("websockets")

    async def handler(ws) -> None:
        req = getattr(ws, "request", None)
        path = req.path if req is not None else getattr(ws, "path", "")
        version = path.split("version=", 1)[1] if "version=" in path else ""
        versions.append(version)
        try:
            async for raw in ws:
                msg = json.loads(raw)
                method = msg.get("method")
                if method == "initialize":
                    result: Dict[str, Any] = {"serverInfo": {"name": "fake"}}
                elif method == "tools/list":
                    result = {"tools": [{"name": "seek", "inputSchema": {}}]}
                else:
                    tool_calls.append(f"{msg['params']['name']}@{version}")
                    result = {"content": [{"type": "text", "text": version}]}
                await ws.send(json.dumps({"jsonrpc": "2.0", "id": msg["id"],
                                          "result": result}))
        except websockets.ConnectionClosed:
            return

    server = await websockets.serve(handler, "127.0.0.1", port)
    port = server.sockets[0].getsockname()[1]
    return server, f"ws://127.0.0.1:{port}/v1/mcp/ws"


def _start_bridge(url: str, live: Any, monkeypatch) -> tuple:
    stdin, stdout = _FakeStdin(), _CapturedStdout()
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(sys, "stdout", stdout)
    from evariste.mcp.transports.bridge import bridge_stdio_ws

    t = threading.Thread(
        target=lambda: bridge_stdio_ws(f"{url}?version=v1", open_timeout=2.0, live=live),
        daemon=True)
    t.start()
    return stdin, stdout, t


async def _wait_for(pred, timeout: float = 5.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition not met in time")


@pytest.mark.asyncio
async def test_rescan_tool_repins_and_reconnects(monkeypatch) -> None:
    monkeypatch.setenv("EVARISTE_WATCH", "0")
    versions: List[str] = []
    tool_calls: List[str] = []
    server, url = await _serve(versions, tool_calls)
    live = _FakeLive(url)
    stdin, stdout, thread = _start_bridge(url, live, monkeypatch)
    by_id = lambda i: [m for m in stdout.messages() if m.get("id") == i]  # noqa: E731

    stdin.feed({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    stdin.feed({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    await _wait_for(lambda: by_id(2))
    names = [t["name"] for t in by_id(2)[0]["result"]["tools"]]
    assert names == ["seek", "rescan"]

    stdin.feed({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "rescan", "arguments": {}}})
    await _wait_for(lambda: by_id(3))
    text = by_id(3)[0]["result"]["content"][0]["text"]
    assert "v1 → v2" in text and "10 nodes" in text
    await _wait_for(lambda: versions[-1:] == ["v2"])

    stdin.feed({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                "params": {"name": "seek", "arguments": {}}})
    await _wait_for(lambda: by_id(4))
    assert tool_calls == ["seek@v2"]          # rescan never reached the gateway
    assert len(by_id(1)) == 1                 # replayed initialize reply dropped

    stdin.close()
    thread.join(timeout=8.0)
    server.close()
    await server.wait_closed()


@pytest.mark.asyncio
async def test_watcher_refreshes_without_a_tool_call(monkeypatch) -> None:
    monkeypatch.setenv("EVARISTE_WATCH_INTERVAL", "0.1")
    versions: List[str] = []
    server, url = await _serve(versions, [])
    live = _FakeLive(url, stale_after=0.2)
    stdin, _, thread = _start_bridge(url, live, monkeypatch)

    stdin.feed({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    await _wait_for(lambda: "v2" in versions)
    assert versions[0] == "v1" and live.refreshes == 1

    stdin.close()
    thread.join(timeout=8.0)
    server.close()
    await server.wait_closed()


# --------------------------------------------------------------------------- #
# Gateway unreachable: honest rescan report, notes held until it is back      #
# --------------------------------------------------------------------------- #

def test_rescan_report_says_when_the_graph_was_not_uploaded(tmp_path: Path, monkeypatch) -> None:
    from evariste.mcp.transports.bridge import _rescan_report

    (tmp_path / "a.py").write_text("def f(): pass\n")

    def unreachable(*, repo_path: str, stats: Optional[Dict[str, Any]] = None, **_: Any) -> str:
        if stats is not None:
            stats.update(nodes=3, edges=2, uploaded=False, offline=True)
        return "v-offline"
    monkeypatch.setattr(agent_local, "scan_and_upload", unreachable)
    live = LiveScanner(repo_path=str(tmp_path), ws_url="wss://g/ws", api_key="k")

    info = live.refresh(force=True)
    assert info["offline"] is True and live.is_stale()
    text = _rescan_report(info)
    assert "Gateway unreachable: not uploaded yet" in text
    assert "already on the gateway" not in text


@pytest.mark.asyncio
async def test_note_made_while_offline_is_held_then_sent(tmp_path: Path, monkeypatch) -> None:
    import socket

    from evariste.scanner.engine import Graph, scan

    monkeypatch.setenv("EVARISTE_WATCH", "0")
    (tmp_path / "mod.py").write_text("def helper():\n    return 1\n")
    graph = Graph()
    scan(str(tmp_path), graph=graph)
    node_id = next(i for i in graph.nodes if i.endswith("helper"))

    with socket.socket() as s:  # a port nothing listens on yet
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"ws://127.0.0.1:{port}/v1/mcp/ws"
    live = _FakeLive(url)
    live.graph = graph
    stdin, stdout, thread = _start_bridge(url, live, monkeypatch)
    by_id = lambda i: [m for m in stdout.messages() if m.get("id") == i]  # noqa: E731
    body = lambda i: by_id(i)[0]["result"]  # noqa: E731

    def annotate(req_id: int, label: str) -> None:
        stdin.feed({"jsonrpc": "2.0", "id": req_id, "method": "tools/call",
                    "params": {"name": "annotate",
                               "arguments": {"id": node_id, "label": label, "notes": "why"}}})

    stdin.feed({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    annotate(2, "NOT A LABEL")
    annotate(3, "checked")
    await _wait_for(lambda: by_id(2) and by_id(3))
    assert body(2)["isError"] and "invalid label" in body(2)["content"][0]["text"]
    held = json.loads(body(3)["content"][0]["text"])
    assert held["saved"] is False and held["held"] == 1
    assert "not configured" not in body(3)["content"][0]["text"]

    versions: List[str] = []
    tool_calls: List[str] = []
    server, _ = await _serve(versions, tool_calls, port)
    await _wait_for(lambda: tool_calls, timeout=10.0)
    stdin.feed({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                "params": {"name": "seek", "arguments": {}}})
    await _wait_for(lambda: by_id(4))
    assert tool_calls == ["annotate@v1", "seek@v1"]   # only the valid note, once
    assert len(by_id(3)) == 1                         # the gateway's answer to it stays in the bridge
    assert not [m for m in stdout.messages() if str(m.get("id")).startswith("evariste-note-")]

    stdin.close()
    thread.join(timeout=8.0)
    server.close()
    await server.wait_closed()
