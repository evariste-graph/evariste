"""Local stdio ↔ cloud WebSocket bridge, with reconnect and local source tools.

Editors launch MCP servers as a stdio command. ``evariste mcp --connect
ws://…`` looks like one to the editor but forwards every frame to the
hosted gateway, so one server backs many editor sessions.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Set

from evariste.mcp.constants import E_INTERNAL
from evariste.mcp.context import Context
from evariste.mcp.dispatch import dispatch, error_response, wire_frame
from evariste.mcp.menu import menu_line
from evariste.mcp.registry import TOOL_ALIASES
from evariste.mcp.transports.stdio import emit_frame
from evariste.graph.model import Graph

# Close reasons that retrying cannot fix: they depend only on the API key
# and the uploaded snapshot. Adding one stops retries for that customer.
PERMANENT_CLOSE_REASONS = frozenset({
    "invalid_key",
    "unauthorized",
    "subscription_inactive",
    "snapshot_missing",
})
_BACKOFF_START = 0.2
_BACKOFF_CAP = 30.0  # a night-long outage logs ~10 lines an hour, not 700


def is_permanent_close(exc: BaseException) -> bool:
    """``True`` if ``exc`` is an error retrying cannot fix.

    After the handshake, the gateway names it in the close reason
    (:data:`PERMANENT_CLOSE_REASONS`). Before it, a rejected upgrade raises
    ``InvalidStatus`` (``websockets`` >= 12, ``exc.response.status_code``)
    or ``InvalidStatusCode`` (older, ``exc.status_code``): a 4xx is
    deterministic, a 5xx is a gateway restart worth waiting for.
    """
    reason = getattr(exc, "reason", None)
    if reason and str(reason) in PERMANENT_CLOSE_REASONS:
        return True
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is None:
        status = getattr(exc, "status_code", None)
    return isinstance(status, int) and 400 <= status < 500


_RESCAN_TOOL: Dict[str, Any] = {
    "name": "rescan",
    "description": menu_line("rescan"),
    "inputSchema": {
        "type": "object",
        "properties": {
            "force": {
                "type": "boolean",
                "description": "Rebuild even if no source file changed.",
            },
        },
    },
}


# Tools whose answer is file text. The gateway keeps no source for a
# local workspace, so the bridge answers these from the graph it just
# scanned, where every node's file is on this disk.
_LOCAL_SOURCE_TOOLS = frozenset({"excerpt", "trace", "pinpoint"})
ACTIVITY_NOTE = "notifications/evariste/activity"

# ``annotate`` is the one tool only the gateway can complete: it writes to
# the account's store. Called while the gateway is unreachable, the bridge
# checks it against the local graph, holds it, and sends it on reconnect.
_NOTE_TOOL = "annotate"
_NOTE_ID_PREFIX = "evariste-note-"
_NOTE_HELD = ("Gateway unreachable: the note is not saved yet. This session "
              "holds it and sends it when the connection returns.")


def _json_object(text: str) -> Optional[Dict[str, Any]]:
    try:
        msg = json.loads(text)
    except ValueError:
        return None
    return msg if isinstance(msg, dict) else None


def tool_frame(text: str) -> Optional[Dict[str, Any]]:
    """A ``tools/call`` request or the bridge's activity note, else None."""
    if '"tools/call"' not in text and ACTIVITY_NOTE not in text:
        return None
    msg = _json_object(text)
    return msg if msg and msg.get("method") in ("tools/call", ACTIVITY_NOTE) else None


def local_tool_name(msg: Dict[str, Any]) -> Optional[str]:
    """Canonical name of a source-bearing ``tools/call``, else None."""
    if msg.get("method") != "tools/call":
        return None
    name = (msg.get("params") or {}).get("name")
    name = TOOL_ALIASES.get(name, name)
    return name if name in _LOCAL_SOURCE_TOOLS else None


def is_note_call(msg: Dict[str, Any]) -> bool:
    """``True`` for a ``tools/call`` of ``annotate`` (or an alias of it)."""
    if msg.get("method") != "tools/call":
        return False
    name = (msg.get("params") or {}).get("name")
    return TOOL_ALIASES.get(name, name) == _NOTE_TOOL


def answer_locally(msg: Dict[str, Any], graph: Graph,
                   ctx: Optional[Context] = None) -> Dict[str, Any]:
    """Run one tool call against ``graph`` instead of the gateway."""
    from evariste.graph.model import reset_active_graph, set_active_graph

    token = set_active_graph(graph)
    try:
        return dispatch(msg, ctx or Context())
    finally:
        reset_active_graph(token)


def _rescan_report(info: Dict[str, Any]) -> str:
    version = str(info.get("version") or "")[:12]
    if not info.get("scanned"):
        return (f"No source changes since the last scan; the graph is current "
                f"(version {version}).")
    counts = ""
    if info.get("nodes") is not None:
        counts = f"{info['nodes']} nodes, {info['edges']} edges. "
    if not info.get("changed"):
        return (f"Rescanned in {info.get('seconds')}s: {counts}Graph unchanged "
                f"(version {version}).")
    prev = str(info.get("previous_version") or "")[:12] or "none"
    if info.get("offline"):
        return (f"Rescanned in {info.get('seconds')}s: {counts}Graph version "
                f"{prev} → {version}. Gateway unreachable: not uploaded yet. "
                f"This session reads the new graph from this machine.")
    how = "uploaded" if info.get("uploaded") else "already on the gateway"
    return (f"Rescanned in {info.get('seconds')}s: {counts}Graph version "
            f"{prev} → {version} ({how}). This session now reads the new graph.")


def _write_line(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


async def _cancel(*tasks: Optional[asyncio.Task]) -> None:
    live = [t for t in tasks if t is not None]
    for t in live:
        t.cancel()
    for t in live:
        try:
            await t
        except (asyncio.CancelledError, Exception):
            pass


class _Bridge:
    """One editor session: stdin frames to the gateway, its frames to stdout.

    Frames read during an outage wait in ``stdin_q`` (one reader thread for
    the whole session; cancelling a blocked ``readline`` is not portable).
    Each new connection first replays the editor's ``initialize`` and every
    request still unanswered, so a drop is invisible to the editor. Replay
    is safe: the tools only read, except ``annotate``, which writes the same
    row again. An ``annotate`` made during an outage is held in ``notes``
    and sent by each new connection until the gateway answers it.
    """

    def __init__(self, url: str, auth_token: Optional[str], open_timeout: float,
                 live: Any) -> None:
        self.url = url
        self.auth_token = auth_token
        self.open_timeout = open_timeout
        self.live = live  # LiveScanner: local rescan, watcher, source tools
        self.stdin_q: asyncio.Queue[Optional[str]] = asyncio.Queue()  # None: stdin closed
        self.init_frame: Optional[str] = None
        self.init_id: Any = None
        self.init_answered = False
        self.pending: "OrderedDict[Any, str]" = OrderedDict()  # id → request, in send order
        self.tools_list_ids: Set[Any] = set()
        self.notes: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()  # held id → annotate arguments
        self._note_seq = 0
        self.ws: Any = None
        self._tasks: Set[asyncio.Task] = set()

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    # ---- connection --------------------------------------------------------- #

    async def connect(self, websockets: Any) -> Any:
        # close_timeout: closing on a dead server must not hold the editor 10 s.
        kwargs: Dict[str, Any] = {
            "open_timeout": self.open_timeout,
            "close_timeout": 2.0,
            "ping_interval": 15.0,
            "ping_timeout": 10.0,
        }
        if not self.auth_token:
            return await websockets.connect(self.url, **kwargs)
        hdr = [("Authorization", f"Bearer {self.auth_token}")]
        try:
            return await websockets.connect(self.url, additional_headers=hdr, **kwargs)
        except TypeError:  # websockets < 13
            return await websockets.connect(self.url, extra_headers=hdr, **kwargs)

    async def drop_connection(self) -> None:
        """Close the socket; the run loop reconnects to ``self.url``."""
        if self.ws is not None:
            try:
                await self.ws.close()
            except Exception:
                pass

    async def answer_while_offline(self) -> None:
        """When a deploy restarts the gateway, serve queued frames from the local graph
        so Cursor never times out or drops the MCP connection."""
        graph = getattr(self.live, "graph", None) if self.live is not None else None
        if graph is None:
            return
        if self.init_frame and not self.init_answered:
            init_msg = _json_object(self.init_frame)
            if init_msg is not None:
                self.init_answered = True
                await self.handle_local(init_msg, graph)
        for req_id, raw in list(self.pending.items()):
            self.pending.pop(req_id, None)
            msg = _json_object(raw)
            if msg is not None:
                await self.handle_local(msg, graph)
        while not self.stdin_q.empty():
            try:
                item = self.stdin_q.get_nowait()
            except asyncio.QueueEmpty:
                break
            if item is None:
                await self.stdin_q.put(None)
                break
            msg = _json_object(item)
            if msg is not None:
                await self.handle_local(msg, graph)

    async def run(self, websockets: Any) -> int:
        stdin_task = asyncio.create_task(self.read_stdin())
        watching = self.live is not None and os.environ.get("EVARISTE_WATCH", "1") != "0"
        watch_task = asyncio.create_task(self.watch()) if watching else None
        backoff, quiet = _BACKOFF_START, True
        try:
            while True:
                # Transient failures retry forever: after a laptop wakes,
                # Wi-Fi can take longer than any fixed budget.
                try:
                    ws = await self.connect(websockets)
                except Exception as e:
                    if is_permanent_close(e):
                        emit_frame(error_response(None, E_INTERNAL,
                                                  f"WS bridge auth failed: {e!r}"))
                        return 1
                    await self.answer_while_offline()
                    if not quiet:
                        print(f"evariste: reconnecting after {e.__class__.__name__}…",
                              file=sys.stderr)
                    quiet = False  # a first failure is usually config being fixed
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, _BACKOFF_CAP)
                    continue
                backoff, quiet = _BACKOFF_START, False
                code = await self.session(ws)
                if code is not None:
                    return code
                # If the gateway closed mid-call (e.g. during a deploy), answer any
                # in-flight requests from the local graph immediately.
                await self.answer_while_offline()
        finally:
            if self.notes:
                print(f"evariste: {len(self.notes)} held note(s) never reached the gateway.",
                      file=sys.stderr)
            await _cancel(stdin_task, watch_task)

    async def session(self, ws: Any) -> Optional[int]:
        """Serve one connection. Returns an exit code, or None to reconnect."""
        self.ws = ws
        stdin_closed = False
        try:
            async with ws:
                replay = (([self.init_frame] if self.init_frame else [])
                          + list(self.pending.values()) + self.note_frames())
                try:
                    for frame in replay:
                        await ws.send(frame)
                except Exception:
                    return None  # the new socket is already dead
                done = asyncio.Event()

                async def to_gateway() -> None:
                    nonlocal stdin_closed
                    while True:
                        item = await self.stdin_q.get()
                        if item is None:
                            stdin_closed = True
                            try:
                                await ws.close()
                            except Exception:
                                pass
                            return
                        # Tracked before sending: if the send fails, the next
                        # connection replays it (re-queueing would send it twice).
                        self.track(item)
                        try:
                            await ws.send(item)
                        except Exception:
                            done.set()
                            return

                async def to_editor() -> None:
                    try:
                        async for frame in ws:
                            text = frame if isinstance(frame, str) else frame.decode()
                            self.clear(text)  # before delivery, so a close now can't replay it
                            out = self.rewrite(text)
                            if out is not None:
                                _write_line(out)
                    finally:
                        done.set()

                pumps = (asyncio.create_task(to_gateway()), asyncio.create_task(to_editor()))
                await done.wait()
                await _cancel(*pumps)
                reason = getattr(ws, "close_reason", "")
        finally:
            self.ws = None
        if stdin_closed:
            return 0
        if reason == "snapshot_missing" and self.live is not None:
            try:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, lambda: self.live.refresh(force=True))
                self.url = self.live.pinned_url()
                return None
            except Exception:
                pass
        if reason and str(reason) in PERMANENT_CLOSE_REASONS:
            emit_frame(error_response(None, E_INTERNAL, f"WS bridge: gateway closed with "
                                                        f"reason={reason!r} — not retrying"))
            return 1
        return None

    # ---- frames ------------------------------------------------------------- #

    async def read_stdin(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                await self.stdin_q.put(None)
                return
            line = line.strip()
            if not line:
                continue
            if self.init_frame is None and '"initialize"' in line:
                # Sent by each connection's replay only; queueing it too
                # would start the first session twice.
                self.init_frame = line
                self.init_id = (_json_object(line) or {}).get("id")
                continue
            if not self.intercept(line):
                # Tracked at send time, not here, so a frame read during a
                # reconnect is not both replayed and sent from the queue.
                await self.stdin_q.put(line)

    def track(self, line: str) -> None:
        """Remember a request until answered (notifications are not replayed)."""
        msg = _json_object(line)
        if msg and "id" in msg and msg.get("method") != "initialize":
            self.pending[msg["id"]] = line

    def clear(self, line: str) -> None:
        """Forget the request a response (result or error) answers."""
        msg = _json_object(line)
        if msg and "id" in msg and ("result" in msg or "error" in msg):
            self.pending.pop(msg["id"], None)

    def intercept(self, line: str) -> bool:
        """Answer ``rescan`` and source-bearing tools here; note ``tools/list``
        ids. True when the frame must not reach the gateway."""
        if self.live is None or '"tools/' not in line:
            return False
        msg = _json_object(line)
        if msg is None:
            return False
        params = msg.get("params") or {}
        graph = getattr(self.live, "graph", None)
        if msg.get("method") == "tools/list" and "id" in msg:
            if self.ws is None and graph is not None:
                self._spawn(self.handle_local(msg, graph))
                return True
            self.tools_list_ids.add(msg["id"])
            return False
        if msg.get("method") == "tools/call" and params.get("name") == _RESCAN_TOOL["name"]:
            self._spawn(self.handle_rescan(msg))
            return True
        if graph is None:
            return False
        # Answer locally for source tools always, and for ANY tool while the gateway is offline.
        if not local_tool_name(msg) and self.ws is not None:
            return False
        self._spawn(self.handle_local(msg, graph))
        if getattr(self.live, "link", None):
            # The gateway never sees this call; tell it, so the linked
            # project's map still lights up.
            self.stdin_q.put_nowait(json.dumps({
                "jsonrpc": "2.0", "method": ACTIVITY_NOTE,
                "params": {"name": params.get("name"),
                           "arguments": params.get("arguments") or {}},
            }))
        return True

    def rewrite(self, text: str) -> Optional[str]:
        """The gateway frame to give the editor, or None to drop it: adds
        ``rescan`` to tool lists, drops the second ``initialize`` reply a
        replay produces, and refuses another workspace's graph."""
        if self.init_id is None and self.live is None:
            return text
        msg = _json_object(text)
        if msg is None:
            return text
        if self.live is not None and msg.get("method") == "notifications/resources/updated":
            ver = (msg.get("params") or {}).get("version")
            if ver and self.live.version and ver != self.live.version:
                # An older gateway swaps on any upload from the account.
                print(f"evariste: ignored foreign graph {str(ver)[:12]}…; "
                      "re-pinning this workspace", file=sys.stderr)
                self.url = self.live.pinned_url()
                self._spawn(self.drop_connection())
                return None
        if "id" not in msg:
            return text
        if isinstance(msg["id"], str) and msg["id"].startswith(_NOTE_ID_PREFIX):
            self.note_answered(msg)
            return None  # the editor already got its answer when the note was held
        if self.init_id is not None and msg["id"] == self.init_id and "result" in msg:
            if self.init_answered:
                return None
            self.init_answered = True
            return text
        if msg["id"] in self.tools_list_ids and isinstance(msg.get("result"), dict):
            self.tools_list_ids.discard(msg["id"])
            tools = msg["result"].get("tools")
            if isinstance(tools, list) and not any(
                    t.get("name") == _RESCAN_TOOL["name"] for t in tools):
                tools.append(_RESCAN_TOOL)
                return json.dumps(msg)
        return text

    # ---- live graph --------------------------------------------------------- #

    async def apply_refresh(self, info: Dict[str, Any]) -> None:
        """Re-pin to the new version and reconnect so this session reads it
        (the gateway may not push the swap)."""
        if info.get("changed"):
            self.url = self.live.pinned_url()
            await self.drop_connection()

    async def handle_rescan(self, msg: Dict[str, Any]) -> None:
        args = (msg.get("params") or {}).get("arguments") or {}
        loop = asyncio.get_running_loop()
        try:
            info = await loop.run_in_executor(
                None, lambda: self.live.refresh(force=bool(args.get("force"))))
            await self.apply_refresh(info)
            text, is_error = _rescan_report(info), False
        except Exception as e:
            text, is_error = f"rescan failed: {e}", True
        _write_line(json.dumps({"jsonrpc": "2.0", "id": msg.get("id"), "result": {
            "content": [{"type": "text", "text": text}],
            "isError": is_error,
        }}))

    async def handle_local(self, msg: Dict[str, Any], graph: Graph) -> None:
        loop = asyncio.get_running_loop()
        note = is_note_call(msg)
        # A note is only checked here (node id, label, size); the writer does
        # nothing because the gateway's store is the one that keeps it.
        ctx = Context(annotation_writer=lambda *_: None, tenant_id="local",
                      snapshot_version=getattr(self.live, "version", None) or "local") if note else None
        try:
            reply = await loop.run_in_executor(None, lambda: answer_locally(msg, graph, ctx))
            if reply is not None and msg.get("method") == "tools/list" and isinstance(reply.get("result"), dict):
                tools = reply["result"].get("tools")
                if isinstance(tools, list) and not any(t.get("name") == _RESCAN_TOOL["name"] for t in tools):
                    tools.append(_RESCAN_TOOL)
            if note:
                reply = self.hold_note(msg, reply)
        except Exception as e:
            reply = error_response(msg.get("id"), E_INTERNAL, f"local answer failed: {e}")
        if reply is not None:
            _write_line(json.dumps(wire_frame(reply), default=str, ensure_ascii=False))
        if note and self.ws is not None:
            # The gateway came back while the note was being checked.
            await self.send_notes()

    # ---- notes held during an outage ----------------------------------------- #

    def hold_note(self, msg: Dict[str, Any], reply: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Keep an ``annotate`` call the local graph accepted, and tell the
        editor it is held, not saved. A refused call is returned unchanged."""
        result = (reply or {}).get("result")
        if not isinstance(result, dict) or result.get("isError"):
            return reply
        self._note_seq += 1
        args = dict((msg.get("params") or {}).get("arguments") or {})
        self.notes[f"{_NOTE_ID_PREFIX}{self._note_seq}"] = args
        body = {"ok": True, "saved": False, "held": len(self.notes), "message": _NOTE_HELD}
        reply["result"] = {"content": [{"type": "text", "text": json.dumps(body)}],
                           "structuredContent": body, "isError": False}
        return reply

    def note_frames(self) -> List[str]:
        """One ``annotate`` request per held note, under the bridge's own ids."""
        return [json.dumps({"jsonrpc": "2.0", "id": note_id, "method": "tools/call",
                            "params": {"name": _NOTE_TOOL, "arguments": args}})
                for note_id, args in self.notes.items()]

    async def send_notes(self) -> None:
        try:
            for frame in self.note_frames():
                await self.ws.send(frame)
        except Exception:
            pass  # still held; the next connection sends them

    def note_answered(self, msg: Dict[str, Any]) -> None:
        """The gateway answered a held note: stop sending it, and log a refusal."""
        args = self.notes.pop(msg["id"], None)
        result = msg.get("result")
        refused = "error" in msg or (isinstance(result, dict) and result.get("isError"))
        if args is not None and refused:
            why = (msg.get("error") or {}).get("message") or json.dumps(result)[:300]
            print(f"evariste: held note on {args.get('id')} was refused: {why}", file=sys.stderr)

    async def watch(self) -> None:
        """Rescan when a source file changes; upload and re-pin if the graph moved."""
        interval = float(os.environ.get("EVARISTE_WATCH_INTERVAL", "3"))
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(interval)
            try:
                if not await loop.run_in_executor(None, self.live.is_stale):
                    continue
                await asyncio.sleep(min(interval, 1.5))  # let a burst of saves settle
                info = await loop.run_in_executor(None, self.live.refresh)
                if info.get("changed"):
                    print(f"evariste: graph refreshed — {_rescan_report(info)}",
                          file=sys.stderr)
                await self.apply_refresh(info)
            except Exception as e:
                print(f"evariste: auto-rescan failed: {e}", file=sys.stderr)
                await asyncio.sleep(30)


def bridge_stdio_ws(
    url: str,
    *,
    auth_token: Optional[str] = None,
    open_timeout: float = 10.0,
    live: Any = None,
) -> int:
    """Bridge stdin/stdout JSON-RPC frames to a remote MCP-over-WS server.

    ``auth_token`` goes in a ``Bearer`` header on the handshake. Transient
    drops reconnect with exponential backoff and replay unanswered
    requests; permanent ones (auth, subscription, missing snapshot, HTTP
    4xx) exit instead of hammering the gateway. With ``live`` (a
    :class:`~evariste.agent.local.LiveScanner`) the bridge also answers
    ``rescan`` and source tools itself and watches files; a changed graph
    is uploaded, the URL re-pinned to it, and the socket reconnected.

    Stdin is read with ``run_in_executor(readline)``, not
    ``connect_read_pipe``, which does not work on Windows. Returns an exit code.
    """
    try:
        import websockets
    except ImportError as e:   # pragma: no cover
        emit_frame(error_response(None, E_INTERNAL,
                                  f"WS transport requires the 'websockets' package: {e!r}"))
        return 1

    async def main() -> int:
        return await _Bridge(url, auth_token, open_timeout, live).run(websockets)

    try:
        return asyncio.run(main())
    except KeyboardInterrupt:
        return 0
    except Exception as e:
        emit_frame(error_response(None, E_INTERNAL, f"WS bridge failed: {url} ({e!r})"))
        return 1
