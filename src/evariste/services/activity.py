"""Live "where the agent is working" bus."""
from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any, Dict, Iterable, List, Optional, Tuple

log = logging.getLogger(__name__)


class ActivityBus:
    """Fan-out from the ask thread into every socket for one project."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subs: Dict[str, List[asyncio.Queue]] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Remember the loop the sockets live on."""
        self._loop = loop

    def subscribe(self, project_id: str) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=512)
        with self._lock:
            self._subs.setdefault(project_id, []).append(queue)
        return queue

    def unsubscribe(self, project_id: str, queue: asyncio.Queue) -> None:
        with self._lock:
            queues = self._subs.get(project_id, [])
            self._subs[project_id] = [q for q in queues if q is not queue]
            if not self._subs[project_id]:
                self._subs.pop(project_id, None)

    def publish(self, project_id: str, event: Dict[str, Any]) -> None:
        loop = self._loop
        with self._lock:
            queues = list(self._subs.get(project_id, []))
        if loop is None or not queues:
            return
        for queue in queues:
            loop.call_soon_threadsafe(_offer, queue, event)


def _offer(queue: asyncio.Queue, event: Dict[str, Any]) -> None:
    """Drop the oldest event when a slow socket falls behind."""
    if queue.full():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            log.debug("activity queue already empty while dropping")
            return
    try:
        queue.put_nowait(event)
    except asyncio.QueueFull:
        log.debug("activity queue full after drop")
        return


BUS = ActivityBus()


class GraphWatch:
    """Tell every open MCP socket that the workspace has a new snapshot."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subs: List[asyncio.Queue] = []
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=8)
        with self._lock:
            self._subs.append(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        with self._lock:
            self._subs = [q for q in self._subs if q is not queue]

    def publish(self, version: str, stream: Optional[str] = None) -> None:
        loop = self._loop
        event = {"version": version, "stream": stream}
        with self._lock:
            queues = list(self._subs)
        if loop is None or not queues:
            return
        for queue in queues:
            loop.call_soon_threadsafe(_offer, queue, event)


GRAPH_WATCH = GraphWatch()


def project_stream(project_id: str) -> str:
    """Snapshot stream of a dashboard project."""
    return f"project:{project_id}"


def notify_snapshot(
    version: str,
    *,
    project_id: Optional[str] = None,
    nodes: int = 0,
    edges: int = 0,
    stream: Optional[str] = None,
) -> None:
    """Hot-swap MCP connections on the same stream and refresh the dashboard graph."""
    if stream is None and project_id:
        stream = project_stream(project_id)
    GRAPH_WATCH.publish(version, stream)
    event = {
        "type": "graph",
        "tool": "scan",
        "path": "",
        "node_ids": [],
        "version": version,
        "nodes": nodes,
        "edges": edges,
    }
    if project_id:
        BUS.publish(project_id, event)
        return
    loop = BUS._loop
    with BUS._lock:
        queues = [list(qlist) for qlist in BUS._subs.values()]
    if loop is None:
        return
    for qlist in queues:
        for queue in qlist:
            loop.call_soon_threadsafe(_offer, queue, event)


def nodes_for_path(
    files: Iterable[Tuple[str, ...]],
    rel_path: str,
    repos: Optional[List[Tuple[str, str]]] = None,
) -> List[str]:
    """Node ids whose ``file`` is the path the agent just touched."""
    needle = rel_path.replace("\\", "/")
    while needle.startswith("./"):
        needle = needle[2:]
    needle = needle.lstrip("/")
    want_repo: Optional[str] = None
    if repos and len(repos) == 1:
        want_repo = repos[0][0]
    elif repos:
        head, _, rest = needle.partition("/")
        for name, folder in repos:
            if head == folder:
                want_repo, needle = name, rest
                break
    if not needle or needle == ".":
        return []
    hits: List[str] = []
    for node_id, file_path, *tag in files:
        if want_repo is not None and tag and tag[0] != want_repo:
            continue
        norm = (file_path or "").replace("\\", "/")
        if not norm:
            continue
        if norm == needle or norm.endswith("/" + needle) or needle.endswith("/" + norm):
            hits.append(node_id)
            if len(hits) >= 24:
                break
    return hits
