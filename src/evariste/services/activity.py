"""Live "where the agent is working" bus.

One Fly machine, one process. The dashboard chat edits a checkout
on that machine; each ``read_file`` / ``write_file`` publishes an
event. The graph page holds a WebSocket and paints the matching
nodes. A second worker process would not see these events — the
bus is in-memory on purpose, same shape as the runtime ring.
"""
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
        self._subs: Dict[Tuple[str, str], List[asyncio.Queue]] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Remember the loop the sockets live on.

        Tool execution runs in a worker thread (``asyncio.to_thread``).
        ``publish`` hops back onto this loop so ``Queue.put_nowait``
        is legal.
        """
        self._loop = loop

    def subscribe(self, tenant_id: str, project_id: str) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=512)
        with self._lock:
            self._subs.setdefault((tenant_id, project_id), []).append(queue)
        return queue

    def unsubscribe(self, tenant_id: str, project_id: str, queue: asyncio.Queue) -> None:
        key = (tenant_id, project_id)
        with self._lock:
            queues = self._subs.get(key, [])
            self._subs[key] = [q for q in queues if q is not queue]
            if not self._subs[key]:
                self._subs.pop(key, None)

    def publish(self, tenant_id: str, project_id: str, event: Dict[str, Any]) -> None:
        loop = self._loop
        with self._lock:
            queues = list(self._subs.get((tenant_id, project_id), []))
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
    """Tell every open MCP socket that this tenant has a new snapshot.

    Keyed by tenant, not project: Cursor's MCP connection has no
    project id. The dashboard still gets a ``type: graph`` event on
    :data:`BUS` so the canvas refetches.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subs: Dict[str, List[asyncio.Queue]] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self, tenant_id: str) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=8)
        with self._lock:
            self._subs.setdefault(tenant_id, []).append(queue)
        return queue

    def unsubscribe(self, tenant_id: str, queue: asyncio.Queue) -> None:
        with self._lock:
            queues = self._subs.get(tenant_id, [])
            self._subs[tenant_id] = [q for q in queues if q is not queue]
            if not self._subs[tenant_id]:
                self._subs.pop(tenant_id, None)

    def publish(self, tenant_id: str, version: str,
                stream: Optional[str] = None) -> None:
        loop = self._loop
        event = {"version": version, "stream": stream}
        with self._lock:
            queues = list(self._subs.get(tenant_id, []))
        if loop is None or not queues:
            return
        for queue in queues:
            loop.call_soon_threadsafe(_offer, queue, event)


GRAPH_WATCH = GraphWatch()


def project_stream(project_id: str) -> str:
    """Snapshot stream of a dashboard project (see migration v17)."""
    return f"project:{project_id}"


def notify_snapshot(
    tenant_id: str,
    version: str,
    *,
    project_id: Optional[str] = None,
    nodes: int = 0,
    edges: int = 0,
    stream: Optional[str] = None,
) -> None:
    """Hot-swap MCP connections on the same stream and refresh the
    dashboard graph."""
    if stream is None and project_id:
        stream = project_stream(project_id)
    GRAPH_WATCH.publish(tenant_id, version, stream)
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
        BUS.publish(tenant_id, project_id, event)
        return
    loop = BUS._loop
    with BUS._lock:
        keys = [key for key in BUS._subs if key[0] == tenant_id]
        queues = [(key, list(BUS._subs[key])) for key in keys]
    if loop is None:
        return
    for _key, qlist in queues:
        for queue in qlist:
            loop.call_soon_threadsafe(_offer, queue, event)


def nodes_for_path(
    files: Iterable[Tuple[str, ...]],
    rel_path: str,
    repos: Optional[List[Tuple[str, str]]] = None,
) -> List[str]:
    """Node ids whose ``file`` is the path the agent just touched.

    Graph files are absolute (the path at scan time, often a temp
    clone that is gone). The checkout path is relative. A suffix match
    joins them without requiring the two trees to share a prefix.

    ``files`` rows are ``(node_id, file)`` or ``(node_id, file, repo)``.
    ``repos`` is the checkout's ``(repo name, folder name)`` pairs. With
    several repos the first path segment is the folder, so it picks the
    repo and is dropped before matching; with one repo the whole path is
    inside it. Either way only that repo's nodes can light, so two repos
    with the same ``src/index.ts`` don't light each other.
    """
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
