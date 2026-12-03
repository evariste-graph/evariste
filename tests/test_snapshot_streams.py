"""One account, many graphs: each workspace / project reads and follows
only its own snapshot stream."""
from __future__ import annotations

import asyncio
import itertools
import json
from typing import Any, Dict, List

import pytest

from evariste.agent.local import LiveScanner, workspace_stream
from evariste.graph.model import Graph, Node
from evariste.services import activity
from evariste.services.project_graph import project_snapshot
from evariste.repositories import Store
from evariste.repositories import graphs as snapshot_repo

from test_live_rescan import _FakeLive, _start_bridge, _wait_for


def _graph(label: str, repo: str) -> dict:
    g = Graph()
    g.add_node(Node(id=f"mod.{label}", label=label, kind="module", repo=repo))
    return g.to_dict()


@pytest.fixture
def store(tmp_path, monkeypatch) -> Store:
    clock = itertools.count(1_000)
    monkeypatch.setattr(snapshot_repo, "now", lambda: next(clock))
    return Store(tmp_path / "t.db")


def test_latest_is_per_stream(store: Store) -> None:
    tenant, _ = store.tenants.create(email="a@b.c", display_name="t")
    store.snapshots.put(tenant.id, "legacy", _graph("old", "x"))
    store.snapshots.put(tenant.id, "web", _graph("web", "webapp"), stream="local:web")
    store.snapshots.put(tenant.id, "acm", _graph("acm", "acme"), stream="local:acm")

    assert store.snapshots.latest(tenant.id, stream="local:web").version == "web"
    assert store.snapshots.latest(tenant.id, stream="local:acm").version == "acm"
    assert store.snapshots.latest(tenant.id, stream="local:new").version == "legacy"
    assert store.snapshots.latest(
        tenant.id, stream="local:new", legacy_fallback=False) is None
    assert store.snapshots.latest(tenant.id).version == "acm"


def test_project_never_reads_an_unrelated_upload(store: Store) -> None:
    tenant, _ = store.tenants.create(email="a@b.c", display_name="t")
    store.snapshots.put(tenant.id, "web", _graph("web", "webapp"), stream="local:web")
    store.snapshots.put(tenant.id, "acm", _graph("acm", "acme"), stream="local:acm")

    picked = project_snapshot(store, tenant.id, "p1", {"webapp"})
    assert picked.version == "web"

    store.snapshots.put(tenant.id, "p1scan", _graph("web2", "webapp"),
                       stream=activity.project_stream("p1"))
    store.snapshots.put(tenant.id, "acm2", _graph("acm2", "acme"), stream="local:acm")
    assert project_snapshot(store, tenant.id, "p1", {"webapp"}).version == "p1scan"
    assert project_snapshot(store, tenant.id, "p2", {"nothing"}) is None


def test_watch_events_carry_the_stream() -> None:
    async def run() -> Dict[str, Any]:
        watch = activity.GraphWatch()
        watch.bind_loop(asyncio.get_running_loop())
        q = watch.subscribe("t1")
        watch.publish("t1", "v9", "local:acm")
        return await asyncio.wait_for(q.get(), 2)

    assert asyncio.run(run()) == {"version": "v9", "stream": "local:acm"}


def test_workspace_stream_is_stable_and_distinct(tmp_path) -> None:
    a, b = tmp_path / "webapp", tmp_path / "acme"
    a.mkdir()
    b.mkdir()
    assert workspace_stream([str(a)]) == workspace_stream([str(a) + "/"])
    assert workspace_stream([str(a), str(b)]) == workspace_stream([str(b), str(a)])
    assert workspace_stream([str(a)]) != workspace_stream([str(b)])

    live = LiveScanner(repo_path=str(a), ws_url="wss://g/ws", api_key="k")
    assert live.pinned_url().startswith("wss://g/ws?stream=local%3A")


async def _serve_with_foreign_push(paths: List[str]):
    websockets = pytest.importorskip("websockets")

    async def handler(ws) -> None:
        req = getattr(ws, "request", None)
        paths.append(req.path if req is not None else getattr(ws, "path", ""))
        try:
            async for raw in ws:
                msg = json.loads(raw)
                await ws.send(json.dumps({"jsonrpc": "2.0", "id": msg["id"],
                                          "result": {"serverInfo": {}}}))
                if msg.get("method") == "initialize" and len(paths) == 1:
                    await ws.send(json.dumps({
                        "jsonrpc": "2.0",
                        "method": "notifications/resources/updated",
                        "params": {"uri": "evariste://graph", "version": "other"},
                    }))
        except websockets.ConnectionClosed:
            return

    server = await websockets.serve(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    return server, f"ws://127.0.0.1:{port}/v1/mcp/ws"


@pytest.mark.asyncio
async def test_bridge_refuses_a_foreign_swap(monkeypatch) -> None:
    monkeypatch.setenv("EVARISTE_WATCH", "0")
    paths: List[str] = []
    server, url = await _serve_with_foreign_push(paths)
    live = _FakeLive(url)
    stdin, stdout, thread = _start_bridge(url, live, monkeypatch)

    stdin.feed({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    await _wait_for(lambda: len(paths) >= 2)
    assert paths[-1].endswith("version=v1")
    assert not [m for m in stdout.messages()
                if m.get("method") == "notifications/resources/updated"]

    stdin.close()
    thread.join(timeout=8.0)
    server.close()
    await server.wait_closed()
