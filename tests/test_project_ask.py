"""``POST /user/projects/{id}/ask`` with the agent turn stubbed out."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from evariste.api.errors import install_error_handlers
from evariste.api.routers import make_user_router
from evariste.graph.model import Graph, Node
from evariste.repositories import Store

BODY = {"provider": "openai", "model": "gpt-x", "llm_api_key": "sk-user-key",
        "messages": [{"role": "user", "content": "add a health route"}]}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("EVARISTE_PUBLIC_SIGNUP", "1")
    store = Store(db_path=tmp_path / "t.db")
    app = FastAPI()
    app.state.store = store
    app.include_router(make_user_router())
    install_error_handlers(app)
    client = TestClient(app)
    reg = client.post("/user/register", json={"email": "a@b.c", "display_name": "A"}).json()
    headers = {"Authorization": f"Bearer {reg['api_key']}"}
    project = client.post("/user/projects", headers=headers, json={"name": "App"}).json()

    seen: Dict[str, Any] = {}

    async def fake_turn(req, **kw):
        seen.update(kw, req=req)
        return SimpleNamespace(message=SimpleNamespace(content="done"),
                               tool_rounds_used=2, finish_reason="stop")

    import evariste.api.routers.agent_gateway as gateway
    import evariste.services.apply_session as apply_session
    import evariste.services.preview as preview

    monkeypatch.setattr(gateway, "run_agent_turn", fake_turn)
    monkeypatch.setattr(apply_session, "close_apply_session", lambda s: None)
    monkeypatch.setattr(preview, "start", lambda **kw: None)
    return SimpleNamespace(client=client, headers=headers, store=store,
                           tenant=reg["tenant_id"], project=project["id"], seen=seen)


def test_text_only_turn_without_checkout(env, monkeypatch) -> None:
    import evariste.services.apply_session as apply_session

    monkeypatch.setattr(apply_session, "open_apply_session", lambda **kw: None)
    r = env.client.post(f"/user/projects/{env.project}/ask", headers=env.headers, json=BODY)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["reply"] == "done" and out["tool_rounds_used"] == 2
    assert out["branch"] is None and out["changes"] == [] and out["revisions"] == []
    assert "PROJECT CONTEXT" in env.seen["extra_system"]
    assert "CHECKOUT" not in env.seen["extra_system"]
    names = {spec["function"]["name"] for spec in env.seen["extra_tool_specs"]}
    assert names == {"db_list", "db_query", "db_execute", "env_list", "env_set", "env_unset"}
    events = [a["event"] if isinstance(a, dict) else a.event
              for a in env.store.audit.list(env.tenant)]
    assert "project.ask" in events


def test_the_checkout_opens_off_the_event_loop(env, monkeypatch) -> None:
    import asyncio

    import evariste.services.apply_session as apply_session

    seen = {}

    def open_session(**kw):
        try:
            asyncio.get_running_loop()
            seen["on_loop"] = True
        except RuntimeError:
            seen["on_loop"] = False
        return None

    monkeypatch.setattr(apply_session, "open_apply_session", open_session)
    r = env.client.post(f"/user/projects/{env.project}/ask", headers=env.headers, json=BODY)
    assert r.status_code == 200, r.text
    assert seen == {"on_loop": False}


def test_edit_turn_commits_rescans_and_reports(env, monkeypatch) -> None:
    import evariste.services.apply_session as apply_session
    import evariste.services.repo_workspace as workspace

    session = SimpleNamespace(branch="ev/health", repos=[], note=None)
    after = Graph()
    after.add_node(Node(id="app.health", label="health", kind="function", file="app.py"))
    monkeypatch.setattr(apply_session, "open_apply_session", lambda **kw: session)
    monkeypatch.setattr(apply_session, "collect_changes", lambda s: [
        {"path": "app.py", "additions": 3, "deletions": 0, "status": "modified", "patch": ""}])
    monkeypatch.setattr(workspace, "rescan_workspace",
                        lambda s, store, tid, before=None: (SimpleNamespace(version="v2"), after))
    monkeypatch.setattr(workspace, "commit_session", lambda s, note, store, snapshot_version: [
        {"repo": "app", "sha": "abc123", "message": note}])

    r = env.client.post(f"/user/projects/{env.project}/ask", headers=env.headers, json=BODY)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["branch"] == "ev/health"
    assert [c["path"] for c in out["changes"]] == ["app.py"]
    assert out["revisions"] == [{"repo": "app", "sha": "abc123", "message": "add a health route"}]
    assert out["snapshot_version"] == "v2"
    assert session.note == "add a health route"
    assert "CHECKOUT: a real clone on branch `ev/health`" in env.seen["extra_system"]
    assert callable(env.seen["local_exec"])


def test_branch_choice(env, monkeypatch) -> None:
    import evariste.services.apply_session as apply_session

    asked = []
    monkeypatch.setattr(apply_session, "open_apply_session",
                        lambda **kw: asked.append((kw["branch"], kw["repo_branches"])))
    url = f"/user/projects/{env.project}/ask"

    def post(**extra):
        return env.client.post(url, headers=env.headers, json={**BODY, **extra}).status_code

    assert post() == 200
    assert post(mode="ask") == 200
    assert post(repo_branches={"acme/app": "feature/login"}, branch="evariste/old-1234") == 200
    assert asked[0][0].startswith("evariste/") and asked[0][1] is None
    assert asked[1] == (None, None)
    assert asked[2] == (None, {"acme/app": "feature/login"})
    for bad in ("-rf", "a..b", "x y", "/abs"):
        assert post(repo_branches={"acme/app": bad}) == 422


def _checkout_session(monkeypatch, root):
    import evariste.services.apply_session as apply_session

    session = SimpleNamespace(branch="main", repos=[], note=None, root=root)
    monkeypatch.setattr(apply_session, "open_apply_session", lambda **kw: session)
    monkeypatch.setattr(apply_session, "collect_changes", lambda s: [])
    return session


def test_plan_mode_reads_and_sets_edits_aside(env, monkeypatch, tmp_path) -> None:
    import evariste.services.repo_workspace as workspace

    _checkout_session(monkeypatch, tmp_path)
    monkeypatch.setattr(workspace, "stash_changes", lambda s, note: ["acme/app"])
    r = env.client.post(f"/user/projects/{env.project}/ask", headers=env.headers,
                        json={**BODY, "mode": "plan"})
    assert r.status_code == 200, r.text
    assert r.json()["mode"] == "plan" and r.json()["stashed"] == ["acme/app"]
    names = {spec["function"]["name"] for spec in env.seen["extra_tool_specs"]}
    assert names == {"read_file", "search", "list_dir", "db_list", "db_query", "env_list"}
    assert "PLAN MODE" in env.seen["extra_system"] and "- Write:" not in env.seen["extra_system"]
    refused = env.seen["local_exec"]("write_file", {"path": "x.py", "content": ""})
    assert "read-only" in refused and not (tmp_path / "x.py").exists()


def test_debug_mode_edits_with_its_rules(env, monkeypatch, tmp_path) -> None:
    _checkout_session(monkeypatch, tmp_path)
    r = env.client.post(f"/user/projects/{env.project}/ask", headers=env.headers,
                        json={**BODY, "mode": "debug"})
    assert r.status_code == 200, r.text
    assert "DEBUG MODE" in env.seen["extra_system"] and "- Write:" in env.seen["extra_system"]
    assert {s["function"]["name"] for s in env.seen["extra_tool_specs"]} >= {"edit_file"}


def test_attached_files_join_the_last_message(env, monkeypatch, tmp_path) -> None:
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "main.py").write_text("def main(): ...\n", encoding="utf-8")
    _checkout_session(monkeypatch, tmp_path)
    url = f"/user/projects/{env.project}/ask"
    files = [{"name": "notes.md", "content": "the bug is in main"},
             {"name": "main.py", "path": "app/main.py"}]
    r = env.client.post(url, headers=env.headers, json={**BODY, "attachments": files})
    assert r.status_code == 200, r.text
    last = env.seen["req"].messages[-1].content
    assert last.startswith("add a health route\n\nATTACHED FILES:")
    assert '<file name="notes.md">\nthe bug is in main\n</file>' in last
    assert '<file name="app/main.py">\ndef main(): ...\n' in last

    def attach(item):
        return env.client.post(url, headers=env.headers, json={**BODY, "attachments": [item]})

    assert attach({"name": "x", "path": "../outside.py"}).status_code == 400
    assert attach({"name": "x", "path": "app/missing.py"}).status_code == 404
    assert attach({"name": "x", "path": "a", "content": "b"}).status_code == 422


def test_lighter_lights_the_symbol_a_graph_tool_names(monkeypatch) -> None:
    from evariste.services import activity
    from evariste.services.project_ask import Lighter, LiveTurn

    published: list = []
    monkeypatch.setattr(activity.BUS, "publish", lambda t, p, ev: published.append(ev))
    ctx = SimpleNamespace(graph=SimpleNamespace(nodes={"app.x": object()}),
                          file_index=[("app.x", "/scan/web/src/a.ts", "acme/web")])
    session = SimpleNamespace(branch="evariste/x", repos=[SimpleNamespace(name="acme/web", path=Path("/w/web"))])
    light = Lighter(session, "t", "p", ctx)
    light.graph("inspect", {"id": "app.x", "depth": 2})
    light.graph("seek", {"query": "login"})
    light.file("edit_file", "src/a.ts")
    assert [e["node_ids"] for e in published] == [["app.x"], [], ["app.x"]]
    assert published[0]["via"] == "evariste" and published[2]["type"] == "edit"

    published.clear()
    live = LiveTurn("t", "p")
    live.event({"type": "step", "tool": "inspect", "target": "app.x"})
    live.event({"type": "step", "tool": "read_file", "target": "src/a.ts"})
    assert [e["evariste"] for e in published] == [True, False]


def test_unknown_project_is_404(env) -> None:
    r = env.client.post("/user/projects/nope/ask", headers=env.headers, json=BODY)
    assert r.status_code == 404


def test_a_named_turn_is_saved_with_its_trace_and_answer(env, monkeypatch) -> None:
    import evariste.api.routers.agent_gateway as gateway
    import evariste.services.apply_session as apply_session

    async def streaming_turn(req, **kw):
        kw["on_event"]({"type": "thinking", "text": "look "})
        kw["on_event"]({"type": "thinking", "text": "first"})
        kw["on_event"]({"type": "step", "tool": "read_file", "target": "a.py"})
        kw["on_event"]({"type": "text", "text": "done"})
        return SimpleNamespace(message=SimpleNamespace(content="done"),
                               tool_rounds_used=1, finish_reason="stop")

    monkeypatch.setattr(gateway, "run_agent_turn", streaming_turn)
    monkeypatch.setattr(apply_session, "open_apply_session", lambda **kw: None)
    body = {**BODY, "turn_id": "turn-0001-abc", "chat_id": "chat-1"}
    r = env.client.post(f"/user/projects/{env.project}/ask", headers=env.headers, json=body)
    assert r.status_code == 200, r.text

    saved = env.client.get(f"/user/projects/{env.project}/chat/turns/turn-0001-abc",
                           headers=env.headers).json()
    assert saved["status"] == "done" and saved["question"] == "add a health route"
    assert saved["chat_id"] == "chat-1"
    assert saved["response"]["reply"] == "done"
    listed = env.client.get(f"/user/projects/{env.project}/chat/turns",
                            headers=env.headers).json()
    assert any(row["id"] == "turn-0001-abc" and row["chat_id"] == "chat-1" for row in listed)
    kinds = [(i["kind"], i.get("text")) for i in saved["trace"] if i["kind"] != "status"]
    assert kinds == [("thinking", "look first"), ("step", None), ("text", "done")]

    again = env.client.post(f"/user/projects/{env.project}/ask", headers=env.headers, json=body)
    assert again.status_code == 409


def test_a_failed_turn_saves_its_error(env, monkeypatch) -> None:
    import evariste.api.routers.agent_gateway as gateway
    import evariste.services.apply_session as apply_session

    async def failing_turn(req, **kw):
        raise RuntimeError("vendor down")

    monkeypatch.setattr(gateway, "run_agent_turn", failing_turn)
    monkeypatch.setattr(apply_session, "open_apply_session", lambda **kw: None)
    client = TestClient(env.client.app, raise_server_exceptions=False)
    client.post(f"/user/projects/{env.project}/ask", headers=env.headers,
                json={**BODY, "turn_id": "turn-0002-abc"})
    saved = client.get(f"/user/projects/{env.project}/chat/turns/turn-0002-abc",
                       headers=env.headers).json()
    assert saved["status"] == "error" and "vendor down" in saved["error"]


def test_a_turn_cut_off_by_a_restart_reads_as_interrupted(env) -> None:
    env.store.chat_turns.start(env.tenant, env.project, "turn-0003-abc",
                               chat_id=None, question="q")
    saved = env.client.get(f"/user/projects/{env.project}/chat/turns/turn-0003-abc",
                           headers=env.headers).json()
    assert saved["status"] == "interrupted" and "Ask again" in saved["error"]
    missing = env.client.get(f"/user/projects/{env.project}/chat/turns/turn-none-000",
                             headers=env.headers)
    assert missing.status_code == 404


def test_cancel_a_running_turn_stops_it_and_preserves_trace(env) -> None:
    import asyncio
    from evariste.services.chat_turns import RUNNING, TurnRecord, cancel_turn, detached

    async def scenario():
        started = asyncio.Event()
        cancelled_seen = False

        async def slow_turn():
            nonlocal cancelled_seen
            record.trace.append({"kind": "step", "tool": "read_file", "target": "app.py"})
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled_seen = True
                raise

        record = TurnRecord(env.store, env.tenant, env.project, "turn-cancel-live",
                            "chat-live", "long job")
        assert record.start()
        runner = asyncio.create_task(detached(record, slow_turn()))
        await started.wait()

        stopped = cancel_turn(env.store, env.tenant, env.project, "turn-cancel-live")
        assert stopped is not None
        assert stopped.status == "cancelled"
        assert stopped.error == "Stopped by user."
        assert stopped.trace == [{"kind": "step", "tool": "read_file", "target": "app.py"}]

        try:
            await runner
        except asyncio.CancelledError:
            pass
        assert cancelled_seen is True
        assert "turn-cancel-live" not in RUNNING

    asyncio.run(scenario())

    again = env.client.post(f"/user/projects/{env.project}/chat/turns/turn-cancel-live/cancel",
                            headers=env.headers)
    assert again.status_code == 200, again.text
    assert again.json()["status"] == "cancelled"
    assert again.json()["created_at"] > 0

    missing = env.client.post(f"/user/projects/{env.project}/chat/turns/turn-missing/cancel",
                              headers=env.headers)
    assert missing.status_code == 404


def test_list_chat_turns_returns_history_with_created_at_for_cross_device_sync(env, monkeypatch) -> None:
    import evariste.api.routers.agent_gateway as gateway
    import evariste.services.apply_session as apply_session

    async def quick_turn(req, **kw):
        return SimpleNamespace(message=SimpleNamespace(content=f"reply:{req.messages[-1].content}"),
                               tool_rounds_used=1, finish_reason="stop")

    monkeypatch.setattr(gateway, "run_agent_turn", quick_turn)
    monkeypatch.setattr(apply_session, "open_apply_session", lambda **kw: None)

    for idx, cid in enumerate(("chat-a", "chat-b", "chat-a"), start=1):
        r = env.client.post(
            f"/user/projects/{env.project}/ask",
            headers=env.headers,
            json={**BODY, "turn_id": f"turn-sync-{idx}", "chat_id": cid,
                  "messages": [{"role": "user", "content": f"q{idx}"}]},
        )
        assert r.status_code == 200, r.text

    listed = env.client.get(f"/user/projects/{env.project}/chat/turns?limit=50",
                            headers=env.headers)
    assert listed.status_code == 200, listed.text
    rows = listed.json()
    by_id = {row["id"]: row for row in rows}
    assert {"turn-sync-1", "turn-sync-2", "turn-sync-3"} <= set(by_id)
    assert by_id["turn-sync-1"]["chat_id"] == "chat-a"
    assert by_id["turn-sync-1"]["created_at"] > 0
    assert by_id["turn-sync-1"]["response"]["reply"] == "reply:q1"
    assert by_id["turn-sync-2"]["chat_id"] == "chat-b"
    assert by_id["turn-sync-3"]["response"]["reply"] == "reply:q3"
