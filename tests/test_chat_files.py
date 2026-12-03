"""Files from the user's computer: stored in SQL under hard limits, and sent
to every provider in its own format."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from evariste.api.errors import install_error_handlers
from evariste.api.routers import make_user_router
from evariste.repositories import Store

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
PDF = b"%PDF-1.7\n" + b"\x00" * 32
BODY = {"provider": "anthropic", "model": "claude-x", "llm_api_key": "sk-user-key",
        "messages": [{"role": "user", "content": "what is on this screen?"}]}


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
        return SimpleNamespace(message=SimpleNamespace(content="a login form"),
                               tool_rounds_used=0, finish_reason="stop")

    import evariste.api.routers.agent_gateway as gateway
    import evariste.services.apply_session as apply_session

    monkeypatch.setattr(gateway, "run_agent_turn", fake_turn)
    monkeypatch.setattr(apply_session, "open_apply_session", lambda **kw: None)
    monkeypatch.setattr(apply_session, "close_apply_session", lambda s: None)

    def upload(data: bytes, name: str = "f", project: str = project["id"]):
        return client.post(f"/user/projects/{project}/files", params={"name": name},
                           content=data, headers=headers)

    return SimpleNamespace(client=client, headers=headers, store=store, upload=upload,
                           tenant=reg["tenant_id"], project=project["id"], seen=seen)


def test_upload_reads_the_type_from_the_bytes(env) -> None:
    img = env.upload(PNG, "screen.png").json()
    assert img["kind"] == "image" and img["mime"] == "image/png" and img["size"] == len(PNG)
    assert img["id"].startswith("file_")
    assert env.upload(PNG, "again.png").json()["id"] == img["id"]
    assert env.upload(PDF, "spec.pdf").json()["kind"] == "pdf"
    assert env.upload("notes: é".encode(), "../../notes.md").json() == {
        **env.upload("notes: é".encode()).json(), "name": "notes.md"}
    assert env.upload(b"\x00\x01binary").status_code == 415
    assert env.upload(b"").status_code == 415
    assert env.upload(b"x" * (5 * 1024 * 1024 + 1)).status_code == 413
    assert env.upload(PNG, project="prj_nope").status_code == 404


def test_account_quota_drops_the_files_used_longest_ago(env) -> None:
    files = env.store.chat_files
    a = files.put(env.tenant, project_id=None, name="a", kind="text", mime="text/plain",
                  data=b"a" * 40, quota=100)
    b = files.put(env.tenant, project_id=None, name="b", kind="text", mime="text/plain",
                  data=b"b" * 40, quota=100)
    from sqlalchemy import update

    from evariste.db.models import ChatFile
    with env.store.db.session() as s:
        s.execute(update(ChatFile).where(ChatFile.id == a.id).values(created_at=100))
        s.execute(update(ChatFile).where(ChatFile.id == b.id).values(created_at=200))
    # ``a`` is older but was just used, so ``b`` is the one to go.
    files.take(env.tenant, [a.id])
    files.put(env.tenant, project_id=None, name="c", kind="text", mime="text/plain",
              data=b"c" * 40, quota=100)
    assert set(files.take(env.tenant, [a.id, b.id])) == {a.id}
    assert files.usage(env.tenant) == (2, 80)


def test_ask_sends_images_beside_the_text(env) -> None:
    img = env.upload(PNG, "screen.png").json()
    note = env.upload(b"the button is broken", "bug.txt").json()
    attachments = [{"name": "screen.png", "file_id": img["id"]},
                   {"name": "bug.txt", "file_id": note["id"]}]
    r = env.client.post(f"/user/projects/{env.project}/ask", headers=env.headers,
                        json={**BODY, "attachments": attachments})
    assert r.status_code == 200, r.text
    last = env.seen["req"].messages[-1]
    assert '<file name="bug.txt">\nthe button is broken\n</file>' in last.content
    assert '<file name="screen.png" kind="image">' in last.content
    assert [(m["name"], m["mime"]) for m in last.media] == [("screen.png", "image/png")]

    gone = {"name": "x.png", "file_id": "file_0000000000000000"}
    r = env.client.post(f"/user/projects/{env.project}/ask", headers=env.headers,
                        json={**BODY, "attachments": [gone]})
    assert r.status_code == 404


def test_each_provider_gets_its_own_media_blocks() -> None:
    from evariste.services.agent_providers import (
        _openai_history_to_anthropic, sanitize_openai_messages,
    )

    media = [{"name": "s.png", "kind": "image", "mime": "image/png", "data": "aGk="},
             {"name": "d.pdf", "kind": "pdf", "mime": "application/pdf", "data": "aGk="}]
    msgs = [{"role": "system", "content": "SYS"},
            {"role": "user", "content": "look", "media": media}]

    openai = sanitize_openai_messages(msgs)[1]
    assert "media" not in openai
    assert openai["content"] == [
        {"type": "text", "text": "look"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}},
        {"type": "file", "file": {"filename": "d.pdf",
                                  "file_data": "data:application/pdf;base64,aGk="}},
    ]

    _system, anth = _openai_history_to_anthropic(msgs)
    assert anth[0]["content"][1:] == [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGk="}},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                        "data": "aGk="}},
    ]


def test_gemini_gets_inline_data(monkeypatch) -> None:
    import asyncio

    import httpx

    from evariste.services.agent_providers import complete_gemini

    sent: Dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await complete_gemini(client=client, model="gemini-x", tools=[], api_key="k",
                                  messages=[{"role": "user", "content": "look", "media": [
                                      {"name": "s.png", "kind": "image", "mime": "image/png",
                                       "data": "aGk="}]}])

    asyncio.run(run())
    assert sent["contents"][0]["parts"] == [
        {"text": "look"}, {"inline_data": {"mime_type": "image/png", "data": "aGk="}}]
