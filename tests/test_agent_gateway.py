"""Tests for :mod:`evariste.api.routers.agent_gateway`."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from evariste.api.routers.agent_gateway import make_agent_router
from evariste.services.graph_cache import GraphCache
from evariste.services.events import EventStore
from evariste.api.routers.ingestion import make_router
from evariste.graph.digest import canonical_version
from evariste.repositories import Store


def _tiny_payload() -> dict:
    return {
        "nodes": [
            {"id": "m.foo", "label": "foo", "kind": "function",
             "file": "m.py", "line": 1, "end_line": 5},
        ],
        "edges": [],
    }


@pytest.fixture
def agent_app(tmp_path: Path):
    store = Store(db_path=tmp_path / "tenants.db")
    cache = GraphCache(max_entries=8)
    events = EventStore()
    app = FastAPI()
    app.include_router(make_router(store, cache))
    app.include_router(make_agent_router(store, cache, events))
    return store, cache, TestClient(app)


def test_agent_turn_requires_snapshot(agent_app) -> None:
    store, _cache, client = agent_app
    _tenant, raw_key = store.tenants.create()
    r = client.post(
        "/v1/agent/turn",
        json={
            "provider": "openai",
            "model": "gpt-4o",
            "llm_api_key": "sk-test-fake-not-sent",
            "messages": [{"role": "user", "content": "hi"}],
        },
        headers={"Authorization": f"Bearer {raw_key}"},
    )
    assert r.status_code == 400
    assert "snapshot" in r.json()["detail"]


def test_agent_turn_openai_happy_path(agent_app) -> None:
    store, _cache, client = agent_app
    _tenant, raw_key = store.tenants.create()
    pl = _tiny_payload()
    vr = client.post(
        "/v1/scan",
        json=pl,
        headers={
            "Authorization": f"Bearer {raw_key}",
            "X-Evariste-Version": canonical_version(pl),
        },
    )
    assert vr.status_code == 201, vr.text

    with patch(
        "evariste.api.routers.agent_gateway.complete_openai",
        new_callable=AsyncMock,
    ) as m_openai:
        m_openai.return_value = ("All good.", [])
        r = client.post(
            "/v1/agent/turn",
            json={
                "provider": "openai",
                "model": "gpt-4o",
                "llm_api_key": "sk-openai-fake",
                "messages": [{"role": "user", "content": "Summarize the project."}],
                "max_tool_rounds": 3,
            },
            headers={"Authorization": f"Bearer {raw_key}"},
        )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["message"]["role"] == "assistant"
    assert body["message"]["content"] == "All good."
    m_openai.assert_called_once()
    from evariste.mcp.registry import LLM_DESC_CAP, LLM_TOOL_NAMES
    sent = m_openai.call_args.kwargs.get("tools") or []
    if sent:
        names = {t["function"]["name"] for t in sent}
        assert names == set(LLM_TOOL_NAMES)
        assert all(len(t["function"]["description"]) <= LLM_DESC_CAP for t in sent)


def test_agent_turn_invokes_tool_then_stops(agent_app) -> None:
    store, _cache, client = agent_app
    _tenant, raw_key = store.tenants.create()
    pl = _tiny_payload()
    vr = client.post(
        "/v1/scan",
        json=pl,
        headers={
            "Authorization": f"Bearer {raw_key}",
            "X-Evariste-Version": canonical_version(pl),
        },
    )
    assert vr.status_code == 201, vr.text

    async def _fake_openai(**kwargs):
        msgs = kwargs.get("messages") or []
        if len(msgs) <= 2:
            return None, [{"id": "call_1", "name": "seek", "arguments": {"query": "foo"}}]
        return "Done after seek.", []

    with patch(
        "evariste.api.routers.agent_gateway.complete_openai",
        side_effect=_fake_openai,
    ):
        r = client.post(
            "/v1/agent/turn",
            json={
                "provider": "openai",
                "model": "gpt-4o",
                "llm_api_key": "sk-openai-fake",
                "messages": [{"role": "user", "content": "Who are you?"}],
                "max_tool_rounds": 6,
            },
            headers={"Authorization": f"Bearer {raw_key}"},
        )
    assert r.status_code == 200, r.text
    body = r.json()
    assert "Done after seek" in body["message"]["content"]
    assert body["tool_rounds_used"] >= 1


def test_invoke_tool(agent_app) -> None:
    store, _cache, client = agent_app
    _tenant, raw_key = store.tenants.create()
    pl = _tiny_payload()
    vr = client.post(
        "/v1/scan",
        json=pl,
        headers={
            "Authorization": f"Bearer {raw_key}",
            "X-Evariste-Version": canonical_version(pl),
        },
    )
    assert vr.status_code == 201, vr.text

    with patch(
        "evariste.api.routers.agent_gateway.invoke_tool_for_tenant",
        return_value="stub-tool-text",
    ):
        r = client.post(
            "/v1/agent/invoke-tool",
            json={"name": "compass", "arguments": {}},
            headers={"Authorization": f"Bearer {raw_key}"},
        )
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True, "text": "stub-tool-text"}


def _scanned(agent_app):
    store, cache, client = agent_app
    tenant, raw_key = store.tenants.create()
    pl = _tiny_payload()
    vr = client.post("/v1/scan", json=pl, headers={
        "Authorization": f"Bearer {raw_key}", "X-Evariste-Version": canonical_version(pl)})
    assert vr.status_code == 201, vr.text
    return store, cache, tenant


def test_a_long_tool_result_is_cut_with_a_way_to_read_the_rest() -> None:
    from evariste.api.routers.agent_gateway import cap_tool_result

    assert cap_tool_result("short") == "short"
    cut = cap_tool_result("x" * 50, limit=10)
    assert cut.startswith("x" * 10) and "of 50 characters" in cut and "start_line" in cut


def test_old_results_become_stubs_in_one_batch_past_the_threshold() -> None:
    from evariste.api.routers.agent_gateway import compact_tool_results

    msgs = [{"role": "tool", "name": "read_file", "content": "y" * 40} for _ in range(4)]
    live = [(r + 1, m) for r, m in enumerate(msgs)]
    assert compact_tool_results(live, 4, keep=2, at=1000) == live
    left = compact_tool_results(live, 4, keep=2, at=60)
    assert [r for r, _ in left] == [3, 4]
    assert all("dropped to save tokens" in m["content"] for m in msgs[:2])
    assert msgs[2]["content"] == "y" * 40 and msgs[3]["content"] == "y" * 40


def test_a_long_turn_stops_resending_old_tool_results(agent_app) -> None:
    store, cache, tenant = _scanned(agent_app)
    from evariste.api.routers.agent_gateway import AgentTurnRequest, run_agent_turn
    import asyncio

    seen: list = []

    async def _fake_openai(**kwargs):
        tools = [m for m in kwargs["messages"] if m.get("role") == "tool"]
        seen.append([len(m["content"]) for m in tools])
        if len(seen) < 7:
            return None, [{"id": f"c{len(seen)}", "name": "seek", "arguments": {"query": "foo"}}]
        return "done", []

    with patch("evariste.api.routers.agent_gateway.complete_openai", side_effect=_fake_openai), \
            patch("evariste.api.routers.agent_gateway.mcp_tool_result_text", return_value="z" * 70_000):
        asyncio.run(run_agent_turn(
            AgentTurnRequest(provider="openai", model="gpt-4o", llm_api_key="sk-fake-123",
                             messages=[{"role": "user", "content": "find foo"}], max_tool_rounds=8),
            tenant_id=tenant.id, store=store, cache=cache, events=EventStore()))
    last = seen[-1]
    assert max(last) <= 32_200
    assert min(last) < 500
    assert last[-1] > 30_000


def test_a_mapped_turn_does_not_send_the_change_map_twice(agent_app) -> None:
    store, cache, tenant = _scanned(agent_app)
    from evariste.api.routers.agent_gateway import AgentTurnRequest, run_agent_turn
    import asyncio

    sent: dict = {}

    async def _fake_openai(**kwargs):
        sent["system"] = kwargs["messages"][0]["content"]
        sent["tools"] = kwargs["tools"]
        return "ok", []

    with patch("evariste.api.routers.agent_gateway.complete_openai", side_effect=_fake_openai), \
            patch("evariste.agent.recall.recall_card_safe", return_value="SECOND COPY"):
        asyncio.run(run_agent_turn(
            AgentTurnRequest(provider="openai", model="gpt-4o", llm_api_key="sk-fake-123",
                             messages=[{"role": "user", "content": "find foo"}]),
            tenant_id=tenant.id, store=store, cache=cache, events=EventStore(),
            extra_system="CHANGE MAP: foo", mapped=True))
    assert "CHANGE MAP: foo" in sent["system"] and "SECOND COPY" not in sent["system"]
    assert sent["tools"] == []
