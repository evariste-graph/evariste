"""Tests for :mod:`evariste.api.routers` — user BFF surface."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from evariste.api.errors import install_error_handlers
from evariste.api.routers import make_user_router
from evariste.repositories import Store


@pytest.fixture
def user_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EVARISTE_PUBLIC_SIGNUP", "1")
    store = Store(db_path=tmp_path / "tenants.db")
    app = FastAPI()
    # Endpoints resolve ``store`` through ``Depends(_get_store)``
    # which reads ``request.app.state.store`` at request time —
    # must be attached BEFORE the first request fires.
    app.state.store = store
    app.include_router(make_user_router())
    install_error_handlers(app)
    return store, TestClient(app)


def test_register_requires_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EVARISTE_PUBLIC_SIGNUP", raising=False)
    store = Store(db_path=tmp_path / "t.db")
    app = FastAPI()
    app.state.store = store
    app.include_router(make_user_router())
    install_error_handlers(app)
    client = TestClient(app)
    r = client.post("/user/register", json={"email": "a@b.com"})
    assert r.status_code == 404


def test_register_me_keys_flow(user_client) -> None:
    store, client = user_client
    r = client.post(
        "/user/register",
        json={"email": "ada@example.com", "display_name": "Ada", "plan": "pro"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    key = body["api_key"]
    assert body["tenant_id"].startswith("tnt_")
    assert body["plan"] == "pro"

    m = client.get("/user/me", headers={"Authorization": f"Bearer {key}"})
    assert m.status_code == 200
    assert m.json()["email"] == "ada@example.com"

    k = client.post(
        "/user/keys",
        json={"label": "laptop"},
        headers={"Authorization": f"Bearer {key}"},
    )
    assert k.status_code == 200
    key2 = k.json()["api_key"]
    assert key2 != key

    listed = client.get("/user/keys", headers={"Authorization": f"Bearer {key}"})
    assert listed.status_code == 200
    assert len(listed.json()) >= 2

    rev = client.post(
        "/user/keys/revoke",
        json={"api_key": key2},
        headers={"Authorization": f"Bearer {key}"},
    )
    assert rev.status_code == 200


def test_install_hint_points_cursor_at_hosted_http_mcp(user_client) -> None:
    _store, client = user_client
    key = client.post("/user/register", json={"email": "hint@example.com"}).json()["api_key"]
    r = client.get("/user/install-hint", headers={"Authorization": f"Bearer {key}", "host": "gateway.example.com"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["mcp_url"] == "https://gateway.example.com/v1/mcp"
    assert body["websocket_url"] == "wss://gateway.example.com/v1/mcp/ws"
    server = body["cursor_config"]["mcpServers"]["evariste"]
    assert server["url"] == body["mcp_url"]
    assert server["headers"]["Authorization"] == "Bearer <YOUR_API_KEY>"


def test_openapi_lists_user_routes(user_client) -> None:
    _, client = user_client
    app = client.app
    schema = app.openapi()
    paths = schema.get("paths") or {}
    assert "/user/me" in paths
    assert "/user/register" in paths
    assert "/user/signup" in paths
    assert "/user/login" in paths
    assert "/user/repos" in paths
    assert "/user/logs" in paths


# --------------------------------------------------------------------------- #
# Auth v2 — signup / login / JWT sessions                                     #
# --------------------------------------------------------------------------- #


@pytest.fixture
def auth_client(user_client, monkeypatch: pytest.MonkeyPatch):
    # Pin the JWT secret so tests are deterministic and sessions
    # survive process-local reads.
    monkeypatch.setenv("EVARISTE_JWT_SECRET", "test-jwt-secret-xxxxxxxxxxxxxxxx")
    return user_client


def test_signup_disabled_without_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EVARISTE_PUBLIC_SIGNUP", raising=False)
    store = Store(db_path=tmp_path / "t.db")
    app = FastAPI()
    app.state.store = store
    app.include_router(make_user_router())
    install_error_handlers(app)
    client = TestClient(app)
    r = client.post("/user/signup",
                    json={"email": "a@b.com", "password": "hunter2!"})
    assert r.status_code == 404


def test_signup_creates_tenant_user_and_returns_jwt(auth_client) -> None:
    store, client = auth_client
    r = client.post(
        "/user/signup",
        json={"email": "ada@ex.com", "password": "hunter2secure",
              "display_name": "Ada"},
    )
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] > 60
    assert body["access_token"].count(".") == 2
    assert body["user"]["email"] == "ada@ex.com"
    assert body["user"]["role"] == "owner"
    # Tenant was created in the same transaction.
    assert body["user"]["tenant_id"].startswith("tnt_")
    # Audit log recorded the signup.
    rows = store.audit.list(body["user"]["tenant_id"])
    assert any(e.event == "user.signup" for e in rows)


def test_signup_duplicate_email_returns_409(auth_client) -> None:
    _, client = auth_client
    client.post("/user/signup",
                json={"email": "dup@x.com", "password": "hunter2secure"})
    r = client.post("/user/signup",
                    json={"email": "DUP@x.com", "password": "otherlongpass"})
    assert r.status_code == 409
    assert r.json()["detail"] == "email_taken"


def test_login_valid_credentials_returns_jwt(auth_client) -> None:
    _, client = auth_client
    client.post("/user/signup",
                json={"email": "bob@x.com", "password": "verysecret!"})
    r = client.post("/user/login",
                    json={"email": "bob@x.com", "password": "verysecret!"})
    assert r.status_code == 200
    tok = r.json()["access_token"]
    me = client.get("/user/me", headers={"Authorization": f"Bearer {tok}"})
    assert me.status_code == 200
    assert me.json()["email"] == "bob@x.com"


def test_login_bad_password_returns_401(auth_client) -> None:
    _, client = auth_client
    client.post("/user/signup",
                json={"email": "bob@x.com", "password": "verysecret!"})
    r = client.post("/user/login",
                    json={"email": "bob@x.com", "password": "wrong"})
    assert r.status_code == 401
    assert r.json()["detail"] == "invalid_credentials"


def test_login_unknown_email_returns_401(auth_client) -> None:
    _, client = auth_client
    r = client.post("/user/login",
                    json={"email": "ghost@x.com", "password": "whatever!"})
    assert r.status_code == 401


def test_jwt_and_apikey_both_authenticate_me(auth_client) -> None:
    """A tenant minted via /signup should accept both its JWT and the
    sk_live_ key auto-minted alongside the tenant."""
    store, client = auth_client
    r = client.post("/user/signup",
                    json={"email": "cat@x.com", "password": "hunter2secure"})
    tok = r.json()["access_token"]
    tenant_id = r.json()["user"]["tenant_id"]
    # Fish out the sk_live_ key via the dashboard listing (we can't
    # recover the raw from DB; mint a new one through the user path).
    k = client.post("/user/keys",
                    json={"label": "cli"},
                    headers={"Authorization": f"Bearer {tok}"})
    assert k.status_code == 200
    sk_key = k.json()["api_key"]
    # Both headers resolve to the same tenant on /me.
    j = client.get("/user/me", headers={"Authorization": f"Bearer {tok}"})
    a = client.get("/user/me", headers={"Authorization": f"Bearer {sk_key}"})
    assert j.status_code == 200 and a.status_code == 200
    assert j.json()["tenant_id"] == a.json()["tenant_id"] == tenant_id


# --------------------------------------------------------------------------- #
# Repos CRUD                                                                  #
# --------------------------------------------------------------------------- #


def test_repos_crud(auth_client) -> None:
    _, client = auth_client
    r = client.post("/user/signup",
                    json={"email": "r@x.com", "password": "verysecret!"})
    tok = r.json()["access_token"]
    H = {"Authorization": f"Bearer {tok}"}

    # Empty initially.
    assert client.get("/user/repos", headers=H).json() == []

    created = client.post("/user/repos", headers=H,
                          json={"name": "my-app", "provider": "github"})
    assert created.status_code == 201
    repo_id = created.json()["id"]

    listed = client.get("/user/repos", headers=H).json()
    assert len(listed) == 1 and listed[0]["id"] == repo_id

    deleted = client.delete(f"/user/repos/{repo_id}", headers=H)
    assert deleted.status_code == 200

    assert client.get("/user/repos", headers=H).json() == []
    # 404 on second delete.
    assert client.delete(f"/user/repos/{repo_id}", headers=H).status_code == 404


def test_repos_isolated_per_tenant(auth_client) -> None:
    """A user from tenant A must not see or delete tenant B's repos."""
    _, client = auth_client
    rA = client.post("/user/signup",
                     json={"email": "a@x.com", "password": "verysecret!"})
    rB = client.post("/user/signup",
                     json={"email": "b@x.com", "password": "verysecret!"})
    tokA = rA.json()["access_token"]
    tokB = rB.json()["access_token"]
    created = client.post("/user/repos",
                          headers={"Authorization": f"Bearer {tokA}"},
                          json={"name": "a-only"})
    repo_id = created.json()["id"]
    # B can't see it.
    listB = client.get("/user/repos",
                       headers={"Authorization": f"Bearer {tokB}"}).json()
    assert listB == []
    # B can't delete it (tenant scope on the DELETE).
    r = client.delete(f"/user/repos/{repo_id}",
                      headers={"Authorization": f"Bearer {tokB}"})
    assert r.status_code == 404


# --------------------------------------------------------------------------- #
# Audit log                                                                   #
# --------------------------------------------------------------------------- #


def test_logs_pagination_and_events(auth_client) -> None:
    _, client = auth_client
    r = client.post("/user/signup",
                    json={"email": "l@x.com", "password": "verysecret!"})
    tok = r.json()["access_token"]
    H = {"Authorization": f"Bearer {tok}"}
    # Produce a handful of events.
    for i in range(3):
        c = client.post("/user/repos", headers=H, json={"name": f"r{i}"})
        client.delete(f"/user/repos/{c.json()['id']}", headers=H)

    page = client.get("/user/logs?limit=4", headers=H).json()
    assert len(page["entries"]) == 4
    # Reverse chronological — newest first.
    assert page["entries"][0]["id"] > page["entries"][-1]["id"]
    # Audit metadata is parsed back into dict shape.
    repo_events = [e for e in page["entries"] if e["event"].startswith("repo.")]
    assert all(isinstance(e["metadata"], dict) for e in repo_events)
    # Second page via before_id cursor.
    cursor = page["next_cursor"]
    assert cursor is not None
    page2 = client.get(f"/user/logs?limit=4&before_id={cursor}",
                       headers=H).json()
    # All ids strictly smaller than the cursor.
    assert all(e["id"] < cursor for e in page2["entries"])


def test_logout_recorded(auth_client) -> None:
    store, client = auth_client
    r = client.post("/user/signup",
                    json={"email": "logout@x.com", "password": "verysecret!"})
    tok = r.json()["access_token"]
    tenant_id = r.json()["user"]["tenant_id"]
    client.post("/user/logout", headers={"Authorization": f"Bearer {tok}"})
    events = [e.event for e in store.audit.list(tenant_id)]
    assert "user.logout" in events
