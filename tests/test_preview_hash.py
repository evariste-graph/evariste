"""Permanent ``/p/{preview_hash}/`` Live links."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from evariste.api.errors import install_error_handlers
from evariste.api.routers import make_user_router
from evariste.api.routers.public_preview import router as public_preview_router
from evariste.repositories import Store
from evariste.repositories.projects import _mint_preview_hash

from test_projects_api import _h, client_and_key  # noqa: F401
from test_test_database import project  # noqa: F401


def test_mint_preview_hash_is_url_safe_and_stable_length() -> None:
    a, b = _mint_preview_hash(), _mint_preview_hash()
    assert a != b
    assert 16 <= len(a) <= 22
    assert "/" not in a and "+" not in a  # token_urlsafe alphabet


def test_ensure_preview_hash_persists(project) -> None:
    client, api_key, tid, store, pid = project
    h1 = store.projects.ensure_preview_hash(tid, pid)
    h2 = store.projects.ensure_preview_hash(tid, pid)
    assert h1 and h1 == h2
    row = store.projects.get(tid, pid)
    assert row is not None and row.preview_hash == h1

    empty = client.get(f"/user/projects/{pid}/workspace", headers=_h(api_key))
    assert empty.status_code == 200
    body = empty.json()
    assert body.get("preview_hash") == h1


def test_unknown_preview_hash_is_404(tmp_path) -> None:
    store = Store(db_path=tmp_path / "t.db")
    app = FastAPI()
    app.state.store = store
    app.include_router(make_user_router())
    app.include_router(public_preview_router)
    install_error_handlers(app)
    client = TestClient(app)
    r = client.get("/p/does-not-exist-hash-xx/")
    assert r.status_code == 404


def test_offline_permanent_link_is_503(project) -> None:
    client, api_key, tid, store, pid = project
    h = store.projects.ensure_preview_hash(tid, pid)
    app = client.app
    app.include_router(public_preview_router)
    r = client.get(f"/p/{h}/")
    assert r.status_code == 503
    assert b"Preview is offline" in r.content
