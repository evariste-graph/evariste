"""Generated test databases, custom test credentials, and preview env."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from evariste.analysis import testdb
from evariste.agent.local import _scan_workspace_to_payload
from evariste.services import preview
from evariste.services.activity import project_stream
from evariste.services.test_database import preview_env

from test_architecture import _orm_backend
from test_projects_api import _h, client_and_key  # noqa: F401  (fixture)


def _with_mixins(root: Path) -> Path:
    app = root / "be"
    app.mkdir()
    (app / "models.py").write_text(
        "from sqlalchemy import ForeignKey, Integer, Text, Boolean\n"
        "from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column\n"
        "class Base(DeclarativeBase):\n    pass\n"
        "class IdMixin:\n"
        "    id: Mapped[int] = mapped_column(Integer, primary_key=True)\n"
        "class User(IdMixin, Base):\n"
        "    __tablename__ = 'users'\n"
        "    email: Mapped[str] = mapped_column(Text, unique=True, nullable=False)\n"
        "    password_hash: Mapped[str] = mapped_column('password', Text)\n"
        "    is_active: Mapped[bool] = mapped_column(Boolean, default=True)\n"
        "class Plan(IdMixin, Base):\n"
        "    __tablename__ = 'plans'\n"
        "    user_id: Mapped[int] = mapped_column(ForeignKey('users.id'), unique=True)\n"
        "    amount: Mapped[str] = mapped_column(Text)\n")
    return app


def test_sqlite_has_every_table_with_real_columns_and_valid_keys(tmp_path: Path) -> None:
    from evariste.scanner.engine import Graph, scan

    g = Graph()
    scan(str(_with_mixins(tmp_path)), graph=g, repo="be")
    out = tmp_path / "t.sqlite"
    built = testdb.build_sqlite(g, out, rows=5)

    assert [t["name"] for t in built["tables"]] == ["users", "plans"]
    users = built["tables"][0]
    assert users["columns"] == ["id", "email", "password", "is_active"]
    assert users["sample"][0]["email"].endswith("@example.test")
    assert users["sample"][0]["password"].startswith("test-")

    conn = sqlite3.connect(out)
    assert conn.execute("SELECT count(*) FROM plans p JOIN users u ON u.id = p.user_id").fetchone() == (5,)
    assert conn.execute("SELECT count(DISTINCT user_id) FROM plans").fetchone() == (5,)
    assert float(conn.execute("SELECT amount FROM plans").fetchone()[0]) > 0


def test_build_is_repeatable(tmp_path: Path) -> None:
    g = _orm_backend(tmp_path)
    a = testdb.build_sqlite(g, tmp_path / "a.sqlite")
    b = testdb.build_sqlite(g, tmp_path / "b.sqlite")
    assert [t["sample"] for t in a["tables"]] == [t["sample"] for t in b["tables"]]


def test_previews_never_inherit_server_secrets(monkeypatch) -> None:
    monkeypatch.setenv("AUTH_SECRET_KEY", "sk_live_server")
    monkeypatch.setenv("DATABASE_CONNECTION_URL", "postgresql://prod@db/prod")
    monkeypatch.setenv("NODE_OPTIONS", "--max-old-space-size=2048")
    env = preview.child_env({"DATABASE_URL": "sqlite:////tmp/t.sqlite"})
    assert "AUTH_SECRET_KEY" not in env and "DATABASE_CONNECTION_URL" not in env
    assert env["DATABASE_URL"] == "sqlite:////tmp/t.sqlite"
    assert env["NODE_OPTIONS"] == "--max-old-space-size=2048"
    assert "PATH" in env


def test_fastapi_backend_runs_with_its_own_venv(tmp_path: Path) -> None:
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "main.py").write_text("from fastapi import FastAPI\napp = FastAPI()\n")
    assert preview.detect(tmp_path, "/live/") is None
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / ".venv" / "bin" / "python").write_text("")
    spec = preview.detect(tmp_path, "/live/")
    assert spec is not None and spec.kind == "python"
    assert spec.cmd_for(9000)[:4] == [str(tmp_path / ".venv/bin/python"), "-m", "uvicorn", "app.main:app"]


@pytest.fixture()
def project(client_and_key, tmp_path: Path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("EVARISTE_WORKSPACE_ROOT", str(tmp_path / "ws"))
    monkeypatch.setenv("EVARISTE_SECRET_KEY", "test-secret-key")
    client, api_key, tid, store = client_and_key
    pid = client.post("/user/projects", headers=_h(api_key), json={"name": "Fam"}).json()["id"]
    repo = client.post("/user/repos", headers=_h(api_key), json={"name": "be"}).json()
    client.post(f"/user/projects/{pid}/repos/{repo['id']}", headers=_h(api_key))
    src = tmp_path / "src"
    src.mkdir()
    store.snapshots.put(tid, "v1", _scan_workspace_to_payload([("be", str(_with_mixins(src)))]),
                       stream=project_stream(pid))
    return client, api_key, tid, store, pid


def test_generate_then_preview_gets_the_sqlite_url(project) -> None:
    client, api_key, tid, store, pid = project
    empty = client.get(f"/user/projects/{pid}/test-db", headers=_h(api_key)).json()
    assert empty["mode"] == "generated" and empty["tables"] == [] and empty["env_names"] == []

    view = client.post(f"/user/projects/{pid}/test-db/generate", headers=_h(api_key)).json()
    assert {t["name"] for t in view["tables"]} == {"users", "plans"}
    assert view["engine"] == "SQLite" and view["url"].startswith("sqlite:///")
    assert "DATABASE_URL" in view["env_names"]
    assert preview_env(store, tid, pid)["DATABASE_URL"] == view["url"]


def test_custom_credentials_are_sealed_masked_and_checked(project, monkeypatch) -> None:
    client, api_key, tid, store, pid = project
    monkeypatch.setenv("DATABASE_CONNECTION_URL", "postgresql://app:prodpw@prod.example.com/app")
    bad = client.put(f"/user/projects/{pid}/test-db", headers=_h(api_key), json={
        "mode": "custom", "env": {"DATABASE_URL": "postgresql://app:prodpw@prod.example.com/app"}})
    assert bad.status_code == 422

    url = "postgresql://tester:s3cret-pw@test-db.example.com:5432/acme_test"
    view = client.put(f"/user/projects/{pid}/test-db", headers=_h(api_key), json={
        "mode": "custom", "env": {"DATABASE_URL": url}}).json()
    assert view["mode"] == "custom"
    assert view["custom"] == {"DATABASE_URL": "postgresql://•••@test-db.example.com:5432/acme_test"}
    assert "s3cret-pw" not in store.test_db.get(tid, pid).env_sealed
    assert preview_env(store, tid, pid)["DATABASE_URL"] == url

    back = client.put(f"/user/projects/{pid}/test-db", headers=_h(api_key),
                      json={"mode": "generated"}).json()
    assert back["mode"] == "generated"


def test_masked_handles_comma_separated_urls_and_invalid_ports() -> None:
    """Regression for EVARISTE-API-G: comma-separated origin lists and malformed
    port segments must mask cleanly instead of raising ValueError in urlsplit.port."""
    from evariste.services.test_database import masked

    got = masked({
        "CORS_ORIGINS": "http://localhost:5173,http://localhost:3000",
        "BAD_PORT": "postgresql://user:pw@db.example.com:notaport/app",
        "DATABASE_URL": "postgresql://user:pw@db.example.com:5432/app",
        "PLAIN_URL": "https://api.example.com/v1",
        "EMPTY": "",
    })
    assert got == {
        "CORS_ORIGINS": "•" * 8,
        "BAD_PORT": "•" * 8,
        "DATABASE_URL": "postgresql://•••@db.example.com:5432/app",
        "PLAIN_URL": "https://•••@api.example.com/v1",
        "EMPTY": "",
    }

