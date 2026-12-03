import json
import sqlite3
from types import SimpleNamespace

import pytest

from evariste.repositories import Store
from evariste.services import databases as dbs
from evariste.services.project_tools import project_tool_runner
from evariste.services.repo_workspace import project_dir


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("EVARISTE_WORKSPACE_ROOT", str(tmp_path / "ws"))
    monkeypatch.setenv("EVARISTE_SECRET_KEY_FILE", str(tmp_path / "secret.key"))
    store = Store(tmp_path / "t.db")
    tenant, _key = store.tenants.create()
    proj = store.projects.create(tenant_id=tenant.id, name="webapp")
    root = project_dir(tenant.id, proj.id)
    root.mkdir(parents=True)

    def sqlite_db(name: str) -> str:
        path = root / f"{name}.sqlite"
        con = sqlite3.connect(path)
        con.execute("create table users (id integer primary key, email text)")
        con.execute("insert into users (email) values ('test@example.com')")
        con.commit()
        con.close()
        return f"sqlite:///{path}"

    return SimpleNamespace(store=store, t=tenant.id, p=proj.id, root=root, sqlite_db=sqlite_db)


def _count(url: str) -> int:
    con = sqlite3.connect(url.removeprefix("sqlite:///"))
    try:
        return con.execute("select count(*) from users").fetchone()[0]
    finally:
        con.close()


def test_reads_are_told_apart_from_writes() -> None:
    assert dbs.is_read("SELECT email FROM users WHERE email = 'drop table x'", "postgres")
    assert dbs.is_read("WITH a AS (SELECT 1) SELECT * FROM a", "postgres")
    assert not dbs.is_read("SELECT 1; DELETE FROM users", "postgres")
    assert not dbs.is_read("SELECT * INTO copy FROM users", "sqlserver")
    assert not dbs.is_read("EXPLAIN ANALYZE DELETE FROM users", "postgres")
    assert not dbs.is_read("PRAGMA journal_mode = DELETE", "sqlite")
    assert dbs.statements("CREATE TABLE a(x int)\nGO\nINSERT INTO a VALUES (1);\ngo", "sqlserver") == [
        "CREATE TABLE a(x int)", "INSERT INTO a VALUES (1);"]


def test_ef_script_bom_is_stripped_before_sql_server() -> None:
    """dotnet-ef writes a UTF-8 BOM; pymssql/SQL Server rejects it as syntax."""
    assert dbs._clean_sql("\ufeffCREATE TABLE t(id int)") == "CREATE TABLE t(id int)"
    assert dbs._clean_sql("\xef\xbb\xbfCREATE TABLE t(id int)") == "CREATE TABLE t(id int)"
    assert dbs._clean_sql("CREATE TABLE t(id int)") == "CREATE TABLE t(id int)"


def test_connection_strings_are_read_without_showing_the_password() -> None:
    ado = dbs.parts("Data Source=8.8.4.4,1433;Initial Catalog=AUTHDB_TEST;user=u;password=s3cret")
    assert (ado["engine"], ado["host"], ado["port"], ado["database"]) == (
        "sqlserver", "8.8.4.4", 1433, "AUTHDB_TEST")
    url = dbs.parts("postgresql://appuser:p%40ss@db.example.org:5432/appdb?sslmode=require")
    assert (url["host"], url["database"], url["password"]) == ("db.example.org", "appdb", "p@ss")


def test_dead_seal_explains_instead_of_empty_tds_host(project, monkeypatch) -> None:
    """When Fernet can't decrypt, unseal returns {} — never hand pymssql an empty host."""
    row = dbs.save(project.store, project.t, project.p, name="login-prod",
                   url="Data Source=8.8.4.4,1433;Initial Catalog=LOGIN;user=u;password=p",
                   kind="production")
    monkeypatch.setattr(dbs, "unseal", lambda _token: {})
    with pytest.raises(dbs.DatabaseError, match="cannot be read|secret key"):
        dbs._parts_of(row)
    with pytest.raises(dbs.DatabaseError, match="cannot be read|Secrets"):
        dbs.run_sql(project.store, project.t, project.p, "login-prod", "select 1")


def test_dead_named_seal_heals_from_secrets(project, monkeypatch) -> None:
    """Chat uses ProjectDatabase.url_sealed; if that blob is dead but Secrets still
    decrypt, re-seal from the bound env var instead of nagging the user."""
    from evariste.core.secrets import unseal
    from evariste.services.environment import put_vars

    url = "Data Source=8.8.4.4,1433;Initial Catalog=AUTHDB;user=u;password=p"
    # Setting a connection-string Secret auto-maps a named DB.
    put_vars(project.store, project.t, project.p,
             set_vars={"ConnectionStrings__serverLoginConnection": url})
    row = project.store.databases.get(project.t, project.p, "authdb")
    assert row is not None
    monkeypatch.setattr(dbs, "url_of", lambda _row: "")
    healed, fresh = dbs.ensure_url(project.store, project.t, project.p, row)
    assert healed == url
    assert unseal(fresh["url_sealed"]).get("url") == url
    p = dbs._parts_of(row, project.store, project.t, project.p)
    assert p["host"] == "8.8.4.4" and p["database"] == "AUTHDB"


def test_secret_and_named_db_stay_mapped_on_drift(project) -> None:
    """Secrets URL is source of truth; a different named-DB copy is overwritten."""
    from evariste.core.secrets import unseal
    from evariste.services.environment import put_vars
    from evariste.services.test_database import custom_env

    old = "Data Source=8.8.4.4,1433;Initial Catalog=AUTHDB;user=u;password=old"
    new = "Data Source=8.8.4.4,1433;Initial Catalog=AUTHDB;user=u;password=new"
    put_vars(project.store, project.t, project.p,
             set_vars={"ConnectionStrings__serverLoginConnection": old})
    row = project.store.databases.get(project.t, project.p, "authdb")
    assert row is not None and unseal(row["url_sealed"]).get("url") == old
    # Force drift without going through put_vars sync.
    from evariste.core.secrets import seal
    project.store.databases.put(
        project.t, project.p, row["id"], url_sealed=seal({"url": old}),
    )
    put_vars(project.store, project.t, project.p,
             set_vars={"ConnectionStrings__serverLoginConnection": new})
    assert custom_env(project.store, project.t, project.p)[
        "ConnectionStrings__serverLoginConnection"] == new
    url, fresh = dbs.ensure_url(
        project.store, project.t, project.p,
        project.store.databases.get(project.t, project.p, "authdb"),
    )
    assert url == new
    assert unseal(fresh["url_sealed"]).get("url") == new


def test_a_test_database_runs_writes_and_production_waits_for_a_click(project) -> None:
    test_url, prod_url = project.sqlite_db("login_test"), project.sqlite_db("login_prod")
    dbs.save(project.store, project.t, project.p, name="login-test", url=test_url, kind="test")
    prod = dbs.save(project.store, project.t, project.p, name="login-prod", url=prod_url, kind="production")
    assert prod["policy"] == "approve"

    read = dbs.run_sql(project.store, project.t, project.p, "login-prod", "select email from users")
    assert read["rows"] == [["test@example.com"]] and read["committed"] is False

    dbs.run_sql(project.store, project.t, project.p, "login-test",
                "insert into users (email) values ('b@x.co')", write=True)
    assert _count(test_url) == 2

    asked = dbs.run_sql(project.store, project.t, project.p, "login-prod",
                        "delete from users", write=True, reason="clean up")
    assert asked["status"] == "approval_required" and _count(prod_url) == 1

    done = dbs.decide(project.store, project.t, project.p, asked["approval_id"], approve=True, user_id="usr_1")
    assert done["status"] == "done" and _count(prod_url) == 0
    with pytest.raises(dbs.DatabaseError):
        dbs.decide(project.store, project.t, project.p, asked["approval_id"], approve=True, user_id="usr_1")


def test_a_rejected_write_never_runs_and_read_only_refuses(project) -> None:
    url = project.sqlite_db("prod")
    dbs.save(project.store, project.t, project.p, name="prod", url=url, kind="production")
    asked = dbs.run_sql(project.store, project.t, project.p, "prod", "delete from users", write=True)
    dbs.decide(project.store, project.t, project.p, asked["approval_id"], approve=False, user_id="usr_1")
    assert _count(url) == 1
    dbs.save(project.store, project.t, project.p, name="locked", url=url, kind="production", policy="read")
    with pytest.raises(dbs.DatabaseError, match="read-only"):
        dbs.run_sql(project.store, project.t, project.p, "locked", "delete from users", write=True)
    with pytest.raises(dbs.DatabaseError, match="cannot run writes unasked"):
        dbs.save(project.store, project.t, project.p, name="bad", url=url, kind="production", policy="open")


def test_query_tool_refuses_a_write_dressed_as_a_read(project) -> None:
    url = project.sqlite_db("t")
    dbs.save(project.store, project.t, project.p, name="t", url=url, kind="test")
    run = project_tool_runner(project.store, project.t, project.p, None, "usr_1")
    out = json.loads(run("db_query", {"database": "t", "sql": "delete from users"}))
    assert "db_execute" in out["error"] and _count(url) == 1
    listed = json.loads(run("db_list", {}))
    assert listed["databases"][0]["name"] == "t"
    assert run("read_file", {"path": "x"}) is None


def test_read_only_turns_change_no_database(project) -> None:
    url = project.sqlite_db("t")
    dbs.save(project.store, project.t, project.p, name="t", url=url, kind="test")
    run = project_tool_runner(project.store, project.t, project.p, None, "usr_1", read_only=True)
    out = json.loads(run("db_execute", {"database": "t", "sql": "delete from users", "reason": "x"}))
    assert "read-only" in out["error"] and _count(url) == 1


def test_retarget_url_keeps_credentials_and_swaps_catalog() -> None:
    from evariste.services.databases import retarget_url
    ado = "Server=tcp:db.database.windows.net,1433;Database=AUTHDB;User Id=a;Password=secret;"
    out = retarget_url(ado, "AUTHDB_ACME")
    assert "Database=AUTHDB_ACME" in out and "Password=secret" in out
    assert "AUTHDB;" not in out.split("Database=")[1]
    pg = retarget_url("postgresql://u:p@db.example:5432/old?sslmode=require", "newdb")
    assert pg == "postgresql://u:p@db.example:5432/newdb?sslmode=require"


def test_env_tools_set_rename_and_unset(project) -> None:
    from evariste.services.test_database import custom_env

    run = project_tool_runner(project.store, project.t, project.p, None, "usr_1")
    set_out = json.loads(run("env_set", {"name": "MY_KEY", "value": "secret"}))
    assert set_out["ok"] and custom_env(project.store, project.t, project.p)["MY_KEY"] == "secret"
    renamed = json.loads(run("env_set", {
        "name": "MY_KEY_V2", "value": "secret", "rename_from": "MY_KEY",
    }))
    assert renamed.get("renamed_from") == "MY_KEY"
    env = custom_env(project.store, project.t, project.p)
    assert "MY_KEY" not in env and env["MY_KEY_V2"] == "secret"
    listed = json.loads(run("env_list", {}))
    assert "vars" in listed
    assert json.loads(run("env_unset", {"name": "MY_KEY_V2"}))["ok"]
    assert "MY_KEY_V2" not in custom_env(project.store, project.t, project.p)
    refused = json.loads(project_tool_runner(
        project.store, project.t, project.p, None, "usr_1", read_only=True,
    )("env_set", {"name": "X", "value": "1"}))
    assert "read-only" in refused["error"]


def test_a_sqlite_file_outside_the_project_is_refused(project, tmp_path) -> None:
    with pytest.raises(dbs.DatabaseError, match="inside the project"):
        dbs.save(project.store, project.t, project.p, name="mine", url=f"sqlite:///{tmp_path / 't.db'}")



def test_fly_managed_postgres_hosts_are_allowed(project, monkeypatch) -> None:
    monkeypatch.delenv("EVARISTE_ALLOW_PRIVATE_DB", raising=False)
    row = dbs.save(
        project.store, project.t, project.p, name="example-fly",
        url="postgresql://fly-user:s3cret@direct.example.flympg.net/fly-db",
        kind="production",
    )
    assert row["name"] == "example-fly"


def test_internal_hosts_are_refused(project, monkeypatch) -> None:
    monkeypatch.delenv("EVARISTE_ALLOW_PRIVATE_DB", raising=False)
    with pytest.raises(dbs.DatabaseError, match="internal address"):
        dbs.save(project.store, project.t, project.p, name="local",
                 url="postgresql://u:p@127.0.0.1:5432/app", kind="test")


def test_live_and_the_shell_get_test_databases_never_production(project) -> None:
    test_url, prod_url = project.sqlite_db("login_test"), project.sqlite_db("login_prod")
    binding = [{"service": "acme/backend-login-mvp", "var": "ConnectionStrings__serverLoginConnection"}]
    dbs.save(project.store, project.t, project.p, name="login-test", url=test_url, kind="test", bindings=binding)
    dbs.save(project.store, project.t, project.p, name="login-prod", url=prod_url, kind="production",
             bindings=binding)
    by_repo = dbs.test_env_by_repo(project.store, project.t, project.p,
                                   ["acme__backend-login-mvp", "acme__frontend-mvp"])
    assert by_repo == {"acme__backend-login-mvp": {"ConnectionStrings__serverLoginConnection": test_url}}
    assert dbs.without_production(project.store, project.t, project.p,
                                  {"A": prod_url, "B": test_url}) == {"B": test_url}
    env = dbs.shell_env(project.store, project.t, project.p, ["acme__backend-login-mvp"])
    assert env["ConnectionStrings__serverLoginConnection"] == test_url
    assert prod_url not in env.values()


def test_routes_save_query_and_approve(tmp_path, monkeypatch) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from evariste.api.errors import install_error_handlers
    from evariste.api.routers import make_user_router

    monkeypatch.setenv("EVARISTE_PUBLIC_SIGNUP", "1")
    monkeypatch.setenv("EVARISTE_WORKSPACE_ROOT", str(tmp_path / "ws"))
    monkeypatch.setenv("EVARISTE_SECRET_KEY_FILE", str(tmp_path / "secret.key"))
    store = Store(db_path=tmp_path / "t.db")
    app = FastAPI()
    app.state.store = store
    app.include_router(make_user_router())
    install_error_handlers(app)
    client = TestClient(app)
    reg = client.post("/user/register", json={"email": "a@b.c", "display_name": "A"}).json()
    h = {"Authorization": f"Bearer {reg['api_key']}"}
    pid = client.post("/user/projects", headers=h, json={"name": "App"}).json()["id"]
    root = project_dir(reg["tenant_id"], pid)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "prod.sqlite"
    con = sqlite3.connect(path)
    con.execute("create table users (id integer primary key)")
    con.execute("insert into users default values")
    con.commit()
    con.close()

    base = f"/user/projects/{pid}/databases"
    made = client.post(base, headers=h, json={"name": "prod", "url": f"sqlite:///{path}",
                                               "kind": "production"})
    assert made.status_code == 200, made.text
    assert made.json()["policy"] == "approve" and "url" not in made.json()
    db_id = made.json()["id"]

    read = client.post(f"{base}/{db_id}/sql", headers=h, json={"sql": "select count(*) from users"})
    assert read.status_code == 200 and read.json()["rows"] == [[1]]
    unconfirmed = client.post(f"{base}/{db_id}/sql", headers=h, json={"sql": "delete from users"})
    assert unconfirmed.status_code == 409

    asked = dbs.run_sql(store, reg["tenant_id"], pid, "prod", "delete from users", write=True)
    listed = client.get(base, headers=h).json()
    assert listed["approvals"][0]["status"] == "pending" and listed["approvals"][0]["sql"] == "delete from users"
    done = client.post(f"/user/projects/{pid}/db-approvals/{asked['approval_id']}", headers=h,
                       json={"approve": True})
    assert done.status_code == 200 and done.json()["status"] == "done"
    again = client.post(f"/user/projects/{pid}/db-approvals/{asked['approval_id']}", headers=h,
                        json={"approve": True})
    assert again.status_code == 409


def test_the_prompt_lists_databases_and_their_rules(project) -> None:
    dbs.save(project.store, project.t, project.p, name="company-test", url=project.sqlite_db("c"),
             kind="test", notes="TESTCOMPANY")
    dbs.save(project.store, project.t, project.p, name="login-prod", url=project.sqlite_db("l"),
             kind="production")
    text = dbs.prompt_block(project.store, project.t, project.p)
    assert "company-test" in text and "TESTCOMPANY" in text
    assert "writes wait for the user's Approve" in text
    assert "password" not in text.lower()


def test_ef_migrate_invokes_dotnet_ef_shim(project, tmp_path, monkeypatch) -> None:
    """tool-path installs expose ``dotnet-ef``, not ``dotnet ef`` — migrate must call the shim."""
    from pathlib import Path

    repo = project.root / "authservice"
    mig = repo / "Login.Infrastructure"
    web = repo / "Login.Api"
    (mig / "Migrations").mkdir(parents=True)
    (mig / "Login.Infrastructure.csproj").write_text("<Project/>", encoding="utf-8")
    (mig / "Migrations" / "XModelSnapshot.cs").write_text("// snapshot", encoding="utf-8")
    web.mkdir(parents=True)
    (web / "Login.Api.csproj").write_text(
        '<Project Sdk="Microsoft.NET.Sdk.Web"></Project>', encoding="utf-8")
    dbs.save(project.store, project.t, project.p, name="login-test", url=project.sqlite_db("login"),
             kind="test", policy="open",
             bindings=[{"service": "authservice", "var": "ConnectionStrings__Default"}])
    session = SimpleNamespace(root=str(project.root), branch="main",
                              repos=[SimpleNamespace(name="authservice", path=str(repo))])
    ef = tmp_path / "dotnet-ef"
    ef.write_text("#!/bin/true", encoding="utf-8")
    seen: list = []

    def fake_run(cmd, cwd, env, timeout):
        seen.append(cmd)
        out = Path(cmd[cmd.index("-o") + 1])
        out.write_text("-- generated\nCREATE TABLE t(id int);\n", encoding="utf-8")
        return {"ok": True, "exit_code": 0, "output": "ok"}

    monkeypatch.setattr(dbs, "_dotnet", lambda _ver="8.0": ("dotnet", ef, {"PATH": str(tmp_path)}))
    monkeypatch.setattr(dbs, "_run", fake_run)
    out = dbs.migrate(project.store, project.t, project.p, session, repo="authservice",
                      ref="login-test", reason="apply Teams")
    assert seen and seen[0][0] == str(ef)
    assert "ef" not in seen[0][:2]  # not ``dotnet ef …``
    assert out.get("applied") or out.get("ok") is not False
