"""Tests for the product-manager sandbox.

These tests never start Docker and never talk to a hosted database.
The safety rails (production DSN detection, forbidden branches,
stripped DB env, refused deploy commands) are the load-bearing
behavior; the Docker compose files are asserted as text.
"""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from evariste.agent.local import _scan_workspace_to_payload
from evariste.cli.main import tool_main
from evariste.agent.product_manager import (
    SandboxError,
    assert_branch_allowed,
    assert_compose_safe,
    build_session,
    create_sandbox_branch,
    forbidden_command,
    interview,
    looks_like_production_dsn,
    parse_compose_service_names,
    productmanager_main,
    repo_modifications,
    scrub_db_env,
    slugify_handle,
    write_sandbox_compose,
)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo),
         "-c", "user.email=pm@test.local",
         "-c", "user.name=PM Test",
         *args],
        check=True,
        capture_output=True,
        text=True,
    )


def _init_repo(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "app.py").write_text("def hello():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=path, check=True, capture_output=True)
    _git(path, "add", ".")
    _git(path, "commit", "-m", "init")
    return path


@pytest.fixture
def pm_home(tmp_path: Path, monkeypatch) -> Path:
    home = tmp_path / "pm-home"
    monkeypatch.setenv("EVARISTE_PM_HOME", str(home))
    return home


# --------------------------------------------------------------------------- #
# Safety rails                                                                #
# --------------------------------------------------------------------------- #


def test_production_dsn_detection() -> None:
    assert looks_like_production_dsn(
        "postgres://u:p@myapp.xyz.rds.amazonaws.com:5432/app"
    )
    assert looks_like_production_dsn("postgresql://x@ep-foo.neon.tech/db")
    assert looks_like_production_dsn("https://api.evariste.ai/v1")
    assert looks_like_production_dsn("postgres://prod-db.internal/app")
    assert not looks_like_production_dsn(
        "postgresql://evariste:x@sandbox-db:5432/sandbox"
    )
    assert not looks_like_production_dsn(
        "postgresql://evariste:x@127.0.0.1:15432/sandbox"
    )


def test_compose_with_rds_url_is_refused(tmp_path: Path) -> None:
    compose = tmp_path / "docker-compose.yml"
    compose.write_text(textwrap.dedent("""
        services:
          web:
            image: app
            environment:
              DATABASE_URL: postgres://u:p@db.rds.amazonaws.com/app
    """), encoding="utf-8")
    with pytest.raises(SandboxError, match="production"):
        assert_compose_safe(compose)


def test_forbidden_commands() -> None:
    assert forbidden_command("fly deploy") is not None
    assert forbidden_command("kubectl apply -f k8s/") is not None
    assert forbidden_command("psql postgres://x.neon.tech/db") is not None
    assert forbidden_command("pytest -q") is None
    assert forbidden_command("npm test") is None


def test_scrub_db_env_drops_inherited_production_url() -> None:
    env = scrub_db_env({
        "PATH": "/usr/bin",
        "DATABASE_URL": "postgres://prod.rds.amazonaws.com/app",
        "PGHOST": "prod-db",
        "HOME": "/home/pm",
    })
    assert "DATABASE_URL" not in env
    assert "PGHOST" not in env
    assert env["PATH"] == "/usr/bin"


def test_refuses_main_branch() -> None:
    with pytest.raises(SandboxError):
        assert_branch_allowed("main")
    with pytest.raises(SandboxError):
        assert_branch_allowed("production")
    with pytest.raises(SandboxError):
        assert_branch_allowed("feature/foo")  # must start with pm/
    assert_branch_allowed("pm/alex/20260918-0900")


def test_slugify_handle() -> None:
    assert slugify_handle("Alex Q.") == "alex-q"
    assert slugify_handle("") == "pm"


# --------------------------------------------------------------------------- #
# Git branches + diffs                                                        #
# --------------------------------------------------------------------------- #


def test_creates_pm_branch_and_shows_diff(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "webapp")
    branch = create_sandbox_branch(repo, "pm/alex/demo")
    assert branch == "pm/alex/demo"
    current = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert current == "pm/alex/demo"

    (repo / "app.py").write_text("def hello():\n    return 2\n", encoding="utf-8")
    mods = repo_modifications(repo)
    assert "app.py" in mods["status"] or "app.py" in mods["diff"]
    assert "return 2" in mods["diff"]


def test_interview_yes_skips_prompts() -> None:
    answers = interview(
        handle="Alex",
        repos=["/tmp/webapp"],
        branch=None,
        yes=True,
        llm_api_key="sk-user-owned-key-xxxx",
        ask=lambda _: "should-not-be-called",
    )
    assert answers.handle == "alex"
    assert answers.repos == ["/tmp/webapp"]
    assert answers.branch.startswith("pm/alex/")
    assert answers.llm_provider == "openai"
    assert answers.llm_api_key == "sk-user-owned-key-xxxx"


def test_interview_yes_without_key_is_byok_error(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(SandboxError, match="Bring your own key"):
        interview(
            handle="alex",
            repos=["/tmp/webapp"],
            branch="pm/alex/x",
            yes=True,
        )


def test_interview_asks_questions() -> None:
    answers_iter = iter(["sam", "~/webapp, ~/other", "pm/sam/try", "openai"])
    answers = interview(
        handle=None, repos=[], branch=None, yes=False,
        ask=lambda _prompt: next(answers_iter),
        secret_ask=lambda _prompt: "sk-user-owned-key-xxxx",
    )
    assert answers.handle == "sam"
    assert answers.repos == ["~/webapp", "~/other"]
    assert answers.branch == "pm/sam/try"
    assert answers.llm_api_key.startswith("sk-")


# --------------------------------------------------------------------------- #
# Compose overlay text                                                        #
# --------------------------------------------------------------------------- #


def test_parse_compose_service_names() -> None:
    text = textwrap.dedent("""
        services:
          web:
            image: app
          worker:
            image: app
        volumes:
          data:
    """)
    assert parse_compose_service_names(text) == ["web", "worker"]


def test_sandbox_compose_has_local_postgres_only(pm_home: Path) -> None:
    from evariste.agent.product_manager import Session, RepoState
    session = Session(
        handle="alex",
        branch="pm/alex/x",
        repos=[RepoState("webapp", "/tmp/webapp", "pm/alex/x")],
        docker_project="evariste-pm-alex",
        db_port=15432,
        db_password="secret",
        db_container="evariste-pm-alex-db",
        gateway_port=18080,
        evariste_root=None,
    )
    path = write_sandbox_compose(
        home=pm_home, session=session, include_gateway=False,
    )
    text = path.read_text(encoding="utf-8")
    assert "postgres:16-alpine" in text
    assert "rds.amazonaws" not in text
    assert "api.evariste.ai" not in text
    assert "sandbox-db" in text


def test_build_session_refuses_prod_compose(
    tmp_path: Path, pm_home: Path,
) -> None:
    repo = _init_repo(tmp_path / "webapp")
    (repo / "docker-compose.yml").write_text(
        "services:\n  web:\n    environment:\n      "
        "DATABASE_URL: postgres://x.rds.amazonaws.com/db\n",
        encoding="utf-8",
    )
    with pytest.raises(SandboxError, match="production"):
        build_session(
            handle="alex",
            repo_paths=[str(repo)],
            branch="pm/alex/t",
            gateway_port=18080,
            db_port=15432,
            docker_gateway=False,
            evariste_root=None,
        )


# --------------------------------------------------------------------------- #
# End-to-end start --no-docker (no Docker daemon, no prod network)            #
# --------------------------------------------------------------------------- #


def test_start_no_docker_wires_session_and_diff(
    tmp_path: Path, pm_home: Path, monkeypatch,
) -> None:
    repo = _init_repo(tmp_path / "webapp")
    fake_mcp = tmp_path / "evariste-mcp"
    fake_mcp.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_mcp.chmod(0o755)

    monkeypatch.setattr(
        "evariste.agent.product_manager.resolve_mcp_bin", lambda: str(fake_mcp),
    )
    monkeypatch.setattr(
        "evariste.agent.product_manager.start_local_gateway",
        lambda **kwargs: 424242,
    )
    monkeypatch.setattr(
        "evariste.agent.product_manager.wait_http", lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "evariste.agent.product_manager.stop_local_gateway", lambda *a, **k: None,
    )

    rc = productmanager_main([
        "start", "--yes", "--no-docker",
        "--handle", "alex",
        "--repo", str(repo),
        "--branch", "pm/alex/sandbox",
        "--llm-api-key", "sk-user-owned-key-xxxx",
    ])
    assert rc == 0

    session_file = pm_home / "session.json"
    assert session_file.is_file()
    raw = json.loads(session_file.read_text(encoding="utf-8"))
    assert raw["handle"] == "alex"
    assert raw["repos"][0]["name"] == "webapp"
    assert raw["api_key"].startswith("sk_test_")
    assert "api.evariste.ai" not in raw["gateway_url"]
    assert raw["gateway_url"].startswith("ws://127.0.0.1:")
    assert "sk-user-owned-key-xxxx" not in session_file.read_text(encoding="utf-8")

    from evariste.core.config import load as load_cfg
    sandbox_cfg = load_cfg(pm_home / "config.json")
    assert sandbox_cfg.llm_api_key == "sk-user-owned-key-xxxx"
    assert sandbox_cfg.llm_provider == "openai"

    branch = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert branch == "pm/alex/sandbox"

    mcp = json.loads((repo / ".cursor" / "mcp.json").read_text(encoding="utf-8"))
    assert "evariste-mcp-pm" in mcp["mcpServers"]["evariste"]["command"]

    (repo / "app.py").write_text("def hello():\n    return 99\n", encoding="utf-8")
    rc = productmanager_main(["diff"])
    assert rc == 0

    rc = productmanager_main(["run", "--repo", "webapp", "--", sys.executable, "-c", "print(6*7)"])
    assert rc == 0

    # A production-looking command must be refused.
    rc = productmanager_main(["run", "--repo", "webapp", "--", "fly", "deploy"])
    assert rc == 2


def test_chat_dispatches_pm_help() -> None:
    # Oct 2026 fold: ``evariste productmanager`` and ``evariste pm`` were
    # removed as top-level commands; the sandbox is now a sub-mode of
    # ``evariste chat`` reached as ``evariste chat pm <subcmd>``.  This
    # test pins the new path end-to-end through :func:`tool_main`.
    with pytest.raises(SystemExit) as exc:
        tool_main(["chat", "pm", "--help"])
    assert exc.value.code == 0


def test_tool_main_rejects_legacy_pm_subcommand() -> None:
    # Explicit regression guard: the old ``evariste productmanager`` /
    # ``evariste pm`` entry no longer exists; argparse should reject
    # it with the usual ``invalid choice`` error (SystemExit(2)).
    with pytest.raises(SystemExit) as exc:
        tool_main(["productmanager", "--help"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        tool_main(["pm", "--help"])
    assert exc.value.code == 2


def test_run_strips_inherited_database_url(
    tmp_path: Path, pm_home: Path, monkeypatch,
) -> None:
    repo = _init_repo(tmp_path / "webapp")
    fake_mcp = tmp_path / "evariste-mcp"
    fake_mcp.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(
        "evariste.agent.product_manager.resolve_mcp_bin", lambda: str(fake_mcp),
    )
    monkeypatch.setattr(
        "evariste.agent.product_manager.start_local_gateway", lambda **k: 1,
    )
    monkeypatch.setattr("evariste.agent.product_manager.wait_http", lambda *a, **k: None)
    monkeypatch.setattr("evariste.agent.product_manager.stop_local_gateway", lambda *a, **k: None)
    monkeypatch.setenv(
        "DATABASE_URL", "postgres://u:p@db.rds.amazonaws.com/prod",
    )

    assert productmanager_main([
        "start", "--yes", "--no-docker",
        "--handle", "sam",
        "--repo", str(repo),
        "--branch", "pm/sam/x",
        "--llm-api-key", "sk-user-owned-key-xxxx",
    ]) == 0

    marker = tmp_path / "env_out.txt"
    script = (
        "import os; open(%r,'w').write(os.environ.get('DATABASE_URL','MISSING'))"
        % str(marker)
    )
    rc = productmanager_main([
        "run", "--repo", "webapp", "--", sys.executable, "-c", script,
    ])
    assert rc == 0
    written = marker.read_text(encoding="utf-8")
    # The inherited RDS URL must not reach the child. --no-docker still
    # injects the *local* docker DSN string (postgres is just not up);
    # that string points at 127.0.0.1, never RDS.
    assert "rds.amazonaws" not in written
    assert "MISSING" != written or written.startswith("postgresql://")


# --------------------------------------------------------------------------- #
# Multi-repo scan                                                             #
# --------------------------------------------------------------------------- #


def test_workspace_scan_namespaces_nodes(tmp_path: Path) -> None:
    a = tmp_path / "webapp"
    b = tmp_path / "billing"
    a.mkdir()
    b.mkdir()
    (a / "mod.py").write_text("def shared():\n    return 'a'\n", encoding="utf-8")
    (b / "mod.py").write_text("def shared():\n    return 'b'\n", encoding="utf-8")
    payload = _scan_workspace_to_payload([
        ("webapp", str(a)),
        ("billing", str(b)),
    ])
    ids = {n["id"] for n in payload["nodes"]}
    assert any(i.startswith("webapp::") for i in ids)
    assert any(i.startswith("billing::") for i in ids)
