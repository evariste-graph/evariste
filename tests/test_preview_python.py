"""A FastAPI repo with no virtualenv, a factory-built app and committed dev
variables still previews; same-origin API calls reach its backend."""
from __future__ import annotations

from pathlib import Path

from evariste.services.preview import (
    PreviewService, PreviewSession, _fastapi_app, _with_python_env, api_shim,
    declared_env, detect, pick_backend, resolve_backend,
)

FACTORY = (
    "from fastapi import FastAPI\n\n"
    "def create_app() -> FastAPI:\n"
    "    app = FastAPI(title='x')\n"
    "    return app\n\n"
    "app = create_app()\n"
)


def _backend(tmp_path: Path) -> Path:
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "main.py").write_text(FACTORY)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "b"\ndependencies = ["fastapi>=0.115", "sqlalchemy>=2"]\n')
    return tmp_path


def test_factory_built_app_is_found(tmp_path: Path) -> None:
    assert _fastapi_app(_backend(tmp_path)) == "app.main:app"


def test_repo_without_venv_gets_one_then_runs_uvicorn(tmp_path: Path) -> None:
    root = _backend(tmp_path)
    spec = detect(root, "/live/")
    assert spec is not None and spec.kind == "python"
    script = spec.cmd_for(19005)[-1]
    assert "-m venv .evariste-preview/venv" in script
    assert "'fastapi>=0.115' 'sqlalchemy>=2'" in script
    assert script.index("touch .evariste-preview/venv/.installed") < script.index("exec ")
    assert "app.main:app" in script and "--port '19005'" in script


def test_no_declared_dependencies_means_no_python_preview(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("from fastapi import FastAPI\napp = FastAPI()\n")
    assert _with_python_env(tmp_path, "main:app") is None


def test_declared_env_is_read(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.evariste.env]\nVITE_AUTH_PUBLISHABLE_KEY = "pk_test_abc"\nPORT_X = 3\n')
    assert declared_env(tmp_path) == {"VITE_AUTH_PUBLISHABLE_KEY": "pk_test_abc", "PORT_X": "3"}
    assert declared_env(tmp_path / "missing") == {}


def test_shim_sends_same_origin_paths_outside_live_to_the_backend() -> None:
    shim = api_shim("/user/projects/p/live/_api", [])
    assert 'var LIVE="/user/projects/p/live/"' in shim
    assert "return API+'/0'+real+x.search}" in shim


def test_shim_strips_live_prefix_for_spa_router() -> None:
    """SPAs without basename see ``/``; the browser stays under ``/p/{hash}/``."""
    shim = api_shim("/p/abc123/_api", [])
    assert "function strip(" in shim and "function full(" in shim
    assert "Location.prototype,'pathname'" in shim
    assert "history.pushState" in shim


def test_src_package_fastapi_app_and_api_prefix_strip(tmp_path: Path) -> None:
    pkg = tmp_path / "src" / "analytics"
    pkg.mkdir(parents=True)
    (pkg / "main.py").write_text(FACTORY)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "analytics"\ndependencies = ["fastapi>=0.115", "sqlalchemy[asyncio]>=2"]\n'
    )
    assert _fastapi_app(tmp_path) == "analytics.main:app"
    spec = detect(tmp_path, "/live/")
    assert spec is not None and spec.kind == "python"
    script = spec.cmd_for(19005)[-1]
    assert "analytics.main:app" in script
    assert "--app-dir src" in script
    assert "aiosqlite" in script

    svc = PreviewService(
        repo="acme/example-backend",
        kind="python",
        port=19005,
        pid=1,
        cwd=str(tmp_path),
        cmd=[],
        routes=["POST /auth/login", "GET /assets"],
    )
    session = PreviewSession(tenant_id="t", project_id="p", public_base="/live/", services=[svc])
    assert pick_backend(session, 0, "/api/auth/login") is svc
    assert resolve_backend(session, 0, "/api/auth/login") == (svc, "/auth/login")


def test_shim_guards_against_silent_blank_screen() -> None:
    shim = api_shim("/p/abc123/_api", [])
    assert "__ev_blank_guard" in shim
    assert "evariste-preview-client-error" in shim
    assert "unhandledrejection" in shim



