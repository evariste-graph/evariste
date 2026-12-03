"""Per-service Live recipes: parse, seed, prefer over detect, URL shape."""
from __future__ import annotations

import json
from pathlib import Path

from evariste.services import preview_recipes as pr
from evariste.services.preview import _spec_for, detect


def test_parse_recipe_reply_raw_json() -> None:
    text = json.dumps({
        "kind": "vite",
        "role": "frontend",
        "cwd": "",
        "cmd": ["npx", "vite", "--host", "127.0.0.1", "--port", "{port}", "--base", "{base}"],
        "health_path": "/",
        "notes": "Vite app",
    })
    recipe = pr.parse_recipe_reply(text)
    assert recipe is not None
    assert recipe.kind == "vite"
    assert recipe.role == "frontend"
    assert "{port}" in recipe.cmd
    assert recipe.source == "llm"


def test_parse_recipe_reply_fenced() -> None:
    text = """Here you go:\n```json\n{"kind":"python","role":"backend","cmd":["uvicorn","app:app","--port","{port}"],"health_path":"/health"}\n```\n"""
    recipe = pr.parse_recipe_reply(text)
    assert recipe is not None
    assert recipe.kind == "python"
    assert recipe.health_path == "/health"


def test_seed_from_detect_vite(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text(
        json.dumps({"dependencies": {"vite": "5.0.0"}}), encoding="utf-8",
    )
    recipe = pr.seed_from_detect(tmp_path, "/p/abc/")
    assert recipe is not None
    assert recipe.kind == "vite"
    assert recipe.role == "frontend"
    assert recipe.source == "detect"
    assert "{base}" in recipe.cmd
    # Portable until Launch fills the real path (root or …/slug/).
    spec = pr.to_spec(recipe, "/p/abc/")
    cmd_root = spec.cmd_for(19001, base="/p/abc/")
    assert "19001" in cmd_root
    assert any(bit == "/p/abc/" for bit in cmd_root)
    cmd_slug = spec.cmd_for(19001, base="/p/abc/web/")
    assert any(bit == "/p/abc/web/" for bit in cmd_slug)


def test_portable_cmd_rewrites_baked_live_paths() -> None:
    assert pr.portable_cmd(["npx", "vite", "--base", "/p/AbC123/"]) == [
        "npx", "vite", "--base", "{base}",
    ]


def test_scan_health_prefers_api_health(tmp_path: Path) -> None:
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "routes.py").write_text(
        'router = APIRouter(prefix="/api")\n@router.get("/health")\ndef h(): ...\n',
        encoding="utf-8",
    )
    found = pr.scan_health_paths(tmp_path)
    assert "/health" in found


def test_health_candidates_include_scanned(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text('@app.get("/healthz")\nasync def h(): return {}\n',
                                      encoding="utf-8")
    recipe = pr.Recipe(kind="python", role="backend", cmd=["uvicorn", "a:app"],
                       health_path="/health")
    cands = pr.health_candidates(recipe, tmp_path)
    assert cands[0] == "/health"
    assert "/healthz" in cands


def test_spec_for_prefers_recipe(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text(
        json.dumps({"dependencies": {"vite": "5.0.0"}, "scripts": {"start": "node x"}}),
        encoding="utf-8",
    )
    # detect would pick vite; recipe forces a custom node command.
    recipe = pr.Recipe(
        kind="node",
        role="frontend",
        cmd=["npm", "run", "dev", "--", "--port", "{port}"],
        health_path="/",
        source="llm",
        verified_at=1,
    )
    spec = _spec_for("acme/web", tmp_path, "/live/", {"acme/web": recipe})
    assert spec is not None
    assert spec.kind == "node"
    assert spec.cmd_for(9)[:3] == ["npm", "run", "dev"]
    # Without recipe, detect still sees vite.
    assert detect(tmp_path, "/live/").kind == "vite"


def test_health_ok_rejects_dead_port() -> None:
    assert pr.health_ok(1, "/", timeout=0.2) is False


def test_verify_and_persist_keeps_pinned_port(monkeypatch) -> None:
    saved = []

    class _DummyStore:
        pass

    monkeypatch.setattr(pr, "probe_health", lambda port, cands, timeout=90.0: "/")
    monkeypatch.setattr(pr, "save_one", lambda store, tid, pid, repo, recipe: saved.append(recipe.port))
    recipe = pr.Recipe(
        kind="vite", role="frontend",
        cmd=["npx", "vite", "--port", "{port}"],
        health_path="/", port=19086,
    )
    out = pr.verify_and_persist(_DummyStore(), "t1", "p1", "org/web", recipe, 19019)
    assert out.port == 19086
    assert saved == [19086]

