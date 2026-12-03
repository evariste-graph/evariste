"""Tests for SPA path routing and Vite preload error recovery."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from evariste.api.app import create_app
from evariste.repositories import Store

ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "evariste-ui" / "src"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not FRONTEND.is_dir(),
    reason="needs node and the evariste-ui checkout",
)


def test_dashboard_paths_without_basename_redirect_into_app(tmp_path) -> None:
    client = TestClient(create_app(scope="all", store=Store(db_path=tmp_path / "t.db")),
                        follow_redirects=False)
    for path, target in [
        ("/dashboard", "/app/dashboard"),
        ("/projects/prj_1?tab=git", "/app/projects/prj_1?tab=git"),
    ]:
        r = client.get(path)
        assert r.status_code == 307 and r.headers["location"] == target, path
    assert client.get("/user/me").status_code != 307


def test_vite_preload_error_suspends_lazy_reload_without_throwing() -> None:
    """When vite:preloadError calls preventDefault(), dynamic imports resolve
    to undefined while reloadWhenHealthy() polls /v1/health. App.tsx must
    optional-chain module exports and lazyWithReload must stay pending."""
    app_tsx = (FRONTEND / "App.tsx").read_text(encoding="utf-8")
    raw_access = re.findall(r"lazyWithReload\([^\n]*?\bm\.\w+", app_tsx)
    assert raw_access == [], f"Use m?.ExportName inside lazyWithReload: {raw_access}"

    script = """
    const store = new Map();
    let prevented = false;
    let reloaded = false;
    globalThis.window = { location: { reload() { reloaded = true; } } };
    globalThis.sessionStorage = {
      getItem: (k) => store.get(k) ?? null,
      setItem: (k, v) => store.set(k, String(v)),
    };
    let releaseHealth;
    globalThis.fetch = () => new Promise((resolve) => { releaseHealth = resolve; });

    const dr = await import(process.argv[1]);
    dr.handleVitePreloadError({ preventDefault() { prevented = true; } });

    const lazyComp = dr.lazyWithReload(async () => ({ default: undefined }));
    const init = lazyComp._init;
    const payload = lazyComp._payload;
    let outcome = 'pending';
    try {
      init(payload);
    } catch (thrown) {
      if (thrown && typeof thrown.then === 'function') {
        thrown.then(() => { outcome = 'resolved'; }, () => { outcome = 'rejected'; });
      } else {
        outcome = 'threw_sync';
      }
    }
    await new Promise((r) => setTimeout(r, 30));
    console.log(JSON.stringify({
      prevented,
      reloadPending: dr.isReloadPending(),
      chunkDetected: dr.isChunkLoadError(new TypeError('anything')),
      outcome,
      reloadedBeforeHealth: reloaded,
    }));
    releaseHealth({ ok: true });
    await new Promise((r) => setTimeout(r, 10));
    """
    out = subprocess.run(
        [
            "node", "--experimental-strip-types", "--no-warnings",
            "--input-type=module", "-e", script,
            (FRONTEND / "deployReload.ts").as_uri(),
        ],
        cwd=str(FRONTEND.parent),
        capture_output=True, text=True, check=True, timeout=60,
    )
    res = json.loads(out.stdout.strip())
    assert res == {
        "prevented": True,
        "reloadPending": True,
        "chunkDetected": True,
        "outcome": "pending",
        "reloadedBeforeHealth": False,
    }
