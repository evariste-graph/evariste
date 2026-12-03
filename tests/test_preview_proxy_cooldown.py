"""Live preview proxy cooldown: dead upstreams must not storm uvicorn."""
from __future__ import annotations

import time

from evariste.api.routers.projects import workspace as w


def setup_function() -> None:
    w._PROXY_FAILS.clear()
    w._PROXY_COOL_UNTIL.clear()


def test_fail_records_stepped_cooldown() -> None:
    key = w._proxy_key("prj_a", 5173)
    assert w._proxy_record_fail(key) == 3.0
    assert w._proxy_record_fail(key) == 8.0
    assert w._proxy_record_fail(key) == 15.0
    left = w._proxy_cooling(key)
    assert left is not None and left > 10.0


def test_ok_clears_cooldown() -> None:
    key = w._proxy_key("prj_b", 3000)
    w._proxy_record_fail(key)
    assert w._proxy_cooling(key) is not None
    w._proxy_record_ok(key)
    assert w._proxy_cooling(key) is None
    assert key not in w._PROXY_FAILS


def test_cooling_expires() -> None:
    key = w._proxy_key("prj_c", 8080)
    w._PROXY_FAILS[key] = 1
    w._PROXY_COOL_UNTIL[key] = time.monotonic() - 0.01
    assert w._proxy_cooling(key) is None
    assert key not in w._PROXY_COOL_UNTIL


def test_cooling_backend_returns_response_without_raising_http_exception(monkeypatch) -> None:
    """Regression for EVARISTE-API-D: API requests during preview cooldown must
    return a 502 StarletteResponse directly rather than raising HTTPException
    into Starlette's issue middleware."""
    import asyncio
    import json
    from starlette.requests import Request
    from evariste.services import preview as pv

    monkeypatch.setattr(pv, "_pid_alive", lambda _pid: True)
    session = pv.PreviewSession(
        tenant_id="t_cool",
        project_id="prj_cool",
        public_base="/p/hcool/",
        services=[
            pv.PreviewService(
                repo="o/api",
                kind="python",
                port=18080,
                pid=999999,
                cwd="/tmp",
                cmd=["uvicorn"],
                routes=["/items"],
            ),
        ],
    )
    pv._SESSIONS[("t_cool", "prj_cool")] = session
    try:
        key = w._proxy_key("prj_cool", 18080)
        w._PROXY_FAILS[key] = 1
        w._PROXY_COOL_UNTIL[key] = time.monotonic() + 5.0
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/p/hcool/_api/18080/items",
            "query_string": b"",
            "headers": [],
        }
        req = Request(scope)
        resp = asyncio.run(
            w.serve_live_proxy(
                req,
                tenant_id="t_cool",
                project_id="prj_cool",
                path=f"{pv.API_SEGMENT}/18080/items",
                via_cookie=True,
                preview_hash="hcool",
            )
        )
        assert resp.status_code == 502
        assert json.loads(resp.body) == {"detail": "preview upstream cooling down"}
        assert int(resp.headers["retry-after"]) >= 1
    finally:
        pv._SESSIONS.pop(("t_cool", "prj_cool"), None)

