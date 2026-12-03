"""Live preview lifecycle, SSE log streaming, and permanent ``/p/{hash}/`` reverse proxy."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse

from evariste.api.deps import _get_store, _user_dep
from evariste.auth.tenancy import (
    Tenant,
    TenantNotFound,
    TenantSuspended,
    parse_bearer,
    resolve_bearer_any,
)
from evariste.repositories import Store
from evariste.schemas.workspace import PreviewApp, RunAppsBody, WorkspaceState
from evariste.services.project_graph import graph_with_memory

log = logging.getLogger(__name__)
_LIVE_COOKIE = "evariste_live"
_OUR_COOKIES = ("__session", "__client", "evariste")

router = APIRouter(prefix="/user", tags=["user"])
_PROXY_CLIENT: Optional[httpx.AsyncClient] = None
_PROXY_CLIENT_LOOP: Any = None

# Per-upstream cooldown so a dead but still-running preview PID cannot
# meta-refresh every 3s and starve uvicorn (Fly HTTP health then fails).
_PROXY_FAILS: Dict[Tuple[str, int], int] = {}
_PROXY_COOL_UNTIL: Dict[Tuple[str, int], float] = {}
_PROXY_COOL_STEPS = (3.0, 8.0, 15.0, 30.0, 60.0)


def _proxy_client() -> httpx.AsyncClient:
    """Shared async client for Live preview proxying so 50+ module fetches
    per page load reuse keep-alive localhost sockets instead of allocating
    a fresh client and connection pool on every file."""
    global _PROXY_CLIENT, _PROXY_CLIENT_LOOP
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if _PROXY_CLIENT is None or _PROXY_CLIENT.is_closed or _PROXY_CLIENT_LOOP is not loop:
        # Connect must fail fast: a hung .NET/vite PID that never accepts
        # used to sit on the default 30s timeout and block the event loop.
        _PROXY_CLIENT = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=1.5, read=20.0, write=10.0, pool=2.0),
            follow_redirects=False,
            limits=httpx.Limits(max_connections=40, max_keepalive_connections=20),
        )
        _PROXY_CLIENT_LOOP = loop
    return _PROXY_CLIENT


def _proxy_key(project_id: str, port: int) -> Tuple[str, int]:
    return (project_id, port)


def _proxy_cooling(key: Tuple[str, int]) -> Optional[float]:
    """Seconds left in cooldown, or None if upstream may be tried."""
    until = _PROXY_COOL_UNTIL.get(key)
    if until is None:
        return None
    left = until - time.monotonic()
    if left <= 0:
        _PROXY_COOL_UNTIL.pop(key, None)
        return None
    return left


def _proxy_record_ok(key: Tuple[str, int]) -> None:
    _PROXY_FAILS.pop(key, None)
    _PROXY_COOL_UNTIL.pop(key, None)


def _proxy_record_fail(key: Tuple[str, int]) -> float:
    """Register a failed upstream hop; return refresh seconds for the HTML page."""
    n = _PROXY_FAILS.get(key, 0) + 1
    _PROXY_FAILS[key] = n
    cool = _PROXY_COOL_STEPS[min(n - 1, len(_PROXY_COOL_STEPS) - 1)]
    _PROXY_COOL_UNTIL[key] = time.monotonic() + cool
    return cool


def _live_cookie_path(*, preview_hash: Optional[str] = None, project_id: Optional[str] = None) -> str:
    if preview_hash:
        return f"/p/{preview_hash}"
    return f"/user/projects/{project_id}/live"


def _set_live_cookie(
    response: Response,
    token: str,
    *,
    preview_hash: Optional[str] = None,
    project_id: Optional[str] = None,
) -> None:
    """HttpOnly cookie so the Live iframe and its JS/CSS authenticate.

    ``fetch`` can send ``Authorization``; a document request cannot.
    Path is scoped to this project's permanent ``/p/{hash}`` proxy.
    """
    response.set_cookie(
        key=_LIVE_COOKIE,
        value=token,
        path=_live_cookie_path(preview_hash=preview_hash, project_id=project_id),
        httponly=True,
        samesite="lax",
        max_age=8 * 60 * 60,
    )


def _clear_live_cookie(
    response: Response,
    *,
    preview_hash: Optional[str] = None,
    project_id: Optional[str] = None,
) -> None:
    response.delete_cookie(
        key=_LIVE_COOKIE,
        path=_live_cookie_path(preview_hash=preview_hash, project_id=project_id),
    )


def _no_frontend_page(session: Any) -> str:
    """What Live shows when no web app runs: which APIs do, plainly."""
    from html import escape
    apis = ", ".join(escape(s.repo.split("/")[-1]) for s in session.backends) or "none"
    return ("<!doctype html><meta charset=utf-8><body style=\"font:14px system-ui;color:#555;"
            "display:grid;place-items:center;height:90vh;margin:0\"><div style=\"text-align:center\">"
            "<p style=\"font-size:16px;color:#222\">No web app is running in this preview.</p>"
            f"<p>APIs running: {apis}</p></div>")


def _building_page(svc: Any, *, refresh_sec: Optional[float] = 3.0) -> str:
    """What Live shows while a web app's dev server is not answering yet.

    ``refresh_sec`` is the meta-refresh interval. Pass ``None`` to stop
    auto-reload (process dead, or upstream cooled after repeated fails).
    """
    from html import escape

    from evariste.services.preview import _pid_alive, last_log_line
    name = escape(svc.repo.split("/")[-1])
    alive = _pid_alive(svc.pid)
    if not alive:
        title = f"{name} stopped"
        refresh = ""
        hint = "The process exited. Use Restart in Live."
    elif refresh_sec is None:
        title = f"{name} not responding"
        refresh = ""
        hint = "The process is up but not answering. Use Restart in Live."
    else:
        title = f"Building {name}…"
        # Cap so a flapping upstream cannot re-enter a 1 Hz storm.
        sec = max(3, int(round(refresh_sec)))
        refresh = f'<meta http-equiv="refresh" content="{sec}">'
        hint = ("Large apps can take several minutes on the first build. "
                "This page reloads by itself.")
    return ("<!doctype html><meta charset=utf-8>" + refresh +
            "<body style=\"font:14px system-ui;color:#555;display:grid;place-items:center;"
            "height:90vh;margin:0\"><div style=\"text-align:center;max-width:640px;padding:0 16px\">"
            f"<p style=\"font-size:16px;color:#222\">{title}</p>"
            f"<p>{hint}</p>"
            f"<p style=\"font:12px ui-monospace,monospace;color:#888;word-break:break-all\">"
            f"{escape(last_log_line(svc))}</p></div>")


def _offline_preview_page() -> str:
    return (
        "<!doctype html><meta charset=utf-8>"
        "<body style=\"font:14px system-ui;color:#555;display:grid;place-items:center;"
        "height:90vh;margin:0\"><div style=\"text-align:center;max-width:520px;padding:0 16px\">"
        "<p style=\"font-size:16px;color:#222\">Preview is offline</p>"
        "<p>Open this project in Évariste and press <b>Launch app</b>. "
        "This permanent link will show the app once Live is running.</p></div>"
    )


def _live_access(request: Request, store: Store, project_id: str) -> Tuple[str, bool]:
    """The tenant a Live request belongs to, and whether it came in on the
    Live cookie. The cookie is asked first: once the previewed app logs in
    it sends its own ``Authorization``, which is the app's, not ours."""
    from evariste.services.preview import by_live_cookie
    session = by_live_cookie(project_id, request.cookies.get(_LIVE_COOKIE) or "")
    if session is not None and store.projects.get(session.tenant_id, project_id) is not None:
        return session.tenant_id, True
    return _live_tenant_id(request, store, project_id), False


def _live_tenant_id(request: Request, store: Store, project_id: str) -> str:
    raw = parse_bearer(request.headers.get("authorization"))
    if not raw:
        raw = request.query_params.get("token")
    if raw:
        try:
            tenant, _ = resolve_bearer_any(raw, store=store)
        except (TenantNotFound, TenantSuspended):
            raise HTTPException(status_code=401, detail="invalid_credentials")
        if store.projects.get(tenant.id, project_id) is None:
            raise HTTPException(status_code=404, detail="project not found")
        return tenant.id
    from evariste.services.preview import by_live_cookie
    session = by_live_cookie(project_id, request.cookies.get(_LIVE_COOKIE) or "")
    if session is None:
        raise HTTPException(status_code=401, detail="invalid_credentials")
    if store.projects.get(session.tenant_id, project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    return session.tenant_id


def _preview_apps(
    preview: Any,
    *,
    preview_hash: Optional[str],
    project_id: str,
) -> List[PreviewApp]:
    """Each app of the running preview; a frontend's url is where it is served."""
    if preview is None:
        return []
    from evariste.services.preview import (
        _pid_alive, expo_sdk, last_log_line, listening, native_url, start_failure,
    )
    public = (
        getattr(preview, "public_base", None)
        or (f"/p/{preview_hash}/" if preview_hash else f"/user/projects/{project_id}/live/")
    )
    if not public.endswith("/"):
        public += "/"
    apps = []
    for s in preview.services:
        port_up = (not s.native) and listening(s.port)
        # Port up or process group alive — never "stopped" mid-build.
        alive = _pid_alive(s.pid) or port_up
        native = native_url(s) if alive else None
        ready = bool(native) if s.native else port_up
        fail = None if ready else start_failure(s)
        apps.append(PreviewApp(
            repo=s.repo, kind=s.kind, running=alive, ready=ready,
            failed=bool(fail),
            log=(fail or "") if fail else ("" if ready else last_log_line(s)),
            routes=len(s.routes),
            url=(s.base or public) if s.frontend else None, branch=s.branch, sha=s.sha,
            device=s.device, native_url=native,
            sdk=expo_sdk(Path(s.cwd)) if s.native else None,
        ))
    return apps


def _require_preview_room(store: Store, tenant_id: str, project_id: str) -> None:
    del store, tenant_id, project_id


@router.post("/projects/{project_id}/preview/start", response_model=WorkspaceState)
def start_preview_endpoint(
    project_id: str,
    response: Response,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> WorkspaceState:
    """Start localhost watch processes and return the proxy URL."""
    from evariste.api.routers.projects.workspace import _require_workspace, get_workspace

    tenant, _ = auth
    if store.projects.get(tenant.id, project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    from evariste.services.views import start_live
    _require_preview_room(store, tenant.id, project_id)
    session = _require_workspace(tenant.id, project_id, store)
    graph, _tags, _version, _anns = graph_with_memory(store, tenant.id, project_id)
    start_live(session, store, tenant.id, project_id, graph)
    return get_workspace(project_id, response, auth, store)


@router.get("/projects/{project_id}/preview/logs")
async def stream_preview_logs(
    project_id: str,
    request: Request,
    token: Optional[str] = Query(default=None),
    store: Store = Depends(_get_store),
) -> StreamingResponse:
    """SSE: live build / install lines for every app in this project's preview.

    Browsers use ``EventSource``, which cannot set ``Authorization``, so the
    session JWT (or API key) rides in ``?token=`` like the activity socket.
    """
    from evariste.services.preview import (
        _pid_alive, current as preview_current, listening, log_since, log_tail,
    )

    raw = token or parse_bearer(request.headers.get("Authorization"))
    if not raw:
        raise HTTPException(status_code=401, detail="missing token")

    def _auth_sse():
        try:
            t, uid = resolve_bearer_any(raw, store=store)
        except (TenantNotFound, TenantSuspended) as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        if store.projects.get(t.id, project_id) is None:
            raise HTTPException(status_code=404, detail="project not found")
        from evariste.services.teams import project_access
        if project_access(store, t.id, uid, project_id).level == "none":
            raise HTTPException(status_code=403, detail="no access to this project")
        return t

    tenant = await asyncio.to_thread(_auth_sse)

    def _log_size(svc: Any) -> int:
        from evariste.services.preview import log_path_for
        try:
            return log_path_for(svc).stat().st_size
        except OSError:
            return 0

    async def events() -> AsyncIterator[bytes]:
        offsets: Dict[str, int] = {}
        seeded: set[str] = set()
        last_status: Dict[str, Tuple[bool, bool]] = {}
        ticks = 0
        while True:
            if await request.is_disconnected():
                break
            ticks += 1
            session = preview_current(tenant.id, project_id)
            if session is None or not session.services:
                if ticks % 4 == 1:
                    yield f"data: {json.dumps({'type': 'idle', 'running': False})}\n\n".encode()
                await asyncio.sleep(0.5)
                continue
            emitted = False
            for svc in session.services:
                alive = _pid_alive(svc.pid)
                ready = alive and listening(svc.port)
                if svc.repo not in seeded:
                    seeded.add(svc.repo)
                    offsets[svc.repo] = _log_size(svc)
                    for line in log_tail(svc, n=120):
                        emitted = True
                        yield (
                            "data: "
                            + json.dumps({
                                "type": "log", "repo": svc.repo, "kind": svc.kind,
                                "line": line, "backlog": True,
                                "running": alive, "ready": ready,
                            })
                            + "\n\n"
                        ).encode()
                    last_status[svc.repo] = (alive, ready)
                    emitted = True
                    yield (
                        "data: "
                        + json.dumps({
                            "type": "status", "repo": svc.repo, "kind": svc.kind,
                            "running": alive, "ready": ready,
                        })
                        + "\n\n"
                    ).encode()
                    continue
                lines, offsets[svc.repo] = log_since(svc, offsets.get(svc.repo, 0))
                for line in lines:
                    emitted = True
                    yield (
                        "data: "
                        + json.dumps({
                            "type": "log", "repo": svc.repo, "kind": svc.kind,
                            "line": line, "backlog": False,
                            "running": alive, "ready": ready,
                        })
                        + "\n\n"
                    ).encode()
                if last_status.get(svc.repo) != (alive, ready):
                    last_status[svc.repo] = (alive, ready)
                    emitted = True
                    yield (
                        "data: "
                        + json.dumps({
                            "type": "status", "repo": svc.repo, "kind": svc.kind,
                            "running": alive, "ready": ready,
                        })
                        + "\n\n"
                    ).encode()
            # Send a heartbeat comment every ~8s so reverse proxies never drop
            # the SSE stream while the user is browsing the running preview.
            if not emitted and ticks % 20 == 0:
                yield b": keepalive\n\n"
            await asyncio.sleep(0.4)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/projects/{project_id}/preview/run", response_model=WorkspaceState)
def run_preview_apps(
    project_id: str,
    body: RunAppsBody,
    response: Response,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> WorkspaceState:
    """Start these repos' apps in Live, or restart them; the others keep running."""
    from evariste.api.routers.projects.workspace import _require_workspace, get_workspace

    tenant, _ = auth
    if store.projects.get(tenant.id, project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    from evariste.services.views import run_live
    _require_preview_room(store, tenant.id, project_id)
    session = _require_workspace(tenant.id, project_id, store)
    graph, _tags, _version, _anns = graph_with_memory(store, tenant.id, project_id)
    problems = run_live(session, store, tenant.id, project_id, graph, body.repos)
    if problems and len(problems) == len(body.repos):
        raise HTTPException(status_code=422, detail="; ".join(problems))
    state = get_workspace(project_id, response, auth, store)
    state.preview_errors = problems + state.preview_errors
    return state


@router.post("/projects/{project_id}/preview/stop", response_model=WorkspaceState)
def stop_preview_endpoint(
    project_id: str,
    response: Response,
    body: Optional[RunAppsBody] = None,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> WorkspaceState:
    """Stop the preview, or with ``repos`` only those apps."""
    from evariste.api.routers.projects.workspace import get_workspace

    tenant, _ = auth
    if store.projects.get(tenant.id, project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    from evariste.services.preview import current, stop as stop_preview, stop_apps
    if body is not None:
        stop_apps(tenant.id, project_id, body.repos)
    else:
        stop_preview(tenant.id, project_id)
    if current(tenant.id, project_id) is None:
        h = store.projects.ensure_preview_hash(tenant.id, project_id)
        _clear_live_cookie(response, preview_hash=h, project_id=project_id)
    return get_workspace(project_id, response, auth, store)


@router.api_route(
    "/projects/{project_id}/live/{path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
    include_in_schema=False,
)
@router.api_route(
    "/projects/{project_id}/live",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
    include_in_schema=False,
)
def live_preview_proxy(
    project_id: str,
    request: Request,
    path: str = "",
    store: Store = Depends(_get_store),
):
    """Legacy Live path — permanent link is ``/p/{preview_hash}/``."""
    from fastapi.responses import RedirectResponse

    tenant_id, _via = _live_access(request, store, project_id)
    h = store.projects.ensure_preview_hash(tenant_id, project_id)
    if not h:
        raise HTTPException(status_code=404, detail="preview is not running")
    dest = f"/p/{h}/{path}" if path else f"/p/{h}/"
    if request.url.query:
        dest = f"{dest}?{request.url.query}"
    return RedirectResponse(dest, status_code=307)


async def serve_live_proxy(
    request: Request,
    *,
    tenant_id: str,
    project_id: str,
    path: str,
    via_cookie: bool,
    preview_hash: str,
    mint_cookie: bool = False,
):
    """Reverse-proxy one Live hop under the permanent ``/p/{hash}/`` base."""
    from fastapi.responses import Response as StarletteResponse

    from evariste.services.preview import (
        API_SEGMENT, api_shim, pick_frontend, resolve_backend,
        resume_if_killed_by_deploy, rewrite_html, rewrite_location,
    )
    from evariste.services.preview import current as preview_current

    session = preview_current(tenant_id, project_id)
    if session is None:
        req_app = request.scope.get("app") if hasattr(request, "scope") else getattr(request, "app", None)
        req_store = getattr(req_app, "state", None)
        app_store = getattr(req_store, "store", None) if req_store is not None else None
        if app_store is not None:
            session = await asyncio.to_thread(resume_if_killed_by_deploy, app_store, tenant_id, project_id)
    if session is None or not session.services:
        return StarletteResponse(
            content=_offline_preview_page(), status_code=503, media_type="text/html",
        )
    # Browser-facing base must be the permanent hash path. Vite may still be
    # listening on an older ``session.public_base`` (pre-hash Live); upstream
    # keeps using ``svc.base``, while HTML/shim always speak ``/p/{hash}/``.
    launch_root = session.public_base if session.public_base.endswith("/") else session.public_base + "/"
    public = f"/p/{preview_hash}/" if preview_hash else launch_root
    suffix = path or ""
    page = None
    api_tail: Optional[str] = None
    if suffix.startswith(f"{API_SEGMENT}/"):
        api_tail = suffix[len(API_SEGMENT) + 1:]
    elif f"/{API_SEGMENT}/" in suffix:
        # Multi-frontend preview: ``/p/{hash}/{slug}/_api/{port}/{rest}``
        _, _, api_tail = suffix.partition(f"/{API_SEGMENT}/")
    if api_tail is not None:
        port_s, _, rest = api_tail.partition("/")
        svc, upstream = resolve_backend(session, int(port_s) if port_s.isdigit() else 0, "/" + rest)
        if svc is None:
            hint = (
                "No backend is running in this Live preview. "
                "Press Launch app so front and back start together."
                if not session.backends else
                f"no backend in this preview serves /{rest}"
            )
            return StarletteResponse(
                content=json.dumps({"detail": hint}),
                status_code=502,
                media_type="application/json",
            )
    else:
        svc, rest = pick_frontend(session, suffix)
        if svc is None:
            return StarletteResponse(
                content=_no_frontend_page(session), status_code=503, media_type="text/html",
            )
        page = svc
        # Map the browser rest onto whatever base Vite/Angular was started with.
        upstream = f"{svc.upstream_base}{rest}"
    qs_pairs = [(k, v) for k, v in request.query_params.multi_items() if k != "token"]
    target = f"http://127.0.0.1:{svc.port}{upstream}"
    if qs_pairs:
        from urllib.parse import urlencode
        target = f"{target}?{urlencode(qs_pairs)}"
    key = _proxy_key(project_id, svc.port)
    cooling = _proxy_cooling(key)
    if cooling is not None:
        if page is not None and request.method == "GET":
            fails = _PROXY_FAILS.get(key, 0)
            refresh = None if fails >= len(_PROXY_COOL_STEPS) else cooling
            return StarletteResponse(
                content=_building_page(page, refresh_sec=refresh),
                status_code=503,
                media_type="text/html",
                headers={"retry-after": str(max(1, int(cooling)))},
            )
        return StarletteResponse(
            content=json.dumps({"detail": "preview upstream cooling down"}),
            status_code=502,
            media_type="application/json",
            headers={"retry-after": str(max(1, int(cooling)))},
        )
    dropped = {
        "host", "content-length", "cookie", "accept-encoding",
        "if-none-match", "if-modified-since",
    }
    if not via_cookie and not preview_hash:
        dropped.add("authorization")
    headers = {k: v for k, v in request.headers.items() if k.lower() not in dropped}
    app_cookies = "; ".join(
        f"{k}={v}" for k, v in request.cookies.items()
        if k != _LIVE_COOKIE and not k.startswith(_OUR_COOKIES))
    if app_cookies:
        headers["cookie"] = app_cookies
    headers["accept-encoding"] = "identity"
    from starlette.requests import ClientDisconnect
    try:
        body = await request.body()
    except ClientDisconnect:
        return StarletteResponse(status_code=499)
    client = _proxy_client()
    try:
        proxied = await client.request(
            request.method, target, headers=headers, content=body,
        )
    except httpx.HTTPError as first:
        proxied = None
        if page is None:
            await asyncio.sleep(0.35)
            try:
                proxied = await client.request(
                    request.method, target, headers=headers, content=body,
                )
            except httpx.HTTPError:
                proxied = None
        if proxied is None:
            cool = _proxy_record_fail(key)
            log.warning("live preview proxy failed for %s (cool %.0fs): %s", project_id, cool, first)
            if page is not None and request.method == "GET":
                fails = _PROXY_FAILS.get(key, 0)
                refresh = None if fails >= len(_PROXY_COOL_STEPS) else cool
                return StarletteResponse(
                    content=_building_page(page, refresh_sec=refresh),
                    status_code=503,
                    media_type="text/html",
                    headers={"retry-after": str(int(cool))},
                )
            return StarletteResponse(
                content=json.dumps({
                    "detail": "preview upstream error — the app process is not answering yet. "
                              "Wait a moment or press Launch app / Restart.",
                }),
                status_code=502,
                media_type="application/json",
            )
    _proxy_record_ok(key)
    content = proxied.content
    ctype = proxied.headers.get("content-type", "").lower()
    html = page is not None and "text/html" in ctype
    # Stream runtime usage (HTML navigations + API calls, skipping static asset noise)
    # into the service's preview.log so the repo bar keeps streaming during usage.
    if page is None or html or proxied.status_code >= 400:
        from evariste.services.preview import append_usage_log
        shown_path = upstream if page is None else (f"/{rest}" if rest else "/")
        append_usage_log(svc, f"{request.method} {shown_path} -> {proxied.status_code}")
    js = (
        page is not None
        and ("javascript" in ctype or path.endswith((".js", ".mjs", ".tsx", ".ts", ".jsx")))
        and "@vite/client" not in path
    )
    page_base = public
    if page is not None and page.base:
        if page.base.startswith(launch_root):
            page_base = public + page.base[len(launch_root):]
        elif page.base.startswith(public):
            page_base = page.base if page.base.endswith("/") else page.base + "/"
    if html:
        routes = [r for s in session.backends for r in s.routes]
        content = rewrite_html(
            proxied.text, page_base, api_shim(f"{page_base}{API_SEGMENT}", routes),
        ).encode("utf-8")
    elif js:
        from evariste.services.preview import rewrite_js
        content = rewrite_js(proxied.text).encode("utf-8")
    skipped = {
        "transfer-encoding", "connection", "content-length",
        "content-encoding", "set-cookie", "etag",
    }
    out_headers = {}
    for k, v in proxied.headers.items():
        if k.lower() in skipped:
            continue
        if (html or js) and k.lower() == "cache-control":
            continue
        if k.lower() == "location":
            v = rewrite_location(
                v,
                page_base if page is not None else f"{public}{API_SEGMENT}/0/",
            )
        out_headers[k] = v
    if html or js:
        out_headers["cache-control"] = "no-cache"
    response = StarletteResponse(
        content=content,
        status_code=proxied.status_code,
        headers=out_headers,
    )
    for cookie in proxied.headers.get_list("set-cookie"):
        response.raw_headers.append((b"set-cookie", cookie.encode("latin-1")))
    if mint_cookie and session.auth_token:
        _set_live_cookie(response, session.auth_token, preview_hash=preview_hash)
    return response
