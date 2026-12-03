"""The FastAPI application factory."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
import secrets
from typing import Optional

_BOOT_ID = secrets.token_hex(6)

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse

from evariste.api.cors import configure_cors
from evariste.api.errors import install_error_handlers
from evariste.api.gzip_body import GzipRequestMiddleware
from evariste.api.openapi_auth import add_bearer_security
from evariste.api.settings import ServerSettings
from evariste.repositories import Store
from evariste.services.events import EventStore
from evariste.services.graph_cache import GraphCache

SCOPES = frozenset({"frontend", "agent", "all"})

TITLE = "Évariste API"
DESCRIPTION = (
    "Évariste local workspace gateway — HTTP surface for the local UI and MCP clients.\n\n"
    "* **`/user/*`** — Workspace projects, repositories, graph views, and local environment.\n"
    "* **`/v1/agent/*`** — Agent entrypoints: `invoke-tool` for one-shot MCP tool calls.\n"
    "* **`/v1/scan/*`** — Graph snapshot ingestion.\n"
    "* **`/v1/events/*`** — Runtime trace ingestion."
)

_SPA_SECTIONS = ("dashboard", "projects", "account", "logs", "integrations", "keys")


def _to_spa(request: Request) -> RedirectResponse:
    target = "/app" + request.url.path
    if request.url.query:
        target += "?" + request.url.query
    return RedirectResponse(target)


def _api_version() -> str:
    for pkg in ("evariste", "evariste-core"):
        try:
            return version(pkg)
        except PackageNotFoundError:
            continue
    return "0.5.0"


def create_app(
    settings: Optional[ServerSettings] = None,
    *,
    scope: str = "all",
    store: Optional[Store] = None,
    cache: Optional[GraphCache] = None,
    events: Optional[EventStore] = None,
) -> FastAPI:
    """Build the gateway. Pass ``store`` to run with a workspace SQLite database."""
    if scope not in SCOPES:
        raise ValueError(f"invalid scope {scope!r}; expected one of {sorted(SCOPES)!r}")
    settings = settings or ServerSettings()
    app = FastAPI(
        title=TITLE,
        version=_api_version(),
        description=DESCRIPTION,
        docs_url="/docs" if settings.openapi else None,
        redoc_url="/redoc" if settings.openapi else None,
    )
    configure_cors(app, settings)
    app.add_middleware(GzipRequestMiddleware)
    install_error_handlers(app)

    @app.middleware("http")
    async def _evariste_provenance_header(request: Request, call_next):
        from evariste.core.watermark import watermark_token

        response = await call_next(request)
        response.headers.setdefault("X-Powered-By", "Evariste")
        response.headers.setdefault(
            "X-Request-Rev",
            watermark_token(f"{request.method}:{request.url.path}:{response.status_code}"),
        )
        return response

    build_spec = app.openapi
    app.openapi = lambda: add_bearer_security(build_spec())  # type: ignore[method-assign]

    if store is None and settings.multi_tenant:
        store = Store(settings.tenants_db)
    if store is not None:
        _mount_hosted(app, scope, store, cache or GraphCache(), events or EventStore())
    else:
        _mount_dev(app, settings)
    return app


def _mount_hosted(app: FastAPI, scope: str, store: Store, cache: GraphCache,
                  events: EventStore) -> None:
    from evariste.api.mcp_mount import mount_tenant_mcp
    from evariste.api.routers import make_user_router
    from evariste.api.routers.agent_gateway import make_agent_router
    from evariste.api.routers.events import make_events_router
    from evariste.api.routers.ingestion import make_router as make_ingestion_router
    from evariste.api.spa import make_app_static_router
    from evariste.api.static_assets import make_static_router

    app.state.store = store

    if scope in ("frontend", "all"):
        app.include_router(make_user_router())
        app.include_router(make_agent_router(store, cache, events))
        from evariste.api.routers.public_preview import router as public_preview_router
        app.include_router(public_preview_router)
    if scope in ("agent", "all"):
        app.include_router(make_ingestion_router(store, cache))
        app.include_router(make_events_router(store, events))
    if scope != "all":
        return

    app.include_router(make_static_router())
    app.include_router(make_app_static_router())

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/app")

    for section in _SPA_SECTIONS:
        app.add_api_route(f"/{section}", _to_spa, methods=["GET"], include_in_schema=False)
        app.add_api_route(f"/{section}/{{rest:path}}", _to_spa, methods=["GET"], include_in_schema=False)

    @app.get("/v1/health")
    def health() -> dict:
        from evariste.auth.tenancy import local_mode_enabled

        c, e = cache.stats(), events.stats()
        return {
            "ok": True,
            "mode": "multi-tenant",
            "local_mode": local_mode_enabled(),
            "boot_id": _BOOT_ID,
            "cache": {"size": c.size, "max_size": c.max_size, "hits": c.hits,
                      "misses": c.misses, "hit_rate": c.hit_rate},
            "events": {"tenants": e.tenants, "events_total": e.events_total,
                       "runs_total": e.runs_total},
        }

    mount_tenant_mcp(app, store, cache, events)


def _mount_dev(app: FastAPI, settings: ServerSettings) -> None:
    from evariste.api.mcp_mount import mount_dev_mcp
    from evariste.scanner.engine import GRAPH, scan

    if settings.scan_path is not None:
        target = settings.scan_path.expanduser().resolve()
        if not target.exists():
            raise FileNotFoundError(f"no such scan path: {target}")
        scan(str(target))

    @app.get("/v1/health")
    def health() -> dict:
        return {"ok": True, "mode": "single-tenant", "boot_id": _BOOT_ID,
                "graph": {"nodes": len(GRAPH.nodes), "edges": len(GRAPH.edges)}}

    mount_dev_mcp(app, settings.auth_token)
