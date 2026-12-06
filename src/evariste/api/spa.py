"""Serve the Vite-built SPA under ``/app/*``."""

from __future__ import annotations

import mimetypes
import os
from pathlib import Path
from typing import Optional

from fastapi import APIRouter
from fastapi.responses import FileResponse, PlainTextResponse, Response


# ``_RESERVED_PATH_PREFIXES`` lets us keep the "catch-all" ``GET /app/{path:path}`` safe.
_RESERVED_PATH_PREFIXES: frozenset = frozenset({"api/", "v1/"})


def _resolve_frontend_dist() -> Path:
    """Return the directory holding the Vite build output."""
    env = os.getenv("EVARISTE_FRONTEND_DIST")
    if env:
        p = Path(env).expanduser().resolve()
        if p.is_dir():
            return p
    docker_path = Path("/opt/evariste/frontend/dist")
    if docker_path.is_dir():
        return docker_path
    here = Path(__file__).resolve()
    # Packaged wheel location (`src/evariste/frontend_dist`) so `pip install evariste`
    # serves the Single-Project UI without requiring Node.js or a sibling repo.
    pkg_dist = here.parent.parent / "frontend_dist"
    if pkg_dist.is_dir():
        return pkg_dist
    for parent in here.parents:
        cand = parent / "evariste-frontend" / "dist"
        if cand.is_dir():
            return cand
        fly_cand = parent / "deploy" / "fly" / "frontend-build"
        if fly_cand.is_dir():
            return fly_cand
    return docker_path


def _safe_file_under(root: Path, requested: str) -> Optional[Path]:
    """Resolve ``requested`` under ``root`` or return ``None``."""
    if not requested:
        return None
    # Normalise early — any leading ``/`` or lone ``.`` becomes a
    # no-op; ``..`` must be caught by the ``relative_to`` check.
    try:
        path = (root / requested).resolve()
        path.relative_to(root.resolve())
    except (ValueError, OSError):
        return None
    return path if path.is_file() else None


def make_app_static_router() -> APIRouter:
    """Build the SPA router mounted at ``/app``."""
    router = APIRouter(tags=["app"])
    dist = _resolve_frontend_dist()

    @router.get("/app", include_in_schema=False)
    async def _app_root() -> Response:
        """Top-level ``/app`` without a trailing slash — serve ``index.html`` so the SPA can bootstrap on the ``/app`` route."""
        return await _serve_spa_entry(dist)

    @router.get("/app/{path:path}", include_in_schema=False)
    async def _app_catchall(path: str) -> Response:
        """Catch-all under ``/app``."""
        for prefix in _RESERVED_PATH_PREFIXES:
            if path.startswith(prefix):
                return PlainTextResponse("not found", status_code=404)
        file_path = _safe_file_under(dist, path)
        if file_path is not None:
            # ``mimetypes`` handles ``.js``, ``.css``, ``.svg``, ``.png``, ``.woff2`` — all the ones Vite emits.
            mime, _ = mimetypes.guess_type(str(file_path))
            if mime is None and file_path.suffix in (".js", ".mjs"):
                mime = "application/javascript"
            return FileResponse(file_path, media_type=mime)
        if path.startswith("assets/"):
            return PlainTextResponse(
                "asset not found",
                status_code=404,
                headers={"Cache-Control": "no-store"},
            )
        return await _serve_spa_entry(dist)

    return router


async def _serve_spa_entry(dist: Path) -> Response:
    """Return ``index.html`` or a helpful 404 if the frontend hasn't been built yet."""
    index = dist / "index.html"
    if not index.is_file():
        return PlainTextResponse(
            "frontend not built yet. The frontend lives in the sibling repo "
            "`evariste-frontend` — clone it next to this one and run "
            "`cd ../evariste-frontend && npm install && npm run build`, "
            "or set EVARISTE_FRONTEND_DIST=/absolute/path/to/dist to point "
            "here.\n",
            status_code=404,
        )
    # Content-Type is explicit because FileResponse's default for ``.html`` is ``text/html`` which is correct.
    return FileResponse(
        index,
        media_type="text/html; charset=utf-8",
        # Short cache: index.html must revalidate so a new build's hashed asset URLs reach the browser.
        headers={"Cache-Control": "no-cache"},
    )
