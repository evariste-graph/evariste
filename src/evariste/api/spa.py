"""Serve the Vite-built SPA under ``/app/*``.

Why its own module (not folded into ``static_assets.py``): the two
surfaces have genuinely different lifecycles. ``static_assets``
ships ``install.sh`` + the Évariste wheel — small, flat, zero
client-side routing. The SPA ships ``index.html`` plus Vite's
content-hashed asset bundle and needs **SPA-fallback routing**:
unknown paths under ``/app/*`` must serve ``index.html`` so React
Router can read ``window.location`` and render the right page.

Layout the frontend emits on ``vite build``:

* ``frontend/dist/index.html``                 — SPA entry
* ``frontend/dist/assets/index-<hash>.js``     — bundled JS
* ``frontend/dist/assets/index-<hash>.css``    — bundled CSS
* ``frontend/dist/assets/<img>-<hash>.<ext>``  — hashed images

With ``base: '/app/'`` set in ``vite.config.ts``, every asset URL
emitted into ``index.html`` is already prefixed with ``/app/`` — so
the browser hits ``/app/assets/index-abc123.js`` which maps directly
to a file on disk.

Resolution order for the ``evariste-frontend/dist`` directory
mirrors :func:`static_assets._resolve_dist_dir`:

1. ``EVARISTE_FRONTEND_DIST`` env var (test / dev override).
2. ``/opt/evariste/frontend/dist``  (Dockerfile drop-zone — the
   Dockerfile's multi-stage build grabs the frontend from its
   own repo context and lands the ``dist/`` here).
3. ``<repo-parent>/evariste-frontend/dist`` (local-dev fallback).
   The frontend lives in a sibling repo at
   ``~/Desktop/evariste-frontend`` so the two codebases can rev on
   their own git history + CI / deploy cadence; the resolver walks
   up to a shared parent directory and probes for the sibling.
"""

from __future__ import annotations

import mimetypes
import os
from pathlib import Path
from typing import Optional

from fastapi import APIRouter
from fastapi.responses import FileResponse, PlainTextResponse, Response


# ``_RESERVED_PATH_PREFIXES`` lets us keep the "catch-all"
# ``GET /app/{path:path}`` safe. If a request wanders into a path
# that *looks* API-shaped (e.g. an accidental ``/app/api/users``
# from a mis-coded fetch), we 404 rather than serving the SPA's
# ``index.html`` — surfacing the misroute as a loud failure
# instead of a mysterious "my JSON looks like HTML" bug.
_RESERVED_PATH_PREFIXES: frozenset = frozenset({"api/", "v1/"})


def _resolve_frontend_dist() -> Path:
    """Return the directory holding the Vite build output.

    Order of attempts:

    1. ``EVARISTE_FRONTEND_DIST`` env override — most-specific.
    2. ``/opt/evariste/frontend/dist`` — the Docker container's
       drop-zone (Dockerfile ``COPY`` lands the frontend build here
       at image-build time).
    3. ``<ancestor>/evariste-frontend/dist`` — the sibling-repo
       layout used in local dev. We walk every ancestor of this
       source file and probe for an ``evariste-frontend/dist``
       sibling, which works whether you run tests from
       ``~/Desktop/evariste`` or deeper.
    """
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
    """Resolve ``requested`` under ``root`` or return ``None``.

    Rejects traversal (``..``) by resolving the full path and
    re-checking its parent chain contains ``root``. ``requested`` is
    allowed to carry forward slashes — Vite's asset paths are
    nested (``assets/index-<hash>.js``).
    """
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
    """Build the SPA router mounted at ``/app``.

    No auth: ``index.html`` + the JS bundle are inherently public.
    Protected API calls still require ``BearerAuth`` / ``AuthAuth``
    on their respective routes — the frontend fires those with the
    user's session JWT in the ``Authorization`` header.
    """
    router = APIRouter(tags=["app"])
    dist = _resolve_frontend_dist()

    @router.get("/app", include_in_schema=False)
    async def _app_root() -> Response:
        """Top-level ``/app`` without a trailing slash — serve
        ``index.html`` so the SPA can bootstrap on the ``/app``
        route exactly like it would on ``/app/dashboard``."""
        return await _serve_spa_entry(dist)

    @router.get("/app/{path:path}", include_in_schema=False)
    async def _app_catchall(path: str) -> Response:
        """Catch-all under ``/app``.

        Three-way resolve:
        1. API-shaped prefixes (``api/``, ``v1/``) → 404. Prevents
           the SPA from accidentally shadowing a real backend route.
        2. A real file on disk under ``frontend/dist`` → serve it
           with the mime-type guessed from its extension (Vite's
           hashed assets live under ``assets/``).
        3. Anything else → ``index.html``. SPA fallback — React
           Router handles the client-side route.
        """
        for prefix in _RESERVED_PATH_PREFIXES:
            if path.startswith(prefix):
                return PlainTextResponse("not found", status_code=404)
        file_path = _safe_file_under(dist, path)
        if file_path is not None:
            # ``mimetypes`` handles ``.js``, ``.css``, ``.svg``,
            # ``.png``, ``.woff2`` — all the ones Vite emits. For
            # ``.wasm`` or ``.webp`` on older Pythons the guess may
            # return ``None``; FileResponse defaults to
            # ``application/octet-stream`` which is safe but less
            # browser-friendly, so we patch ``.js`` and ``.mjs``
            # explicitly (critical: ``module`` scripts need
            # ``application/javascript``).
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
    """Return ``index.html`` or a helpful 404 if the frontend hasn't
    been built yet. Lives at module scope so both handlers can share
    the (identical) body."""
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
    # Content-Type is explicit because FileResponse's default for
    # ``.html`` is ``text/html`` which is correct, but we want
    # ``charset=utf-8`` so emojis + non-ASCII user names in the
    # pre-rendered title tag render correctly on legacy clients.
    return FileResponse(
        index,
        media_type="text/html; charset=utf-8",
        # Short cache: index.html must revalidate so a new build's
        # hashed asset URLs reach the browser. Hashed assets
        # themselves get Vite's immutable-cache headers via their
        # content hash — the browser never asks for the same file
        # twice.
        headers={"Cache-Control": "no-cache"},
    )
