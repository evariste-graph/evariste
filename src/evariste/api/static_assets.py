"""Static-asset endpoints — ``GET /install.sh`` and ``GET /dist/<wheel>``.

These power the "paste one curl into your terminal" install path:

    curl -fsSL https://app.evariste.co/install.sh | sh -s -- --key sk_live_…

The whole point of hosting them on the gateway (rather than a
separate CDN, GitHub release, etc.) is that the gateway already has
TLS + a stable hostname + the correct version of the wheel baked
into its Docker image. One artifact source, one set of credentials,
one place to update. Trade-off: every install request hits the same
Fly machines. That's fine — installs are O(downloads), not O(active
users), and the file is ~170 KB.

Layout in the container (set by the Dockerfile):

* ``/opt/evariste/dist/install.sh``                        — the script
* ``/opt/evariste/dist/evariste_core-<version>-py3-none-any.whl`` — wheel

Both are read-only, baked at build time, and rebuilt on every deploy.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from fastapi import APIRouter
from fastapi.responses import FileResponse, PlainTextResponse


# Resolution order for the dist directory:
#   1. EVARISTE_DIST_DIR env var (test override / dev override)
#   2. /opt/evariste/dist  (the Dockerfile's drop-zone)
#   3. <repo>/dist         (local-dev fallback so smoke tests work
#                          without spinning up Docker)
#
# Keeping all three live means the same module works in every
# context: prod, smoke test, contributor's laptop.
def _resolve_dist_dir() -> Path:
    env = os.getenv("EVARISTE_DIST_DIR")
    if env:
        p = Path(env).expanduser().resolve()
        if p.is_dir():
            return p
    docker_path = Path("/opt/evariste/dist")
    if docker_path.is_dir():
        return docker_path
    # Walk up from this file to a sibling ``dist/`` (repo root).
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "dist"
        if cand.is_dir():
            return cand
    # Last resort — return the docker path even if it doesn't exist,
    # so the route surface still mounts and 404s cleanly per file.
    return docker_path


def _find_wheel(dist_dir: Path) -> Optional[Path]:
    """Return the most recently modified evariste-* wheel, or ``None``."""
    candidates = sorted(
        dist_dir.glob("evariste*-*.whl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def make_static_router() -> APIRouter:
    """Build the static-asset router. No auth: install.sh + the
    wheel are public artifacts (the API key gates *use*, not download).
    """
    router = APIRouter(tags=["static"])
    dist_dir = _resolve_dist_dir()

    # ---------------------------------------------------------- #
    # GET /install.sh                                            #
    # ---------------------------------------------------------- #
    @router.get("/install.sh")
    async def _install_sh():
        path = dist_dir / "install.sh"
        if not path.is_file():
            # 404 with a helpful body — when this fires it's almost
            # certainly because the Docker image was built without
            # ``install.sh`` baked in.
            return PlainTextResponse(
                "install.sh not bundled with this gateway image.\n",
                status_code=404,
            )
        return FileResponse(
            path,
            media_type="text/x-shellscript",
            # Force charset since pip / curl pipelines don't always
            # advertise text/plain default. Saves a guess on the
            # client side.
            headers={"Content-Type": "text/x-shellscript; charset=utf-8"},
        )

    # ---------------------------------------------------------- #
    # GET /dist/<filename>                                       #
    # ---------------------------------------------------------- #
    # Why a per-file route rather than ``StaticFiles`` mount: we want
    # tight control over which extensions we serve (no accidental
    # ``/dist/.git/...`` traversal even if the dir happens to be a
    # symlink at deploy time). Path traversal is rejected by checking
    # the resolved file is *under* ``dist_dir``.
    @router.get("/dist/{filename}")
    async def _dist_file(filename: str):
        # Reject anything containing path separators; ``dist_dir`` is
        # flat by construction.
        if "/" in filename or filename.startswith("."):
            return PlainTextResponse("not found", status_code=404)
        path = (dist_dir / filename).resolve()
        try:
            path.relative_to(dist_dir.resolve())
        except ValueError:
            return PlainTextResponse("not found", status_code=404)
        if not path.is_file():
            return PlainTextResponse("not found", status_code=404)
        return FileResponse(path)

    # ---------------------------------------------------------- #
    # GET /dist  (manifest — what wheel is current)              #
    # ---------------------------------------------------------- #
    # Used by install.sh to discover the wheel name without needing
    # the client to know the version number ahead of time. Returns a
    # tiny JSON blob; install.sh greps it.
    @router.get("/dist/")
    async def _dist_index():
        wheel = _find_wheel(dist_dir)
        if wheel is None:
            return {"wheel": None, "url": None}
        return {
            "wheel": wheel.name,
            "url": f"/dist/{wheel.name}",
            "size": wheel.stat().st_size,
        }

    return router
