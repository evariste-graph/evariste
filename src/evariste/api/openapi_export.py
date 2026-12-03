"""Emit Évariste's own OpenAPI 3.1 spec for typed-client generation.

Not to be confused with :mod:`evariste.scanner.openapi`, which derives a spec
for *any* scanned project from its graph (used by ``contracts``). This one
builds the real gateway with :func:`evariste.api.app.create_app` on a
throwaway database and asks FastAPI for its spec, so the committed
``openapi.json`` describes exactly what production serves, with full
Pydantic depth. No network, no uvicorn, byte-stable output.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from evariste.api.app import create_app
from evariste.api.settings import ServerSettings
from evariste.repositories import Store


def build_api_app(*, scope: str = "frontend", store: Optional[Store] = None,
                  cache: Any = None, events: Any = None) -> Any:
    """The gateway at ``scope``, on ``store`` or a temp SQLite database.

    The temp directory is pinned to ``app.state`` so the database lives
    exactly as long as the app.
    """
    tmp = None
    if store is None:
        tmp = tempfile.TemporaryDirectory(prefix="ev-openapi-")
        store = Store(Path(tmp.name) / "openapi.db")
    app = create_app(ServerSettings(), scope=scope, store=store, cache=cache, events=events)
    app.state.tmpdir = tmp
    return app


def emit_openapi_spec(*, scope: str = "frontend") -> Dict[str, Any]:
    app = build_api_app(scope=scope)
    app.openapi_schema = None
    return app.openapi()


def write_openapi_file(path: os.PathLike, *, scope: str = "frontend", pretty: bool = True) -> int:
    """Write the spec as JSON with sorted keys (stable diffs). Returns bytes written."""
    spec = emit_openapi_spec(scope=scope)
    if pretty:
        payload = json.dumps(spec, indent=2, sort_keys=True) + "\n"
    else:
        payload = json.dumps(spec, separators=(",", ":"), sort_keys=True)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(payload, encoding="utf-8")
    return len(payload)
