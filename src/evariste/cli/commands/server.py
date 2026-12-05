"""``evariste-server``: run the API gateway."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional


def server_main(argv: Optional[List[str]] = None) -> int:
    """Boot the API gateway (``evariste-server``)."""
    import uvicorn

    from evariste.api.app import create_app
    from evariste.api.settings import ServerSettings

    parser = argparse.ArgumentParser(prog="evariste-server",
                                     description="Évariste local workspace API gateway.")
    parser.add_argument("--host", help="Bind address (EVARISTE_HOST, default 0.0.0.0).")
    parser.add_argument("--port", type=int, help="Bind port (EVARISTE_PORT, default 8080).")
    parser.add_argument("--db", dest="db_path",
                        help="Workspace database path (SQLite path or Postgres URL).")
    parser.add_argument("--scan-path", help="Dev mode: directory scanned at boot.")
    parser.add_argument("--auth-token", help="Optional shared Bearer token for MCP/API access.")
    parser.add_argument("--no-openapi", action="store_true", help="Disable /docs and /redoc.")
    args = parser.parse_args(argv)

    overrides = {k: v for k, v in {
        "host": args.host, "port": args.port, "db_path": args.db_path,
        "scan_path": args.scan_path, "auth_token": args.auth_token,
    }.items() if v is not None}
    if args.no_openapi:
        overrides["openapi"] = False
    settings = ServerSettings(**overrides)

    try:
        app = create_app(settings)
    except FileNotFoundError as e:
        print(f"evariste-server: {e}", file=sys.stderr)
        return 2
    mode = f"workspace, db={settings.db_path}" if settings.use_store else "dev"
    print(f"evariste-server: {mode}", file=sys.stderr)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info", lifespan="off")
    return 0
