"""``evariste-server``: run the API gateway."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

# Two console scripts get installed by the API-product ``pyproject.toml``:


def server_main(argv: Optional[List[str]] = None) -> int:
    """Boot the API gateway (``evariste-server``)."""
    import uvicorn

    from evariste.api.app import create_app
    from evariste.api.settings import ServerSettings

    parser = argparse.ArgumentParser(prog="evariste-server",
                                     description="Hosted Évariste API gateway.")
    parser.add_argument("--host", help="Bind address (EVARISTE_HOST, default 0.0.0.0).")
    parser.add_argument("--port", type=int, help="Bind port (EVARISTE_PORT, default 8080).")
    parser.add_argument("--tenants-db",
                        help="Tenants database path or Postgres URL; enables multi-tenant mode.")
    parser.add_argument("--scan-path", help="Dev mode: directory scanned at boot.")
    parser.add_argument("--auth-token", help="Dev mode: shared Bearer token for the MCP socket.")
    parser.add_argument("--no-openapi", action="store_true", help="Disable /docs and /redoc.")
    args = parser.parse_args(argv)

    overrides = {k: v for k, v in {
        "host": args.host, "port": args.port, "tenants_db": args.tenants_db,
        "scan_path": args.scan_path, "auth_token": args.auth_token,
    }.items() if v is not None}
    if args.no_openapi:
        overrides["openapi"] = False
    settings = ServerSettings(**overrides)
    if settings.multi_tenant and (settings.scan_path or settings.auth_token):
        print("evariste-server: --scan-path / --auth-token ignored in multi-tenant mode.",
              file=sys.stderr)

    try:
        app = create_app(settings)
    except FileNotFoundError as e:
        print(f"evariste-server: {e}", file=sys.stderr)
        return 2
    mode = f"multi-tenant, db={settings.tenants_db}" if settings.multi_tenant else "single-tenant"
    print(f"evariste-server: {mode}", file=sys.stderr)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info", lifespan="off")
    return 0
