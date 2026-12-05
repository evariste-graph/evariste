"""``evariste-mcp``: the zero-argument MCP shim editors spawn."""

from __future__ import annotations

import argparse
from typing import List, Optional

from evariste.cli.commands.scan import run_scan_and_bridge


def mcp_main(argv: Optional[List[str]] = None) -> int:
    """Zero-argument MCP shim — what the user's editor invokes."""
    import os

    from evariste.core.config import require_login

    cfg = require_login()
    repo = os.environ.get("EVARISTE_REPO") or os.getcwd()
    scan_timeout = float(cfg.defaults.get(
        "scan_timeout",
        os.environ.get("EVARISTE_SCAN_TIMEOUT", "60"),
    ))

    # The shim accepts no positional args today, but argparse-parsing them anyway gives us a free ``--help`` for.
    parser = argparse.ArgumentParser(
        prog="evariste-mcp",
        description=(
            "Évariste MCP shim. Run `evariste login` once to "
            "configure; everything else is automatic."
        ),
    )
    parser.parse_args(argv or [])

    from evariste.agent.product_manager import active_sandbox_repos

    workspace = active_sandbox_repos()
    return run_scan_and_bridge(
        repo=repo,
        server_ws=cfg.server_url,
        api_key=cfg.api_key or "",
        no_upload=False,
        scan_timeout=scan_timeout,
        repos=workspace,
    )
