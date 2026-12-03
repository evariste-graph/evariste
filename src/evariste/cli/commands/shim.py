"""``evariste-mcp``: the zero-argument MCP shim editors spawn."""

from __future__ import annotations

import argparse
from typing import List, Optional

from evariste.cli.commands.scan import run_scan_and_bridge


def mcp_main(argv: Optional[List[str]] = None) -> int:
    """Zero-argument MCP shim — what the user's editor invokes.

    The whole Cursor-facing UX is::

        {"mcpServers": {"evariste": {"command": "evariste-mcp"}}}

    No path, no key, no repo argument. The shim:
      * Reads ``~/.evariste/config.json`` for the API key + server URL
        (populated once via ``evariste login``).
      * Uses the *current working directory* as the repo to scan —
        that's the directory Cursor spawns the MCP server in (the
        workspace root, by default), so we get repo auto-detection
        for free.
      * Calls into the same scan+bridge engine as ``evariste-agent``.

    Power-user knobs (timeout, no-upload, alternate repo) are
    intentionally absent from this binary's arg surface — anyone who
    needs them is already comfortable with ``evariste-agent``.
    Defaults are read from ``Config.defaults`` so a user can stash
    e.g. ``"scan_timeout": 120`` in the config without re-editing
    mcp.json.

    After a successful connection, a background thread may run a short
    traced ``pytest --collect-only`` pass so runtime tools populate
    (set ``EVARISTE_AUTO_TRACE=0`` to disable, or ``EVARISTE_AUTO_TRACE_CMD``
    for a custom command).
    """
    import os

    from evariste.core.config import require_login

    cfg = require_login()
    repo = os.environ.get("EVARISTE_REPO") or os.getcwd()
    scan_timeout = float(cfg.defaults.get(
        "scan_timeout",
        os.environ.get("EVARISTE_SCAN_TIMEOUT", "60"),
    ))

    # The shim accepts no positional args today, but argparse-parsing
    # them anyway gives us a free ``--help`` for the curious user
    # who runs ``evariste-mcp --help`` from a terminal.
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
