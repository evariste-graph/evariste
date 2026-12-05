"""``evariste scan``: scan a repo, upload the graph, bridge stdio MCP to the gateway."""

from __future__ import annotations

import argparse
import sys
from typing import Any, Dict, List, Optional


def run_scan_and_bridge(*, repo: str, server_ws: str, api_key: str,
                         no_upload: bool, scan_timeout: float,
                         repos=None) -> int:
    """Common engine behind both ``evariste-agent`` (power-user CLI) and ``evariste-mcp`` (zero-arg shim Cursor invokes)."""
    from evariste.mcp.transports.bridge import bridge_stdio_ws

    final_url = server_ws
    live = None
    if not no_upload:
        from evariste.agent.local import LiveScanner

        live = LiveScanner(repo_path=repo, ws_url=server_ws,
                           api_key=api_key, repos=repos)
        try:
            _with_scan_timeout(
                scan_timeout,
                lambda: live.refresh(force=True)["version"],
            )
        except TimeoutError:
            # Surface a *specific* error so the user (or their editor's MCP panel) can tell scan-timeout from auth or.
            print(
                f"evariste: scan exceeded {scan_timeout:.0f}s — pass a "
                f"larger --scan-timeout (or EVARISTE_SCAN_TIMEOUT) for "
                f"big repos, or split the project under a smaller "
                f"--repo subtree.",
                file=sys.stderr,
            )
            return 4
        except Exception as e:
            print(f"evariste: scan/upload failed: {e}", file=sys.stderr)
            return 3

        # Pin the WS URL to the version we just confirmed — avoids a race where another agent's upload bumps the.
        final_url = live.pinned_url()

    try:
        from evariste.runtime.auto_trace import maybe_start_background_probe

        maybe_start_background_probe(
            repo_path=repo, ws_url=server_ws, api_key=api_key)
        return bridge_stdio_ws(final_url, auth_token=api_key, live=live)
    except KeyboardInterrupt:
        return 0


def _with_scan_timeout(seconds: float, fn):
    """Run ``fn()`` on a worker thread; raise ``TimeoutError`` if it exceeds ``seconds``."""
    import threading

    if seconds <= 0:
        return fn()

    box: Dict[str, Any] = {}

    def _runner() -> None:
        try:
            box["result"] = fn()
        except BaseException as e:
            box["error"] = e

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    t.join(timeout=seconds)
    if t.is_alive():
        # The worker is still chewing.
        raise TimeoutError(f"scan exceeded {seconds:.0f}s")

    if "error" in box:
        raise box["error"]
    return box.get("result")


def agent_main(argv: Optional[List[str]] = None) -> int:
    """Power-user CLI for the customer-side agent."""
    import os

    parser = argparse.ArgumentParser(
        prog="evariste-agent",
        description="Évariste customer-side agent (stdio MCP ↔ hosted gateway).",
    )
    parser.add_argument(
        "--server",
        default=os.getenv("EVARISTE_SERVER_URL",
                          "wss://app.evariste.co/v1/mcp/ws"),
        help=("WebSocket URL of the Évariste gateway (env: "
              "EVARISTE_SERVER_URL). Defaults to production."),
    )
    parser.add_argument(
        "--key",
        default=os.getenv("EVARISTE_API_KEY"),
        help=("API key — sent as Bearer on the WS handshake AND on "
              "the /v1/scan upload (env: EVARISTE_API_KEY). Required."),
    )
    parser.add_argument(
        "--repo",
        default=os.getenv("EVARISTE_REPO", "."),
        help=("Repository path to scan and upload. Defaults to the "
              "current working directory; this is the path Cursor "
              "passes via mcp.json's ``cwd`` field."),
    )
    parser.add_argument(
        "--no-upload",
        action="store_true",
        help=("Skip the local scan + upload — the gateway must "
              "already have the graph (legacy single-tenant mode "
              "or a prior agent run on the same content)."),
    )
    parser.add_argument(
        "--scan-timeout",
        type=float,
        default=float(os.getenv("EVARISTE_SCAN_TIMEOUT", "60")),
        help=("Hard timeout for the local scan (seconds). On expiry "
              "the agent exits 4 with a clean diagnostic so Cursor "
              "shows a real error instead of a hang. Default: 60s."),
    )
    args = parser.parse_args(argv)

    if not args.key:
        print("evariste-agent: --key (or EVARISTE_API_KEY) is required.",
              file=sys.stderr)
        return 2

    return run_scan_and_bridge(
        repo=args.repo,
        server_ws=args.server,
        api_key=args.key,
        no_upload=args.no_upload,
        scan_timeout=args.scan_timeout,
    )
