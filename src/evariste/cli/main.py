"""Console entry points.

* ``evariste`` → :func:`tool_main`; each subcommand lives in
  :mod:`evariste.cli.commands` and registers its own parser.
* ``evariste-mcp`` → :func:`mcp_main`, ``evariste-server`` → :func:`server_main`.
"""

from __future__ import annotations

import argparse
import sys
from typing import Callable, Dict, List, Optional

from evariste.cli.commands import account, dev, install, memory, run, sim
from evariste.cli.commands.scan import agent_main
from evariste.cli.commands.server import server_main
from evariste.cli.commands.shim import mcp_main

__all__ = ["agent_main", "main", "mcp_main", "server_main", "tool_main"]


def main(argv: Optional[List[str]] = None) -> int:
    """Developer commands: audit, view, mcp, ask, openapi."""
    parser = argparse.ArgumentParser(
        prog="evariste",
        description="Static call graph + MCP tools + local workspace UI.",
    )
    dev.register(parser.add_subparsers(dest="cmd", required=True))
    args = parser.parse_args(argv)
    return args.func(args)


def _chat(argv: List[str]) -> int:
    from evariste.agent.coding import chat_main
    return chat_main(argv)


_DELEGATED: Dict[str, Callable[[List[str]], int]] = {
    "chat": _chat,
    "scan": agent_main,
}


def tool_main(argv: Optional[List[str]] = None) -> int:
    """``evariste``: up, install, start, recall, chat, …"""
    av = list(argv if argv is not None else sys.argv[1:])
    if av and av[0] in _DELEGATED:
        return _DELEGATED[av[0]](av[1:])
    if av and av[0] in ("audit", "view", "mcp", "ask", "openapi", "verify-watermark"):
        return main(av)

    parser = argparse.ArgumentParser(
        prog="evariste",
        description="Évariste — structural code-graph engine, MCP server, and local workspace UI.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("chat", help="CLI coding agent with graph tools.")
    sub.add_parser("scan", help="Scan a repository and upload to the gateway.")
    sub.add_parser("view", help="Scan a path and open the workspace UI.")
    sub.add_parser("audit", help="One-shot analyse a single source file (local, offline).")
    sub.add_parser("mcp", help="Serve the graph as MCP tools on stdio (for Cursor/Claude).")

    for module in (account, install, run, memory, sim):
        module.register(sub)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(tool_main())
