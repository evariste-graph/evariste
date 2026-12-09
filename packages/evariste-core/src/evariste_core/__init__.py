"""Évariste Core Engine — shared static graph, Knowledge Graph, recall GPS, MCP tools, and runtime tracer."""
from __future__ import annotations

from evariste_core._bridge import CORE_SUBPACKAGES, install_evariste_bridge
from evariste_core.ports import CoreHooks, configure_hooks, get_hooks

__all__ = [
    "CORE_SUBPACKAGES",
    "CoreHooks",
    "configure_hooks",
    "get_hooks",
    "install_evariste_bridge",
    "__version__",
]
__version__ = "0.5.0"
