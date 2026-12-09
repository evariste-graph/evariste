"""Évariste — structural code-graph engine, Knowledge Graph, MCP server, and local workspace UI."""

from evariste_core import configure_hooks, install_evariste_bridge

# Map evariste.{graph,scanner,analysis,agent,mcp,runtime}.* -> evariste_core.*
install_evariste_bridge()

from evariste.core.telemetry import span as _span  # noqa: E402

configure_hooks(span=_span)

from evariste_core.agent.local import scan_and_upload  # noqa: E402
from evariste_core.agent.recall import recall, save_local_stamps, stamp_verified  # noqa: E402
from evariste_core.runtime.tracer import (  # noqa: E402
    trace,
    module_trace,
    events,
    runs,
    run_events,
    set_cache,
    set_capture,
    set_run_metadata,
    replay,
)
from evariste_core.runtime.push import attach_runtime, detach_runtime  # noqa: E402
from evariste_core.scanner.engine import scan  # noqa: E402

__all__ = [
    "trace", "module_trace", "events", "runs", "run_events",
    "set_cache", "set_capture", "set_run_metadata", "replay",
    "scan",
    "recall", "stamp_verified", "save_local_stamps", "scan_and_upload",
    "attach_runtime", "detach_runtime",
]
__version__ = "0.5.0"
