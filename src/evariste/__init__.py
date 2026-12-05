"""Évariste — call graph for Python, TypeScript, JavaScript, Java, and C#."""

from evariste.agent.local import scan_and_upload
from evariste.agent.recall import recall, save_local_stamps, stamp_verified
from evariste.runtime.tracer import (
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
from evariste.runtime.push import attach_runtime, detach_runtime
from evariste.scanner.engine import scan

__all__ = [
    "trace", "module_trace", "events", "runs", "run_events",
    "set_cache", "set_capture", "set_run_metadata", "replay",
    "scan",
    "recall", "stamp_verified", "save_local_stamps", "scan_and_upload",
    "attach_runtime", "detach_runtime",
]
__version__ = "0.5.0"
