"""Évariste — call graph for Python, TypeScript, JavaScript, Java, and C#.

Only the small public surface is re-exported here so users can write
``import evariste`` and immediately reach for the things that matter.

The visualization is **cloud-only** since Oct 2026: there is no
local HTML/JS UI any more.  Run ``evariste view PATH`` to scan a
tree, upload it to the configured gateway with your API key, and
open the dashboard.
To push live runtime events while an app is running, use
``evariste.attach_runtime(url=..., api_key=...)``.
"""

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
