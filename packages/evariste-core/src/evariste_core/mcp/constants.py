"""Protocol identity, result limits and JSON-RPC error codes."""

from __future__ import annotations

# Pinned to the widely-deployed MCP revision.
PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "evariste"

# Kept in sync with ``pyproject.toml`` / ``evariste.__version__``. We
# import lazily to avoid a circular reference at module-init time.
try:
    from evariste_core import __version__ as _PKG_VERSION
except Exception:   # pragma: no cover — belt-and-suspenders
    _PKG_VERSION = "0.0.0"
SERVER_VERSION = _PKG_VERSION

# Hard cap on how many edges/nodes a single tool call may return.
DEFAULT_LIMIT = 200
MAX_LIMIT = 2000

# JSON-RPC reserved error codes + our own application range.
E_PARSE = -32700
E_INVALID_REQ = -32600
E_METHOD_NOT_FOUND = -32601
E_INVALID_PARAMS = -32602
E_INTERNAL = -32603
_E_APP = -32000   # anything above this is ours
