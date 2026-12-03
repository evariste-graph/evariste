"""Allow ``python -m evariste …`` after a pip install.

The curl installer uses this so we don't require ``~/.local/bin`` to be
on PATH before the first ``login`` / ``bootstrap`` / ``add-to-workspace``.
"""

from __future__ import annotations


from evariste.cli.main import tool_main

if __name__ == "__main__":
    raise SystemExit(tool_main())
