"""Allow ``python -m evariste …`` after a pip install."""

from __future__ import annotations


from evariste.cli.main import tool_main

if __name__ == "__main__":
    raise SystemExit(tool_main())
