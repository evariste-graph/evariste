"""Every ``from evariste.x import name`` resolves, including imports deferred inside functions.

A lazy import only fails when its code path runs, so the suite would not notice
one that a move broke (``evariste admin`` did, after ``server/`` became ``api/``).
"""

import ast
import importlib
from pathlib import Path

ROOTS = [Path(__file__).resolve().parents[1] / d for d in ("src", "tests")]


def _unresolved():
    for root in ROOTS:
        for path in sorted(root.rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text())):
                if not (isinstance(node, ast.ImportFrom) and node.level == 0 and node.module
                        and node.module.split(".")[0] == "evariste"):
                    continue
                module = importlib.import_module(node.module)
                for alias in node.names:
                    if alias.name == "*" or hasattr(module, alias.name):
                        continue
                    try:
                        importlib.import_module(f"{node.module}.{alias.name}")
                    except ImportError:
                        yield f"{path.relative_to(root.parent)}:{node.lineno}: {node.module} has no {alias.name}"


def test_every_evariste_from_import_resolves() -> None:
    bad = list(_unresolved())
    assert not bad, "\n".join(bad)
