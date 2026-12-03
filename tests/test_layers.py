"""Package layering: lower packages never import upper ones.

Counts every ``evariste.*`` import, including the ones deferred inside
functions — a lazy import still couples the packages.
"""

import ast
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "evariste"

# Package -> the evariste packages it may import. Anything not listed
# here (agent, analysis, mcp, services, api, cli) is an upper layer.
ALLOWED = {
    "core": set(),
    "schemas": set(),
    "graph": set(),
    "scanner": {"core", "graph"},
    "runtime": {"core"},
    "db": {"core"},
    "repositories": {"core", "db", "graph", "scanner"},
    "auth": {"core", "db", "repositories"},
}
ENTRY_POINTS = {"api", "cli"}


def _imports(package: str):
    for path in sorted((PACKAGE_ROOT / package).rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            for module in modules:
                parts = module.split(".")
                if parts[0] == "evariste" and len(parts) > 1 and parts[1] != package:
                    yield f"{path.relative_to(PACKAGE_ROOT)}:{node.lineno}", parts[1]


@pytest.mark.parametrize("package", sorted(ALLOWED))
def test_lower_layer_imports_only_below(package: str) -> None:
    bad = [f"{where} -> {target}" for where, target in _imports(package) if target not in ALLOWED[package]]
    assert not bad, f"{package} imports packages above it:\n" + "\n".join(bad)


HTTP_MODULES = {"auth/deps.py", "mcp/transports/websocket.py"}


def test_http_framework_stays_at_the_edge() -> None:
    """Services raise :mod:`evariste.services.errors`; only the gateway speaks HTTP."""
    bad = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        rel = path.relative_to(PACKAGE_ROOT).as_posix()
        if rel.startswith("api/") or rel in HTTP_MODULES:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            bad += [f"{rel}:{node.lineno} -> {m}" for m in modules if m.split(".")[0] in {"fastapi", "starlette"}]
    assert not bad, "fastapi/starlette imported outside the gateway:\n" + "\n".join(bad)


def test_nothing_imports_the_entry_points() -> None:
    packages = [p.name for p in PACKAGE_ROOT.iterdir() if (p / "__init__.py").exists()]
    bad = [
        f"{where} -> {target}"
        for package in packages
        if package not in ENTRY_POINTS
        for where, target in _imports(package)
        if target in ENTRY_POINTS
    ]
    assert not bad, "only api/cli may import api/cli:\n" + "\n".join(bad)
