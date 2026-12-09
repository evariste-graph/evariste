"""Package layering: lower packages never import upper ones, and ``evariste_core`` stays isolated.

Counts every ``evariste.*`` and ``evariste_core.*`` import, including the ones
deferred inside functions — a lazy import still couples the packages.
"""

import ast
from pathlib import Path

import pytest

import evariste_core

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "evariste"
CORE_ROOT = Path(evariste_core.__file__).resolve().parent

# Host-app packages -> evariste packages they may import.
ALLOWED = {
    "core": set(),
    "schemas": set(),
    "db": {"core"},
    "repositories": {"core", "db", "graph", "scanner"},
    "auth": {"core", "db", "repositories"},
}

# Core-engine packages -> evariste_core packages they may import.
CORE_ALLOWED = {
    "graph": set(),
    "scanner": {"graph", "watermark", "config"},
    "runtime": {"config", "watermark"},
}

ENTRY_POINTS = {"api", "cli"}


def _imports(root: Path, package: str, prefix: str):
    pkg_dir = root / package
    if not pkg_dir.exists():
        return
    for path in sorted(pkg_dir.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            for module in modules:
                parts = module.split(".")
                if parts[0] == prefix and len(parts) > 1 and parts[1] != package:
                    yield f"{path.relative_to(root)}:{node.lineno}", parts[1]


@pytest.mark.parametrize("package", sorted(ALLOWED))
def test_lower_layer_imports_only_below(package: str) -> None:
    bad = [
        f"{where} -> {target}"
        for where, target in _imports(PACKAGE_ROOT, package, "evariste")
        if target not in ALLOWED[package]
    ]
    assert not bad, f"{package} imports packages above it:\n" + "\n".join(bad)


@pytest.mark.parametrize("package", sorted(CORE_ALLOWED))
def test_core_lower_layer_imports_only_below(package: str) -> None:
    bad = [
        f"{where} -> {target}"
        for where, target in _imports(CORE_ROOT, package, "evariste_core")
        if target not in CORE_ALLOWED[package]
    ]
    assert not bad, f"evariste_core.{package} imports packages above it:\n" + "\n".join(bad)


def test_evariste_core_never_imports_host_app() -> None:
    """``evariste_core`` must never directly import ``evariste.*`` — use ``evariste_core.ports``."""
    bad = []
    for path in sorted(CORE_ROOT.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            for m in modules:
                if m == "evariste" or m.startswith("evariste."):
                    bad.append(f"{path.relative_to(CORE_ROOT)}:{node.lineno} -> {m}")
    assert not bad, "evariste_core imports host-app evariste directly:\n" + "\n".join(bad)


def test_no_duplicated_core_dirs_in_host_package() -> None:
    """Core engine dirs live ONLY in ``evariste_core``, never duplicated under ``src/evariste/``."""
    dupes = [
        name for name in sorted(evariste_core.CORE_SUBPACKAGES)
        if (PACKAGE_ROOT / name).exists()
    ]
    assert not dupes, f"Duplicated core engine dirs found in {PACKAGE_ROOT}: {dupes}"


HTTP_MODULES = {"auth/deps.py", "mcp/transports/websocket.py"}


def test_http_framework_stays_at_the_edge() -> None:
    """Services raise :mod:`evariste.services.errors`; only the gateway speaks HTTP."""
    bad = []
    for root in (PACKAGE_ROOT, CORE_ROOT):
        for path in sorted(root.rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            if rel.startswith("api/") or rel in HTTP_MODULES:
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.module:
                    modules = [node.module]
                elif isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                else:
                    continue
                bad += [
                    f"{rel}:{node.lineno} -> {m}"
                    for m in modules
                    if m.split(".")[0] in {"fastapi", "starlette"}
                ]
    assert not bad, "fastapi/starlette imported outside the gateway:\n" + "\n".join(bad)


def test_nothing_imports_the_entry_points() -> None:
    packages = [p.name for p in PACKAGE_ROOT.iterdir() if (p / "__init__.py").exists()]
    bad = [
        f"{where} -> {target}"
        for package in packages
        if package not in ENTRY_POINTS
        for where, target in _imports(PACKAGE_ROOT, package, "evariste")
        if target in ENTRY_POINTS
    ]
    assert not bad, "only api/cli may import api/cli:\n" + "\n".join(bad)
