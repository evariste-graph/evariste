"""Transparent import bridge mapping ``evariste.<core_pkg>.*`` -> ``evariste_core.<core_pkg>.*``.

Both ``evariste-oss`` and ``evariste-backend`` call :func:`install_evariste_bridge`
from ``evariste/__init__.py``. Any import of ``evariste.graph``, ``evariste.scanner``,
``evariste.analysis``, ``evariste.agent``, ``evariste.mcp``, or ``evariste.runtime``
(or any submodule beneath them) resolves to the exact same Python module object
as ``evariste_core.<subpkg>.*``.

That guarantees:
- Zero duplicated engine files across repos.
- ``evariste.graph.model.Node is evariste_core.graph.model.Node`` (no duplicate classes/ContextVars).
- Existing ``from evariste.scanner.engine import scan`` and ``monkeypatch.setattr("evariste.agent...")``
  keep working identically without breaking callers or tests.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
from types import ModuleType
from typing import Optional, Sequence

CORE_SUBPACKAGES = frozenset({
    "graph",
    "scanner",
    "analysis",
    "agent",
    "mcp",
    "runtime",
})


class _CoreAliasLoader(importlib.abc.Loader):
    """Loader that returns the already-real ``evariste_core.*`` module object."""

    def __init__(self, target_name: str) -> None:
        self.target_name = target_name

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        mod = importlib.import_module(self.target_name)
        sys.modules[spec.name] = mod
        return mod

    def exec_module(self, module: ModuleType) -> None:
        # Target module was already executed by importlib.import_module().
        return None


class _EvaristeCoreFinder(importlib.abc.MetaPathFinder):
    """Redirect ``evariste.<core_pkg>[.*]`` imports to ``evariste_core.<core_pkg>[.*]``."""

    def find_spec(
        self,
        fullname: str,
        path: Optional[Sequence[str]],
        target: Optional[ModuleType] = None,
    ) -> Optional[importlib.machinery.ModuleSpec]:
        if not fullname.startswith("evariste."):
            return None
        rest = fullname[len("evariste."):]
        top = rest.split(".", 1)[0]
        if top not in CORE_SUBPACKAGES:
            return None
        target_name = f"evariste_core.{rest}"
        real_spec = importlib.util.find_spec(target_name)
        if real_spec is None:
            return None
        spec = importlib.machinery.ModuleSpec(
            name=fullname,
            loader=_CoreAliasLoader(target_name),
            origin=real_spec.origin,
            is_package=real_spec.submodule_search_locations is not None,
        )
        if real_spec.submodule_search_locations is not None:
            spec.submodule_search_locations = list(real_spec.submodule_search_locations)
        return spec


_INSTALLED = False


def install_evariste_bridge() -> None:
    """Install the ``evariste.*`` -> ``evariste_core.*`` finder once (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return
    # Insert at front so stale/cached lookups always resolve through evariste_core.
    if not any(isinstance(f, _EvaristeCoreFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _EvaristeCoreFinder())
    _INSTALLED = True
