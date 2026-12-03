"""Functions nothing reaches: no call, no reference, no framework entry.

A function is live when something calls it (``call``), uses it as a value
(``refs``: callbacks, registries, ``Depends(x)``, module-level code), or
something outside the graph runs it:

* test code — the test runner calls it;
* ``__dunder__`` methods — the language calls them;
* decorated functions, except plain wrappers — the decorator registers
  or exposes them (routes, fixtures, ``@property``, validators);
* methods that override a base — the base's callers dispatch to them,
  including bases from libraries (``ast.NodeVisitor.visit_*``).

Nested functions belong to their parent and are never reported.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from evariste.graph.annotations import is_test_file
from evariste.graph.model import Graph, Node, base_names

# Decorators that only wrap: the function is still reached by calls.
_PLAIN_WRAPPERS = frozenset({"staticmethod", "classmethod", "wraps", "lru_cache", "cache",
                             "cached_property", "abstractmethod", "override", "overload"})


def _decorator_name(text: str) -> str:
    return text.lstrip("@").split("(", 1)[0].rsplit(".", 1)[-1]


def _overrides(graph: Graph, method: Node, classes: Dict[str, List[Node]], seen: set) -> bool:
    """True if ``method``'s class has a base that defines (or, for a library
    base, may define) a method of the same name."""
    cls = graph.nodes.get(method.parent or "")
    if cls is None or cls.kind != "class" or cls.id in seen:
        return False
    seen.add(cls.id)
    for ref in base_names(cls.signature):
        name = ref.rsplit(".", 1)[-1]
        if name in ("object", "Generic", "Protocol", "ABC"):
            continue
        bases = classes.get(name)
        if not bases:
            return True
        for base in bases:
            own = graph.nodes.get(f"{base.id}.{method.label}")
            if own is not None or _overrides(graph, Node(id="", label=method.label, kind="function",
                                                         parent=base.id), classes, seen):
                return True
    return False


def _entry_point(graph: Graph, n: Node, classes: Dict[str, List[Node]]) -> Optional[str]:
    if is_test_file(n.file):
        return "test"
    if n.label.startswith("__") and n.label.endswith("__"):
        return "dunder"
    if any(_decorator_name(d) not in _PLAIN_WRAPPERS for d in (n.decorators or [])):
        return "decorated"
    if _overrides(graph, n, classes, set()):
        return "override"
    return None


def dead_functions(graph: Graph) -> List[Node]:
    """Top-level functions and methods with no caller, no reference and no
    framework entry, sorted by id."""
    reached = {e.target for e in graph.edges if e.kind in ("call", "refs")}
    classes: Dict[str, List[Node]] = {}
    for c in graph.nodes.values():
        if c.kind == "class" and c.file:
            classes.setdefault(c.label, []).append(c)
    out = []
    for n in graph.nodes.values():
        if n.kind != "function" or n.id in reached:
            continue
        parent = graph.nodes.get(n.parent or "")
        if parent is not None and parent.kind == "function":
            continue
        if _entry_point(graph, n, classes) is None:
            out.append(n)
    return sorted(out, key=lambda n: n.id)
