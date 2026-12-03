"""Passes that run once every file of a scan has been visited.

A visitor sees one file, so some call targets stay as placeholders: a name
imported through a package re-export, a method a base class or mixin
defines, a FastAPI dependency alias declared in another module. These
passes settle them against the whole graph, then drop what still points
nowhere. :func:`evariste.scanner.engine.scan` runs them in order.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set

from evariste.graph.annotations import is_test_file
from evariste.graph.model import Edge, Graph, Node, base_names

_PROJECT_MARKERS = ("pyproject.toml", "setup.py", "setup.cfg", ".git")
_PACKAGING_FILES = ("pyproject.toml", "setup.cfg", "setup.py")
_ENTRY_POINT = re.compile(r"=\s*[\"']?([A-Za-z_][\w.]*):([A-Za-z_][\w.]*)")
_REF_TARGET_KINDS = frozenset({"function", "endpoint", "class"})
_INTERFACE_BASES = frozenset({"Protocol", "ABC"})
_MAX_STRUCTURAL = 3  # more classes matching a Protocol's methods is ambiguous


def repoint(graph: Graph, new_target: Callable[[Edge], Optional[str]]) -> int:
    """Rebuild the edge list, moving each edge for which ``new_target``
    returns another id. Returns the number of edges moved."""
    moved = 0
    old, graph.edges, graph._edges_by_key = graph.edges, [], {}
    for e in old:
        target = new_target(e)
        if target and target != e.target:
            e = Edge(source=e.source, target=target, kind=e.kind, call_lines=list(e.call_lines))
            moved += 1
        graph.add_edge(e)
    return moved


def _unresolved(graph: Graph, e: Edge) -> bool:
    real = graph.nodes.get(e.target)
    return real is None or real.file is None


# ---- import names ---------------------------------------------------------- #

def enclosing_import_prefixes(base: Path, depth: int = 3) -> List[str]:
    """Import prefixes the scan root sits under: scanning ``repo/app`` whose
    code says ``from app.services import x`` gives ``["app."]``. Stops at the
    project root (the folder on ``sys.path``), which is not part of a name."""
    prefixes, names, d = [], [], base
    while len(names) < depth and d.parent != d and not any(
            (d / m).exists() for m in _PROJECT_MARKERS):
        names.insert(0, d.name)
        prefixes.append(".".join(names) + ".")
        d = d.parent
    return prefixes


def link_di_aliases(graph: Graph, above: Sequence[str] = ()) -> int:
    """Turn ``user: AdminUser`` into a call edge to ``get_admin``.

    Aliases are collected per file, but the function using one usually
    sits in another module. A use matches an alias by exact id, by trailing
    dotted path when the scan root adds a ``src.`` style prefix the import
    doesn't have, or without an ``above`` prefix when the scan root is
    inside the package. Returns the number of edges added.
    """
    aliases, uses = graph._di_aliases, graph._di_uses
    added = 0
    if aliases:
        for fn, ref, line in uses:
            ref = next((ref[len(p):] for p in above
                        if ref.startswith(p) and ref[len(p):] in aliases), ref)
            key = ref if ref in aliases else next(
                (k for k in aliases if k.endswith("." + ref)), None)
            for provider in aliases.get(key, []) if key else []:
                graph.add_edge(Edge(source=fn, target=provider, kind="call",
                                    call_lines=[line]))
                if provider not in graph.nodes:
                    graph.add_node(Node(id=provider, label=provider.split(".")[-1],
                                        kind="function"))
                added += 1
    aliases.clear()
    uses.clear()
    return added


def resolve_import_roots(graph: Graph, base: Path) -> int:
    """Re-point Python call targets whose import name differs from the node id.

    Module ids are file paths from the scan root, but Python import names
    start at the folder on ``sys.path``. Scanning above it (``src/`` layout)
    gives ids with extra leading segments (``src.evariste.x`` for
    ``evariste.x``); scanning inside a package gives ids missing some
    (``services.x`` for ``app.services.x``). Without this, those imports
    look external and get pruned. Returns the number of edges re-pointed.
    """
    strip: Dict[str, None] = {}
    for n in graph.nodes.values():
        if n.kind != "module" or not n.file or not n.file.endswith(".py"):
            continue
        parts = n.id.split(".")
        d = base
        dropped = 0
        for seg in parts[:-1]:
            d = d / seg
            if (d / "__init__.py").is_file():
                break
            dropped += 1
        if dropped:
            strip[".".join(parts[:dropped]) + "."] = None
    above = enclosing_import_prefixes(base)
    alias: Dict[str, str] = {}
    for nid, n in graph.nodes.items():
        if n.file is None:
            continue
        for prefix in strip:
            if nid.startswith(prefix):
                alias.setdefault(nid[len(prefix):], nid)
        if n.file.endswith(".py"):
            for prefix in above:
                alias.setdefault(prefix + nid, nid)
    if not alias:
        return 0
    return repoint(graph, lambda e: alias.get(e.target) if _unresolved(graph, e) else None)


class NameIndex:
    """Scanned nodes by import name: the exact id or one ending in ``.<name>``
    (``src.evariste.x`` for ``evariste.x``), through re-exports."""

    def __init__(self, graph: Graph, above: Sequence[str] = ()) -> None:
        self.graph = graph
        self.above = above  # import prefixes the scan root sits under
        self.by_last: Dict[str, List[str]] = {}
        for n in graph.nodes.values():
            if n.file:
                self.by_last.setdefault(n.id.rsplit(".", 1)[-1], []).append(n.id)

    def real(self, name: str) -> Optional[str]:
        for p in self.above:
            if name.startswith(p) and self.real_exact(name[len(p):]):
                return self.real_exact(name[len(p):])
        return self.real_exact(name)

    def real_exact(self, name: str) -> Optional[str]:
        cands = [i for i in self.by_last.get(name.rsplit(".", 1)[-1], ())
                 if i == name or i.endswith("." + name)]
        if name in cands:
            return name
        return cands[0] if len(cands) == 1 else None

    def rewrite(self, name: str, hops: int = 4) -> str:
        """``pkg.models.User.query`` → ``pkg.models.user.User.query`` when
        ``pkg/models/__init__.py`` re-exports ``User``."""
        for _ in range(hops):
            hit = self.real(name)
            if hit:
                return hit
            parts = name.split(".")
            for i in range(len(parts) - 1, 0, -1):
                mod = self.real(".".join(parts[:i]))
                if mod is not None:
                    break
            else:
                return name
            target = self.graph._reexports.get(mod, {}).get(parts[i])
            if target is None:
                return name
            name = ".".join([target] + parts[i + 1:])
        return name


def resolve_reexports(graph: Graph, base: Path) -> int:
    """Re-point calls and references that go through a package's re-export.
    Returns the number of edges re-pointed."""
    if not graph._reexports:
        return 0
    idx = NameIndex(graph, enclosing_import_prefixes(base))

    def target(e: Edge) -> Optional[str]:
        if e.kind not in ("call", "refs") or not _unresolved(graph, e):
            return None
        new = idx.rewrite(e.target)
        if new != e.target and new not in graph.nodes:
            graph.add_node(Node(id=new, label=new.rsplit(".", 1)[-1], kind="function"))
        return new

    return repoint(graph, target)


def warn_on_scan_root(graph: Graph, base: Path, threshold: int = 5) -> None:
    """Warn when modules import a folder that encloses the scan root
    (``from app.x import y`` while scanning ``app/`` or below) and those
    imports still resolve to nothing: their calls are dropped as external."""
    above = enclosing_import_prefixes(base)
    enclosing = {p.rstrip(".").split(".")[0] for p in above}
    enclosing -= {n.id.split(".")[0] for n in graph.nodes.values()
                  if n.kind == "module" and n.file and n.file.endswith(".py")}
    if not enclosing:
        return
    idx = NameIndex(graph, above)
    lost = [target.split(".")[0] for imports in graph._reexports.values()
            for target in imports.values()
            if target.split(".")[0] in enclosing and graph.nodes.get(idx.rewrite(target)) is None]
    if len(lost) >= threshold:
        names = "', '".join(sorted(set(lost)))
        graph.warn(f"{len(lost)} imports name '{names}', a folder around the scan root "
                   f"'{base}', and do not resolve; scan the folder that contains it "
                   f"(its project root) so they do.")


# ---- classes ---------------------------------------------------------------- #

class ClassIndex:
    """Scanned classes by name, with what each one inherits."""

    def __init__(self, graph: Graph) -> None:
        self.graph = graph
        self.by_label: Dict[str, List[Node]] = {}
        self.members: Dict[str, Set[str]] = {}
        for n in graph.nodes.values():
            if n.kind == "class" and n.file:
                self.by_label.setdefault(n.label, []).append(n)
        for n in graph.nodes.values():
            if n.kind == "function" and n.parent and n.file:
                self.members.setdefault(n.parent, set()).add(n.label)

    def find(self, ref: str, near: str = "") -> Optional[Node]:
        """The class ``ref`` names (by id suffix), preferring the one closest
        to ``near`` in the package tree."""
        cands = [c for c in self.by_label.get(ref.rsplit(".", 1)[-1], [])
                 if c.id == ref or c.id.endswith("." + ref)]
        if not cands:
            return None
        return max(cands, key=lambda c: len(os.path.commonprefix([c.id, near or ref])))

    def ancestors(self, cls: Node) -> Iterable[Node]:
        """``cls`` then its scanned bases, depth first, each once."""
        stack, seen = [cls], set()
        while stack and len(seen) <= 12:
            c = stack.pop()
            if c.id in seen:
                continue
            seen.add(c.id)
            yield c
            bases = [self.find(b.rsplit(".", 1)[-1], near=c.id) for b in base_names(c.signature)]
            stack.extend(reversed([b for b in bases if b is not None]))

    def defining(self, cls: Node, method: str) -> Optional[str]:
        """Id of the ``method`` that ``cls`` runs: its own or an ancestor's."""
        return next((f"{c.id}.{method}" for c in self.ancestors(cls)
                     if method in self.members.get(c.id, ())), None)

    def field_class(self, cls: Node, name: str) -> Optional[Node]:
        """Class of the field ``cls.name`` (``self.users = UsersRepo()``)."""
        ref = next((self.graph._field_types[c.id][name] for c in self.ancestors(cls)
                    if name in self.graph._field_types.get(c.id, {})), None)
        return self.find(ref, near=cls.id) if ref else None


def resolve_inherited_methods(graph: Graph) -> int:
    """Point ``Store.users.create`` call targets at the defining method.

    A typed receiver gives ``<class>[.field…].<method>``, but the method
    often lives on a base or mixin, and each field hop has its own class.
    The class part may carry an import path (``evariste.repositories.Store``),
    so it matches by id suffix. A module holding typed globals
    (``BUS = ActivityBus()``) works as the container too.
    Returns the number of edges re-pointed.
    """
    classes = ClassIndex(graph)
    modules: Dict[str, List[Node]] = {}
    for n in graph.nodes.values():
        if n.kind == "module" and n.id in graph._field_types:
            modules.setdefault(n.id.rsplit(".", 1)[-1], []).append(n)

    def container(ref: str) -> Optional[Node]:
        cls = classes.find(ref)
        if cls is not None:
            return cls
        cands = [m for m in modules.get(ref.rsplit(".", 1)[-1], [])
                 if m.id == ref or m.id.endswith("." + ref)]
        return cands[0] if len(cands) == 1 else None

    def resolve(target: str) -> Optional[str]:
        parts = target.split(".")
        for i in range(len(parts) - 1, 0, -1):
            cls = container(".".join(parts[:i]))
            if cls is None:
                continue
            for name in parts[i:-1]:
                cls = classes.field_class(cls, name)
                if cls is None:
                    return None
            return classes.defining(cls, parts[-1])
        return None

    return repoint(graph, lambda e: resolve(e.target) if (
        e.kind == "call" and "." in e.target and e.target[:1] != "." and _unresolved(graph, e)
    ) else None)


def link_protocol_implementations(graph: Graph) -> int:
    """A call on a ``Protocol`` or ``ABC`` method also reaches the scanned
    classes that implement it, since the caller receives one of them at run
    time. Subclasses always count. Classes that only match the methods count
    when the match is specific: two or more declared methods, and at most
    :data:`_MAX_STRUCTURAL` such classes. Test classes are left out.
    Returns the number of edges added."""
    classes = ClassIndex(graph)
    interfaces: Dict[str, Set[str]] = {}
    for group in classes.by_label.values():
        for c in group:
            bases = {b.rsplit(".", 1)[-1] for b in base_names(c.signature)}
            if bases & _INTERFACE_BASES or "ABCMeta" in (c.signature or ""):
                declared = {m for m in classes.members.get(c.id, ()) if not m.startswith("__")}
                if declared:
                    interfaces[c.id] = declared
    if not interfaces:
        return 0
    concrete = [c for group in classes.by_label.values() for c in group
                if c.id not in interfaces and not is_test_file(c.file)]
    lineage = {c.id: list(classes.ancestors(c)) for c in concrete}
    inherited = {cid: set().union(*(classes.members.get(a.id, set()) for a in anc))
                 for cid, anc in lineage.items()}
    implementors: Dict[str, List[Node]] = {}
    for i, declared in interfaces.items():
        nominal = [c for c in concrete if any(a.id == i for a in lineage[c.id])]
        structural = [c for c in concrete if c not in nominal and declared <= inherited[c.id]]
        if len(declared) < 2 or len(structural) > _MAX_STRUCTURAL:
            structural = []  # ``get`` alone matches every repository
        implementors[i] = nominal + structural
    added: List[Edge] = []
    for e in graph.edges:
        iface, _, method = e.target.rpartition(".")
        if e.kind != "call" or method not in interfaces.get(iface, ()):
            continue
        for c in implementors[iface]:
            hit = classes.defining(c, method)
            if hit and hit != e.target:
                added.append(Edge(source=e.source, target=hit, kind="call",
                                  call_lines=list(e.call_lines)))
    for e in added:
        graph.add_edge(e)
    return len(added)


# ---- references and cleanup ------------------------------------------------- #

def link_entry_points(graph: Graph, base: Path) -> None:
    """``evariste = "evariste.cli:main"`` (console scripts, entry points) in the
    nearest packaging files: a ``refs`` edge from the function's module, since
    the installer, not the code, calls it."""
    d, texts = base, []
    for _ in range(3):
        texts += [(d / f).read_text(errors="replace") for f in _PACKAGING_FILES if (d / f).is_file()]
        if texts or d.parent == d:
            break
        d = d.parent
    idx = NameIndex(graph)
    for m, f in {pair for t in texts for pair in _ENTRY_POINT.findall(t)}:
        hit = graph.nodes.get(idx.rewrite(f"{m}.{f}"))
        if hit is not None and hit.file and hit.parent:
            graph.add_edge(Edge(source=hit.parent, target=hit.id, kind="refs"))


def keep_resolved_refs(graph: Graph) -> None:
    """Drop ``refs`` edges that do not land on a scanned function or class
    (local variables, attributes, library names) and self-references."""
    def keep(e: Edge) -> bool:
        if e.kind != "refs":
            return True
        n = graph.nodes.get(e.target)
        return n is not None and n.file is not None and n.kind in _REF_TARGET_KINDS \
            and e.target != e.source
    graph.edges = [e for e in graph.edges if keep(e)]
    graph._edges_by_key = {k: e for k, e in graph._edges_by_key.items() if keep(e)}


def prune_external(graph: Graph) -> None:
    """Drop placeholder nodes (no ``file``: call targets that never resolved)
    and the edges that reference them, so the graph stays consistent."""
    keep = {nid for nid, n in graph.nodes.items() if n.file is not None}
    graph.nodes = {k: v for k, v in graph.nodes.items() if k in keep}
    graph.edges = [e for e in graph.edges
                   if e.source in keep and e.target in keep]
    graph._edges_by_key = {k: e for k, e in graph._edges_by_key.items()
                           if e.source in keep and e.target in keep}
