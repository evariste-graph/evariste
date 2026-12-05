"""A built-in project whose graph is Évariste itself."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Optional, Set, Tuple

from sqlalchemy.exc import IntegrityError

from evariste.db.base import now
from evariste.graph.model import Graph
from evariste.scanner.cache import deserialize_graph

EXAMPLE_KIND = "example"
EXAMPLE_NAME = "Évariste"
EXAMPLE_DESCRIPTION = (
    "This product, scanned on the server. "
    "Open the graph without connecting GitHub."
)
EXAMPLE_VERSION = "example"
EXAMPLE_REPOS = frozenset({"evariste-backend", "evariste-frontend"})

_lock = threading.Lock()


def is_example(project) -> bool:
    """True when ``project`` is the built-in self-scan, whatever it is named now."""
    return getattr(project, "kind", None) == EXAMPLE_KIND


def ensure_example_project(store, tenant_id: str) -> None:
    """Insert the example row the first time this tenant lists projects."""
    tenant = store.tenants.get(tenant_id)
    if tenant is None or tenant.example_seeded_at:
        return
    rows = store.projects.list(tenant_id)
    if not any(row.get("kind") == EXAMPLE_KIND for row in rows):
        try:
            store.projects.create(
                tenant_id=tenant_id,
                name=EXAMPLE_NAME,
                description=EXAMPLE_DESCRIPTION,
                kind=EXAMPLE_KIND,
            )
        except IntegrityError:
            # Another request created it at the same moment, or the user
            # already has a project of their own with this name.
            pass
    store.tenants.update(tenant_id, example_seeded_at=now())


def example_root() -> Optional[Path]:
    """Directory to scan."""
    override = os.environ.get("EVARISTE_EXAMPLE_ROOT", "").strip()
    if override:
        path = Path(override)
        if path.is_dir():
            return path
    here = Path(__file__).resolve()
    for parent in here.parents:
        backend = parent / "evariste-backend"
        frontend = parent / "evariste-frontend"
        if backend.is_dir() and frontend.is_dir():
            return parent
    try:
        import evariste
    except ImportError:
        return None
    pkg = Path(evariste.__file__).resolve().parent
    return pkg if pkg.is_dir() else None


def _cache_path() -> Path:
    override = os.environ.get("EVARISTE_EXAMPLE_CACHE", "").strip()
    if override:
        return Path(override)
    return Path.home() / ".evariste" / "server" / "example-graph.json"


def load_example_graph() -> Graph:
    """Return the cached self-scan, scanning once if the cache is empty."""
    path = _cache_path()
    stale = _older_than_sources(path)
    cached = None if stale else _read_cache(path)
    if cached is not None and cached.nodes:
        return cached
    with _lock:
        cached = None if _older_than_sources(path) else _read_cache(path)
        if cached is not None and cached.nodes:
            return cached
        graph = _scan_fresh()
        if graph.nodes:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = graph.to_dict()
            payload["sources"] = graph.sources
            path.write_text(json.dumps(payload))
        return graph


def resolve_view(project) -> Optional[Tuple[Graph, Set[str], str]]:
    """Graph to draw for ``project``."""
    if not is_example(project):
        return None
    return load_example_graph(), set(EXAMPLE_REPOS), EXAMPLE_VERSION


def _older_than_sources(path: Path) -> bool:
    """True when a scanned source file changed after the cache was written."""
    root = example_root()
    if root is None or not path.is_file():
        return False
    written = path.stat().st_mtime
    for sub in ("evariste-backend/src", "evariste-frontend/src"):
        base = root / sub
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in ("node_modules", "__pycache__", "dist")]
            for name in filenames:
                if name.endswith((".py", ".ts", ".tsx")):
                    try:
                        if os.stat(os.path.join(dirpath, name)).st_mtime > written:
                            return True
                    except OSError:
                        continue
    return False


def _read_cache(path: Path) -> Optional[Graph]:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    graph = Graph()
    deserialize_graph(payload, graph)
    return graph


def _scan_fresh() -> Graph:
    """Scan backend ``src`` and frontend ``src`` into one graph."""
    from evariste.scanner.engine import scan

    root = example_root()
    graph = Graph()
    if root is None:
        return graph
    backend = root / "evariste-backend" / "src"
    frontend = root / "evariste-frontend" / "src"
    if backend.is_dir():
        scan(str(backend), graph=graph, repo="evariste-backend", languages=["python"])
    tests = root / "evariste-backend" / "tests"
    if tests.is_dir():
        # ``external=True`` keeps test → src calls across the two scans;
        # the merged graph is pruned once both halves are in.
        from evariste.scanner.resolution import prune_external
        scan(str(tests), graph=graph, repo="evariste-backend", languages=["python"],
             external=True)
        prune_external(graph)
    if frontend.is_dir():
        scan(str(frontend), graph=graph, repo="evariste-frontend", languages=["ts"])
    if not graph.nodes and root.is_dir():
        scan(str(root), graph=graph, repo="evariste-backend", languages=["python"])
    return graph
