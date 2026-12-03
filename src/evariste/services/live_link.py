"""Developer checkouts mirrored into a dashboard project.

A linked ``evariste-mcp`` uploads its single-repo snapshot as usual,
then calls :func:`merge_repo_upload`. The project's graph keeps every
other repo; only the linked repo's nodes are swapped, the frontend and
backend are linked again, and the result lands on the project stream
so the PM's map reloads. :data:`PRESENCE` tracks which developers have
a socket open on the project, for the dashboard's Live chip.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from evariste.graph.model import Graph
from evariste.repositories import Store
from evariste.services.activity import BUS, project_stream


@dataclass
class MergeResult:
    version: str
    nodes: int
    edges: int
    changed: List[str]
    files: List[str]


def _fingerprints(graph: Graph, repo: str) -> Dict[str, str]:
    """What each of ``repo``'s nodes *is*, ignoring where it sits.

    Local uploads carry no file text, so this is the node's serialized
    shape without positions, plus its body length and what it calls:
    a moved function is unchanged, an edited one is not.
    """
    calls: Dict[str, List[str]] = {}
    for e in graph.edges:
        calls.setdefault(e.source, []).append(f"{e.kind}:{e.target}")
    out: Dict[str, str] = {}
    for nid, node in graph.nodes.items():
        if node.repo != repo:
            continue
        d = node.to_dict()
        for key in ("line", "end_line", "file"):
            d.pop(key, None)
        d["span"] = (node.end_line or 0) - (node.line or 0)
        d["calls"] = sorted(calls.get(nid, []))
        body = json.dumps(d, sort_keys=True, default=str)
        out[nid] = hashlib.sha1(body.encode("utf-8")).hexdigest()
    return out


def _without_repo(graph: Graph, repo: str) -> Tuple[Graph, Dict[str, str]]:
    """``graph`` minus ``repo``'s nodes and every edge touching them,
    plus the fingerprints of the removed nodes."""
    kept = Graph()
    before = _fingerprints(graph, repo)
    for nid, node in graph.nodes.items():
        if node.repo != repo:
            kept.add_node(node)
    for e in graph.edges:
        if e.source in kept.nodes and e.target in kept.nodes:
            kept.add_edge(e)
    kept.sources.update(graph.sources)
    return kept, before


def merge_repo_upload(store: Store, tenant_id: str, project_id: str,
                      version: str, repo: str) -> Optional[MergeResult]:
    """Fold the uploaded single-repo snapshot ``version`` into the project.

    Returns ``None`` when the upload is unknown. Raises ``ValueError``
    when ``repo`` is not attached to the project.
    """
    from evariste.scanner.engine import _apply_repo_namespace
    from evariste.services.scanning import _merge_into, _snapshot_composite

    attached = {r.name for r in store.repos.list_for_project(tenant_id, project_id)}
    if repo not in attached:
        raise ValueError(f"{repo} is not attached to this project")
    upload = store.snapshots.load_graph(tenant_id, version, fresh=True)
    if upload is None:
        return None
    _apply_repo_namespace(upload, repo)

    stream = project_stream(project_id)
    meta = store.snapshots.latest(tenant_id, stream=stream, legacy_fallback=False)
    current = store.snapshots.load_graph(tenant_id, meta.version) if meta else None
    composite, before = _without_repo(current or Graph(), repo)
    _merge_into(composite, upload)

    after = _fingerprints(composite, repo)
    changed = [nid for nid, fp in after.items() if before.get(nid) != fp]
    files = sorted({composite.nodes[n].file or "" for n in changed} - {""})
    new_meta = _snapshot_composite(composite, store, tenant_id, stream)
    try:
        from evariste.services.test_database import refresh_after_scan
        refresh_after_scan(store, tenant_id, project_id, composite)
    except Exception:  # pragma: no cover - the map matters more than the test DB
        pass
    return MergeResult(version=new_meta.version, nodes=new_meta.nodes,
                       edges=new_meta.edges, changed=changed[:200], files=files)


def publish_edit(tenant_id: str, project_id: str, result: MergeResult, *,
                 who: Optional[str], repo: str, branch: Optional[str]) -> None:
    """Light what changed. Only a handful of files fit in the path line;
    the node ids carry the whole change."""
    BUS.publish(tenant_id, project_id, {
        "type": "edit",
        "tool": "live_link",
        "path": result.files[0] if len(result.files) == 1 else f"{len(result.files)} files",
        "node_ids": result.changed[:48],
        "branch": branch,
        "version": result.version,
        "who": who,
        "repo": repo,
    })


class Presence:
    """Who has a linked MCP socket open, per project. In memory, like the bus."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rows: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}

    def join(self, tenant_id: str, project_id: str, key: str,
             who: Optional[str], repo: Optional[str], branch: Optional[str]) -> None:
        now = int(time.time())
        with self._lock:
            self._rows.setdefault((tenant_id, project_id), {})[key] = {
                "who": who or "a developer", "repo": repo, "branch": branch,
                "since": now, "last_seen": now, "last_tool": None,
            }
        self._announce(tenant_id, project_id)

    def touch(self, tenant_id: str, project_id: str, key: str, tool: str) -> None:
        with self._lock:
            row = self._rows.get((tenant_id, project_id), {}).get(key)
            if row is not None:
                row["last_seen"] = int(time.time())
                row["last_tool"] = tool

    def leave(self, tenant_id: str, project_id: str, key: str) -> None:
        with self._lock:
            rows = self._rows.get((tenant_id, project_id), {})
            rows.pop(key, None)
            if not rows:
                self._rows.pop((tenant_id, project_id), None)
        self._announce(tenant_id, project_id)

    def list(self, tenant_id: str, project_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._rows.get((tenant_id, project_id), {})
            return sorted((dict(r) for r in rows.values()), key=lambda r: r["since"])

    def _announce(self, tenant_id: str, project_id: str) -> None:
        BUS.publish(tenant_id, project_id, {
            "type": "presence", "tool": "", "path": "", "node_ids": [],
            "sessions": self.list(tenant_id, project_id),
        })


PRESENCE = Presence()

_ID_KEYS = ("id", "node_id", "target", "source", "symbol")
_QUIET_TOOLS = frozenset({"brief", "recall", "rescan", "react_hooks", "logs", "flag"})


def _ids_in(arguments: Dict[str, Any]) -> List[str]:
    found: List[str] = []
    for key in _ID_KEYS:
        v = arguments.get(key)
        if isinstance(v, str):
            found.append(v)
    for v in arguments.get("ids") or []:
        if isinstance(v, str):
            found.append(v)
    return [i for i in dict.fromkeys(found) if "." in i and " " not in i]


class LinkedSession:
    """One editor socket from a checkout that ran ``evariste link``.

    The socket's graph is the developer's own upload (plain ids); the
    project's graph prefixes them with ``owner/name::``. Tool calls are
    re-addressed that way before they light the PM's map.
    """

    def __init__(self, tenant_id: str, project_id: str, repo: str,
                 who: Optional[str], branch: Optional[str], key: str) -> None:
        self.tenant_id = tenant_id
        self.project_id = project_id
        self.repo = repo
        self.who = who
        self.branch = branch
        self.key = key

    @classmethod
    def from_query(cls, store: Any, tenant_id: Optional[str],
                   params: Any, key: str) -> Optional["LinkedSession"]:
        project_id = (params.get("project") or "").strip()
        repo = (params.get("repo") or "").strip()
        if not (project_id and repo and tenant_id and store is not None):
            return None
        if store.projects.get(tenant_id, project_id) is None:
            return None
        if repo not in {r.name for r in store.repos.list_for_project(tenant_id, project_id)}:
            return None
        return cls(tenant_id, project_id, repo,
                   (params.get("who") or "").strip()[:80] or None,
                   (params.get("branch") or "").strip()[:120] or None, key)

    def open(self) -> None:
        PRESENCE.join(self.tenant_id, self.project_id, self.key,
                      self.who, self.repo, self.branch)

    def close(self) -> None:
        PRESENCE.leave(self.tenant_id, self.project_id, self.key)

    def note(self, msg: Dict[str, Any]) -> None:
        """Publish a ``focus`` event for a ``tools/call`` (or the bridge's
        note about a tool it answered locally)."""
        params = msg.get("params") or {}
        tool = str(params.get("name") or "")
        if not tool:
            return
        PRESENCE.touch(self.tenant_id, self.project_id, self.key, tool)
        if tool in _QUIET_TOOLS:
            return
        from evariste.graph.model import REPO_ID_SEP

        ids = [i if REPO_ID_SEP in i else f"{self.repo}{REPO_ID_SEP}{i}"
               for i in _ids_in(params.get("arguments") or {})]
        if not ids:
            return
        BUS.publish(self.tenant_id, self.project_id, {
            "type": "focus",
            "tool": tool,
            "path": ids[0].split(REPO_ID_SEP, 1)[-1],
            "node_ids": ids[:24],
            "branch": self.branch,
            "who": self.who,
            "repo": self.repo,
        })
