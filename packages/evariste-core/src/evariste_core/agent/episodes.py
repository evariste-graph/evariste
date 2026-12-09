"""Server-side ground-truth episode memory and taxonomy of code changes."""
from __future__ import annotations

import hashlib
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from evariste_core.graph.annotations import is_test_file
from evariste_core.graph.model import Graph, Node

if TYPE_CHECKING:
    from evariste_core.ports import EpisodeStoreProtocol as Store

_FRONT_EXT = (".ts", ".tsx", ".js", ".jsx", ".vue", ".svelte")
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "into", "that", "this", "when",
    "add", "make", "update", "change", "fix", "use", "can", "should", "new",
})

# Canonical taxonomy of recurring software change motifs ("the 99% rhythms")
MOTIF_VERTICAL_PASSTHROUGH = "vertical_passthrough"
MOTIF_CONTRACT_ROUTE = "contract_route"
MOTIF_ROUTE_SIBLING = "route_sibling"
MOTIF_UI_LOCAL = "ui_local"
MOTIF_SIGNATURE_REFACTOR = "signature_refactor"
MOTIF_SERVICE_LOGIC = "service_logic"
MOTIF_GENERAL_CLUSTER = "general_cluster"


@dataclass(frozen=True)
class GraphDiff:
    """Ground-truth symbol-level AST diff between two graph snapshots."""

    modified: List[str]
    added: List[str]
    deleted: List[str]
    source_changed: List[str]
    test_changed: List[str]


@dataclass
class _MemEpisode:
    id: str
    stream: Optional[str]
    start_snapshot: Optional[str]
    query: str
    predicted_nodes: List[str]
    confidence: float
    motif: str
    tenant_id: Optional[str] = None
    status: str = "open"
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    changed_nodes: Optional[List[str]] = None
    precision: Optional[float] = None
    recall_rate: Optional[float] = None
    created_at: int = field(default_factory=lambda: int(time.time()))


_MEM_LOCK = threading.Lock()
_MEM_EPISODES: Deque[_MemEpisode] = deque(maxlen=256)


def _tokens(text: str) -> Set[str]:
    parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text or "").replace("_", " ").lower()
    return {t for t in _TOKEN_RE.findall(parts) if t not in _STOPWORDS}


def node_role(node: Node) -> str:
    """Project a graph node onto its structural architecture layer role."""
    path = (node.file or "").replace("\\", "/")
    if is_test_file(path):
        return "test"
    if node.kind == "endpoint":
        return "endpoint"
    if path.endswith(_FRONT_EXT):
        return "fetch" if node.http_calls else "ui"
    if node.kind == "class":
        if "/models/" in path or path.endswith("/models.py"):
            return "model"
        if "/schemas/" in path or path.endswith("/schemas.py") or node.fields:
            return "schema"
    return "service"


def classify_motif(
    graph: Graph,
    node_ids: Sequence[str],
    *,
    added_ids: Iterable[str] = (),
) -> str:
    """Map a set of touched nodes onto its canonical change taxonomy cluster."""
    valid = [nid for nid in node_ids if nid in graph.nodes and not is_test_file(graph.nodes[nid].file or "")]
    if not valid:
        return MOTIF_SERVICE_LOGIC

    roles = {node_role(graph.nodes[nid]) for nid in valid}
    added_set = set(added_ids)
    if any(nid in added_set and graph.nodes[nid].kind == "endpoint" for nid in valid):
        return MOTIF_ROUTE_SIBLING

    has_front = bool(roles & {"ui", "fetch"})
    has_back_api = "endpoint" in roles
    has_data = bool(roles & {"model", "schema"})

    if has_front and (has_back_api or has_data):
        return MOTIF_VERTICAL_PASSTHROUGH
    if has_front and not has_back_api and not has_data and "service" not in roles:
        return MOTIF_UI_LOCAL
    if has_back_api and has_data:
        return MOTIF_CONTRACT_ROUTE

    valid_set = set(valid)
    in_fan: Dict[str, int] = {}
    for edge in graph.edges:
        if edge.kind == "call" and edge.source in valid_set and edge.target in valid_set:
            in_fan[edge.target] = in_fan.get(edge.target, 0) + 1
    if any(cnt >= 3 for cnt in in_fan.values()):
        return MOTIF_SIGNATURE_REFACTOR
    if len(valid) <= 4:
        return MOTIF_SERVICE_LOGIC
    return MOTIF_GENERAL_CLUSTER


def _out_edge_map(graph: Graph) -> Dict[str, List[Tuple[str, str, Tuple[int, ...]]]]:
    out: Dict[str, List[Tuple[str, str, Tuple[int, ...]]]] = {}
    for edge in graph.edges:
        out.setdefault(edge.source, []).append((edge.target, edge.kind, tuple(edge.call_lines or ())))
    for rows in out.values():
        rows.sort()
    return out


def _node_digest(
    graph: Graph,
    nid: str,
    out_edges: Dict[str, List[Tuple[str, str, Tuple[int, ...]]]],
    *,
    read_disk: bool = False,
) -> Tuple[str, Optional[str]]:
    node = graph.nodes[nid]
    span = (int(node.end_line) - int(node.line)) if (node.line and node.end_line) else 0
    h = hashlib.sha1()
    h.update(
        f"{node.kind}|{node.route or ''}|{node.signature or ''}|{span}|".encode("utf-8")
    )
    if node.decorators:
        h.update(",".join(node.decorators).encode("utf-8"))
    if node.fields:
        h.update(repr(node.fields).encode("utf-8"))
    if node.params:
        h.update(repr(sorted(node.params.items())).encode("utf-8"))
    if nid in out_edges:
        h.update(repr([(t, k) for t, k, _ in out_edges[nid]]).encode("utf-8"))
    struct_hex = h.hexdigest()

    src_text: Optional[str] = None
    if node.file and node.file in graph.sources and node.line and node.end_line:
        lines = graph.sources[node.file].splitlines()
        lo = max(0, int(node.line) - 1)
        hi = min(len(lines), int(node.end_line))
        src_text = "\n".join(lines[lo:hi])
    elif read_disk and node.file and node.line and node.end_line:
        try:
            with open(node.file, "r", encoding="utf-8", errors="replace") as fh:
                lines = fh.read().splitlines()
            lo = max(0, int(node.line) - 1)
            hi = min(len(lines), int(node.end_line))
            src_text = "\n".join(lines[lo:hi])
        except OSError:
            src_text = None
    src_hex = hashlib.sha1(src_text.encode("utf-8", errors="replace")).hexdigest() if src_text is not None else None
    return struct_hex, src_hex


def snapshot_digests(
    graph: Graph, *, read_disk: bool = True, force: bool = False
) -> Dict[str, Tuple[str, Optional[str]]]:
    """Capture and memoize per-symbol digests on ``graph`` before in-place edits."""
    if not force:
        cached = getattr(graph, "_episode_digests", None)
        if isinstance(cached, dict):
            return cached
    comparable = ("function", "endpoint", "class")
    out_edges = _out_edge_map(graph)
    digests = {
        nid: _node_digest(graph, nid, out_edges, read_disk=read_disk)
        for nid, n in graph.nodes.items()
        if n.kind in comparable and n.file
    }
    if not force:
        setattr(graph, "_episode_digests", digests)
    return digests


def _digests_differ(a: Tuple[str, Optional[str]], b: Tuple[str, Optional[str]]) -> bool:
    if a[1] is not None and b[1] is not None:
        return a[1] != b[1] or a[0] != b[0]
    return a[0] != b[0]


def diff_graphs(old_graph: Graph, new_graph: Graph) -> GraphDiff:
    """Compute the ground-truth set of symbol nodes modified between two snapshots."""
    old_digests = snapshot_digests(old_graph, read_disk=not bool(old_graph.sources))
    new_digests = snapshot_digests(new_graph, read_disk=not bool(new_graph.sources), force=True)
    old_ids = set(old_digests)
    new_ids = set(new_digests)

    added = sorted(new_ids - old_ids)
    deleted = sorted(old_ids - new_ids)
    modified = sorted(
        nid for nid in (old_ids & new_ids)
        if _digests_differ(old_digests[nid], new_digests[nid])
    )
    all_ids = modified + added + deleted
    src_changed: List[str] = []
    tst_changed: List[str] = []
    for nid in all_ids:
        node = new_graph.nodes.get(nid) or old_graph.nodes.get(nid)
        if node and is_test_file(node.file or ""):
            tst_changed.append(nid)
        else:
            src_changed.append(nid)
    return GraphDiff(
        modified=modified,
        added=added,
        deleted=deleted,
        source_changed=src_changed,
        test_changed=tst_changed,
    )


def extract_touched_ids(args: Dict[str, Any], payload: Any) -> List[str]:
    """Pull up to 8 symbol node ids referenced by a tool call and its reply."""
    out: List[str] = []
    for key in ("id", "target", "subject"):
        val = args.get(key)
        if isinstance(val, str) and "." in val:
            out.append(val)
    if isinstance(payload, dict):
        for key in ("results", "hits", "map"):
            rows = payload.get(key)
            if isinstance(rows, list):
                for row in rows[:6]:
                    if isinstance(row, dict) and row.get("id"):
                        out.append(str(row["id"]))
    return list(dict.fromkeys(out))[:8]


def _episodes_local_store(graph: Optional[Graph]) -> Optional[Any]:
    """Infer a local SQLite knowledge store from ``graph``'s file paths when running in OSS mode."""
    if graph is None:
        return None
    try:
        from evariste_core.graph.knowledge import local_knowledge_store
        files = [n.file for n in graph.nodes.values() if n.file and Path(n.file).is_file()]
        if not files:
            return None
        common = Path(os.path.commonpath(files))
        root = common if common.is_dir() else common.parent
        # Walk up to repo root if a .git or .evariste folder exists nearby
        for cand in (root, *root.parents[:4]):
            if (cand / ".git").exists() or (cand / ".evariste").exists():
                return local_knowledge_store(cand)
        return local_knowledge_store(root)
    except Exception:
        return None


def start_episode(
    *,
    query: str,
    predicted_nodes: Sequence[str],
    confidence: float,
    motif: str,
    graph: Optional[Graph] = None,
    tenant_id: Optional[str] = None,
    stream: Optional[str] = None,
    snapshot_version: Optional[str] = None,
    store: Optional["Store"] = None,
) -> str:
    """Open a trajectory record when ``recall`` runs."""
    if graph is not None:
        snapshot_digests(graph, read_disk=True)
    preds = [str(x) for x in predicted_nodes if x]
    if store is not None:
        if tenant_id is not None:
            ep = store.episodes.start(
                tenant_id,
                query=query,
                predicted_nodes=preds,
                confidence=confidence,
                motif=motif,
                stream=stream,
                start_snapshot=snapshot_version,
            )
        else:
            ep = store.episodes.start(
                query=query,
                predicted_nodes=preds,
                confidence=confidence,
                motif=motif,
                stream=stream,
                start_snapshot=snapshot_version,
            )
        return ep.id
    tid = tenant_id or "local"
    with _MEM_LOCK:
        from evariste_core.watermark import watermark_token

        prefix = watermark_token(f"{tid}:{stream}:{query}")
        suffix = hashlib.sha1(f"{tid}:{stream}:{time.time_ns()}".encode()).hexdigest()[:8]
        eid = f"{prefix}{suffix}"
        _MEM_EPISODES.append(_MemEpisode(
            id=eid,
            tenant_id=tid,
            stream=stream,
            start_snapshot=snapshot_version,
            query=query,
            predicted_nodes=preds,
            confidence=float(confidence),
            motif=motif,
            tool_calls=[{"tool": "recall", "ids": preds[:12], "ts": int(time.time())}],
        ))
    local_ks = _episodes_local_store(graph)
    if local_ks is not None:
        try:
            local_ks.start_episode(
                episode_id=eid,
                query=query,
                predicted_nodes=preds,
                confidence=float(confidence),
                motif=motif,
                stream=stream,
            )
        except Exception:
            pass
    return eid


def record_tool_step(
    tool_name: str,
    args: Dict[str, Any],
    payload: Any,
    *,
    tenant_id: Optional[str] = None,
    stream: Optional[str] = None,
    store: Optional["Store"] = None,
) -> None:
    """Append one MCP tool step to the active open episode for ``(tenant_id, stream)``."""
    if tool_name == "recall":
        return
    step = {
        "tool": tool_name,
        "ids": extract_touched_ids(args, payload),
        "ts": int(time.time()),
    }
    if store is not None:
        open_ep = (
            store.episodes.latest_open(tenant_id, stream)
            if tenant_id is not None
            else store.episodes.latest_open(stream)
        )
        if open_ep is not None:
            store.episodes.append_call(open_ep.id, step)
        return
    tid = tenant_id or "local"
    with _MEM_LOCK:
        for ep in reversed(_MEM_EPISODES):
            if ep.tenant_id == tid and ep.stream == stream and ep.status == "open":
                if len(ep.tool_calls) < 64:
                    ep.tool_calls.append(step)
                break


def close_open_episode(
    old_graph: Graph,
    new_graph: Graph,
    *,
    tenant_id: Optional[str] = None,
    stream: Optional[str] = None,
    new_version: Optional[str] = None,
    store: Optional["Store"] = None,
) -> Optional[Dict[str, Any]]:
    """Diff snapshots on rescan, compute ground-truth precision/recall, and seal episode."""
    gdiff = diff_graphs(old_graph, new_graph)
    truth = gdiff.source_changed
    if not truth:
        return None
    motif = classify_motif(new_graph, truth, added_ids=gdiff.added)
    truth_set = set(truth)

    if store is not None:
        open_ep = (
            store.episodes.latest_open(tenant_id, stream)
            if tenant_id is not None
            else store.episodes.latest_open(stream)
        )
        if open_ep is None:
            return None
        pred_set = set(open_ep.predicted_nodes or [])
        hits = len(pred_set & truth_set)
        prec = hits / max(1, len(pred_set))
        rec = hits / max(1, len(truth_set))
        closed = store.episodes.close(
            open_ep.id,
            end_snapshot=new_version,
            changed_nodes=truth,
            motif=motif,
            precision=prec,
            recall_rate=rec,
        )
        return closed.to_dict() if closed is not None else None

    tid = tenant_id or "local"
    local_ks = _episodes_local_store(new_graph)
    with _MEM_LOCK:
        for ep in reversed(_MEM_EPISODES):
            if ep.tenant_id == tid and ep.stream == stream and ep.status == "open":
                pred_set = set(ep.predicted_nodes)
                hits = len(pred_set & truth_set)
                ep.changed_nodes = truth
                ep.motif = motif
                ep.precision = hits / max(1, len(pred_set))
                ep.recall_rate = hits / max(1, len(truth_set))
                ep.status = "closed"
                if local_ks is not None:
                    try:
                        local_ks.close_latest_episode(
                            changed_nodes=truth, motif=motif, stream=stream,
                        )
                    except Exception:
                        pass
                return {
                    "id": ep.id,
                    "motif": ep.motif,
                    "changed_nodes": truth,
                    "precision": ep.precision,
                    "recall_rate": ep.recall_rate,
                }
    if local_ks is not None:
        try:
            return local_ks.close_latest_episode(
                changed_nodes=truth, motif=motif, stream=stream,
            )
        except Exception:
            pass
    return None


def learned_episode_prior(
    query: str,
    graph: Graph,
    *,
    tenant_id: Optional[str] = None,
    stream: Optional[str] = None,
    store: Optional["Store"] = None,
) -> Tuple[Dict[str, int], Optional[str]]:
    """Return node score boosts and dominant motif learned from closed ground-truth episodes."""
    q_toks = _tokens(query)
    if not q_toks:
        return {}, None

    rows: List[Tuple[str, List[str], Optional[str]]] = []
    if store is not None:
        closed_eps = (
            store.episodes.list_closed(tenant_id, stream=stream, limit=60)
            if tenant_id is not None
            else store.episodes.list_closed(stream=stream, limit=60)
        )
        for ep in closed_eps:
            if ep.changed_nodes:
                rows.append((ep.query, list(ep.changed_nodes), ep.motif))
    else:
        tid = tenant_id or "local"
        seen_keys: Set[Tuple[str, Tuple[str, ...]]] = set()
        with _MEM_LOCK:
            for ep in reversed(_MEM_EPISODES):
                if ep.tenant_id == tid and ep.status == "closed" and ep.changed_nodes:
                    k = (ep.query, tuple(ep.changed_nodes))
                    seen_keys.add(k)
                    rows.append((ep.query, list(ep.changed_nodes), ep.motif))
        local_ks = _episodes_local_store(graph)
        if local_ks is not None and local_ks.db_path.is_file():
            try:
                for q_str, changed, motif in local_ks.list_closed_episodes(stream=stream, limit=60):
                    k = (q_str, tuple(changed))
                    if k not in seen_keys:
                        seen_keys.add(k)
                        rows.append((q_str, changed, motif))
            except Exception:
                pass

    boosts: Dict[str, float] = {}
    motif_votes: Dict[str, float] = {}
    for past_q, changed, motif in rows:
        p_toks = _tokens(past_q)
        if not p_toks:
            continue
        inter = len(q_toks & p_toks)
        if not inter:
            continue
        sim = inter / math.sqrt(len(q_toks) * len(p_toks)) if (q_toks and p_toks) else 0.0
        if sim < 0.25:
            continue
        if motif:
            motif_votes[motif] = motif_votes.get(motif, 0.0) + sim
        for nid in changed:
            if nid in graph.nodes:
                boosts[nid] = boosts.get(nid, 0.0) + sim * 52.0

    best_motif = max(motif_votes, key=motif_votes.get) if motif_votes else None
    return {nid: min(65, int(round(val))) for nid, val in boosts.items() if val >= 6.0}, best_motif


import math  # noqa: E402
