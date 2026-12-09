"""Search tools: weighted multi-field ``seek`` / ``search_symbols`` and ``get_node``."""

from __future__ import annotations

import math
import os
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    # ``Annotation`` is only used in string-form type hints inside the seek helpers below — guard the import so.
    from evariste_core.graph.annotations import Annotation
from evariste_core.mcp.context import Context, clip
from evariste_core.mcp.graph_ops import ensure_node, incoming_edges, node_out, outgoing_edges
from evariste_core.graph.model import current_graph
from evariste_core.scanner.engine import Node

# The original ``seek`` was a strict substring match against ``id`` / ``label``.

# Stopwords — kept tiny and English-only on purpose; we're not building a search engine, just trimming the.
_SEEK_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "of", "to", "for", "in", "on",
    "is", "are", "be", "this", "that", "it", "with", "by", "as",
})

# Per-field weight when computing a node's score.
_SEEK_W_LABEL  = 5      # node.label match (the user-facing name)
_SEEK_W_ANNOT  = 4      # petit-poucet annotation label
_SEEK_W_ID     = 3      # any segment of the dotted id
_SEEK_W_ROUTE  = 3      # endpoint route string
_SEEK_W_DECOR  = 3      # decorator names ("@app.get", "@dataclass")
_SEEK_W_SIG    = 2      # function signature / class bases
_SEEK_W_PARAM  = 2      # parameter names + type annotations
_SEEK_W_DOC    = 1      # docstring
_SEEK_W_NOTE   = 1      # annotation notes (free-form prose)
_SEEK_FIELD_WEIGHT = {
    "label": _SEEK_W_LABEL, "annot_label": _SEEK_W_ANNOT, "id": _SEEK_W_ID,
    "route": _SEEK_W_ROUTE, "decorators": _SEEK_W_DECOR, "signature": _SEEK_W_SIG,
    "params": _SEEK_W_PARAM, "doc": _SEEK_W_DOC, "annot_note": _SEEK_W_NOTE,
}


def _seek_tokenize(text: str) -> List[str]:
    """Split ``text`` into normalised search tokens."""
    if not text:
        return []
    pieces = re.findall(r"[A-Za-z]+|\d+", text)
    out: List[str] = []
    for p in pieces:
        # Split CamelCase: ``getUserId`` → ``get``, ``User``, ``Id``.
        for w in re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", p):
            wl = w.lower()
            if len(wl) < 2:
                continue
            if wl in _SEEK_STOPWORDS:
                continue
            out.append(wl)
    return out


def _pack_tokens(toks: List[str]) -> Tuple[frozenset, frozenset, Tuple[str, ...]]:
    return (
        frozenset(toks),
        frozenset(ft[:3] for ft in toks if len(ft) >= 3),
        tuple(toks),
    )


def _static_node_fields(
    node: "Node",
    anns: Optional[List["Annotation"]] = None,
) -> Dict[str, Tuple[frozenset, frozenset, Tuple[str, ...]]]:
    """Cached ``field → (token_set, prefix3_set, token_tuple)`` for the node and its annotations."""
    ann_sig = (len(anns), anns[-1].label, anns[-1].notes) if anns else None
    key = (node.id, node.label, node.route, node.signature, node.docstring, ann_sig)
    cached = getattr(node, "_seek_static", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    raw: Dict[str, List[str]] = {}
    if node.label:
        raw["label"] = _seek_tokenize(node.label)
    if node.id:
        raw["id"] = _seek_tokenize(node.id)
    if node.route:
        raw["route"] = _seek_tokenize(node.route)
    if node.decorators:
        raw["decorators"] = _seek_tokenize(" ".join(node.decorators))
    if node.signature:
        raw["signature"] = _seek_tokenize(node.signature)
    if node.params:
        param_text_parts: List[str] = []
        for pname, pinfo in node.params.items():
            param_text_parts.append(pname)
            if isinstance(pinfo, dict):
                ann = pinfo.get("annotation")
                if ann:
                    param_text_parts.append(str(ann))
        raw["params"] = _seek_tokenize(" ".join(param_text_parts))
    if node.docstring:
        raw["doc"] = _seek_tokenize(node.docstring)
    if anns:
        lbl_toks = _seek_tokenize(" ".join(a.label for a in anns if a.label))
        if lbl_toks:
            raw["annot_label"] = lbl_toks
        note_toks = _seek_tokenize(" ".join(a.notes for a in anns if a.notes))
        if note_toks:
            raw["annot_note"] = note_toks
    packed = {k: _pack_tokens(v) for k, v in raw.items() if v}
    try:
        node._seek_static = (key, packed)  # type: ignore[attr-defined]
    except AttributeError:
        pass
    return packed


def collect_edge_annotations(
    source_id: str, target_id: str, edge_kind: str,
) -> List[Dict[str, Any]]:
    """Best-effort lookup of edge annotations for one directed edge, returning JSON-ready dicts (``to_dict()`` already."""
    try:
        from evariste_core.scanner.engine import current_edge_annotations
        anns = current_edge_annotations().get(
            (source_id, target_id, edge_kind), [],
        )
        return [a.to_dict() for a in anns]
    except Exception:                                                       # pragma: no cover
        return []


# Tiebreaker for kinds — used when two nodes score equally.
_SEEK_KIND_PRIORITY = {
    "endpoint": 0,
    "class":    1,
    "function": 2,
    "module":   3,
    "global":   4,
}


_FIELD_INDEX = {fname: idx for idx, fname in enumerate(_SEEK_FIELD_WEIGHT)}


def _ann_fingerprint(ann_map: Dict[str, List["Annotation"]]) -> tuple:
    """Cheap fingerprint of the active annotation map for index invalidation."""
    if not ann_map:
        return (0, 0, "")
    total = 0
    last_key = ""
    last_label = ""
    for k, rows in ann_map.items():
        if rows:
            total += len(rows)
            last_key = k
            last_label = rows[-1].label
    return (len(ann_map), total, last_key, last_label)


def _get_search_index(graph: Any, ann_map: Dict[str, List["Annotation"]]) -> Dict[str, Any]:
    """Build or reuse a per-Graph inverted index for ``tool_search_symbols``."""
    sig = (
        getattr(graph, "_mutation_version", 0),
        len(graph.nodes),
        _ann_fingerprint(ann_map),
    )
    cached = getattr(graph, "_search_index_cache", None)
    if cached is not None and cached[0] == sig:
        return cached[1]

    postings: Dict[str, List[Tuple[str, int, int]]] = {}
    prefix3_sets: Dict[str, set] = {}
    total_all = 0
    total_by_kind: Dict[str, int] = {}

    for n in graph.nodes.values():
        fields = _static_node_fields(n, ann_map.get(n.id))
        if not fields:
            continue
        total_all += 1
        total_by_kind[n.kind] = total_by_kind.get(n.kind, 0) + 1
        nid = n.id
        for fname, (fset, _fpref, _ftuple) in fields.items():
            w = _SEEK_FIELD_WEIGHT.get(fname, 0)
            if not w:
                continue
            fidx = _FIELD_INDEX[fname]
            for tok in fset:
                postings.setdefault(tok, []).append((nid, fidx, w))
                if len(tok) >= 3:
                    prefix3_sets.setdefault(tok[:3], set()).add(tok)

    index = {
        "postings": postings,
        "prefix3": {p: tuple(sorted(toks)) for p, toks in prefix3_sets.items()},
        "total_all": total_all,
        "total_by_kind": total_by_kind,
    }
    try:
        graph._search_index_cache = (sig, index)
    except AttributeError:
        pass
    return index


def tool_search_symbols(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Fuzzy multi-token search over every searchable field on a node, including petit-poucet annotations."""
    raw_query = (args.get("query") or args.get("request") or args.get("q") or "").strip()
    if not raw_query:
        raise ValueError("query is required and must be non-empty")
    kind_filter = args.get("kind")
    limit = clip(args.get("limit"), default=20)

    query_tokens = _seek_tokenize(raw_query)
    if not query_tokens:
        query_tokens = [raw_query.lower()]

    try:
        from evariste_core.scanner.engine import current_annotations as _ann
        ann_map = _ann()
    except Exception:
        ann_map = {}

    graph = current_graph()
    idx = _get_search_index(graph, ann_map)
    postings: Dict[str, List[Tuple[str, int, int]]] = idx["postings"]
    prefix3: Dict[str, Tuple[str, ...]] = idx["prefix3"]
    total_candidates = (
        idx["total_by_kind"].get(kind_filter, 0)
        if kind_filter else idx["total_all"]
    )

    use_idf = bool(args.get("idf"))
    df_counts: Dict[str, int] = {t: 0 for t in query_tokens}
    node_hits: Dict[str, List[Tuple[int, str]]] = {}

    # Deduplicate work per unique query token while preserving multiplicity
    # if a user repeats a token in the query.
    unique_toks = list(dict.fromkeys(query_tokens))
    tok_counts: Dict[str, int] = {}
    for t in query_tokens:
        tok_counts[t] = tok_counts.get(t, 0) + 1

    nodes_map = graph.nodes
    for tok in unique_toks:
        matched_vocab: List[str] = []
        if len(tok) >= 3:
            for vt in prefix3.get(tok[:3], ()):
                if vt.startswith(tok):
                    matched_vocab.append(vt)
            # In case tok itself is <3 chars? No, len >= 3, covered above.
        elif tok in postings:
            matched_vocab.append(tok)

        if not matched_vocab:
            continue

        seen_nf: set = set()
        seen_nodes: set = set()
        mult = tok_counts[tok]
        for vt in matched_vocab:
            for nid, fidx, w in postings.get(vt, ()):
                node = nodes_map.get(nid)
                if node is None:
                    continue
                if kind_filter and node.kind != kind_filter:
                    continue
                nf_key = (nid, fidx)
                if nf_key in seen_nf:
                    continue
                seen_nf.add(nf_key)
                hits_list = node_hits.setdefault(nid, [])
                for _ in range(mult):
                    hits_list.append((w, tok))
                if use_idf and nid not in seen_nodes:
                    seen_nodes.add(nid)
        if use_idf:
            df_counts[tok] = len(seen_nodes)

    weight: Dict[str, float] = {
        tok: (math.log((total_candidates + 1) / (df_counts[tok] + 1)) if use_idf and total_candidates else 1.0)
        for tok in unique_toks
    }

    scored: List[Tuple[int, int, str, "Node"]] = []
    for nid, hits_for_node in node_hits.items():
        node = nodes_map[nid]
        score = sum(w * weight[tok] for w, tok in hits_for_node)
        rounded = int(round(score))
        if rounded > 0:
            scored.append((-rounded, _SEEK_KIND_PRIORITY.get(node.kind, 99), nid, node))

    scored.sort()
    hits: List[Dict[str, Any]] = []
    for neg_score, _kpri, _nid, node in scored[:limit]:
        out = node_out(node)
        out["score"] = -neg_score
        hits.append(out)
    return {
        "query": raw_query,
        "tokens": query_tokens,
        "count": len(hits),
        "results": hits,
    }


def tool_seek(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """``seek`` as agents see it: 8 rows, one repo-relative place each."""
    from evariste_core.mcp.format import rel_path

    query = dict(args)
    query.setdefault("limit", 8)
    payload = tool_search_symbols(query, ctx)
    graph = current_graph()
    rows = []
    for row in payload.get("results") or []:
        path = rel_path(row.get("file"), graph)
        node = graph.nodes.get(row["id"])
        line = row.get("line")
        end_line = getattr(node, "end_line", None) if node is not None else None
        if line is not None and end_line and end_line > line:
            at = f"{path}:{line}-{end_line}"
        elif line is not None:
            at = f"{path}:{line}"
        else:
            at = path
        out = {"id": row["id"], "kind": row["kind"], "score": row.get("score"), "at": at}
        if row.get("route"):
            out["route"] = row["route"]
        rows.append(out)
    return {"query": payload["query"], "tokens": payload.get("tokens"),
            "count": len(rows), "results": rows}


def tool_get_node(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    node = ensure_node(args["id"])
    out = node_out(node)
    in_calls = incoming_edges(node.id, kinds=("call",))
    out_calls = outgoing_edges(node.id, kinds=("call",))
    out["callers_count"] = len(in_calls)
    out["callees_count"] = len(out_calls)
    if in_calls:
        out["callers"] = [e.source for e in in_calls[:10]]
    if out_calls:
        out["callees"] = [e.target for e in out_calls[:10]]
    out["reads_count"] = len(outgoing_edges(node.id, kinds=("reads",)))
    out["writes_count"] = len(outgoing_edges(node.id, kinds=("writes",)))
    http_out = outgoing_edges(node.id, kinds=("calls_http",))
    http_in = incoming_edges(node.id, kinds=("calls_http",))
    from evariste_core.graph.annotations import is_test_file
    from evariste_core.scanner.extras import tests_reaching
    http_in = [e for e in http_in
               if not is_test_file(getattr(current_graph().nodes.get(e.source), "file", None))]
    if node.annotation == "sql_table":
        users = incoming_edges(node.id, kinds=("reads", "writes"))
        out["sql_table"] = {
            "writers": [{"id": e.source, "lines": list(e.call_lines)}
                        for e in users if e.kind == "writes"],
            "readers": [{"id": e.source, "lines": list(e.call_lines)}
                        for e in users if e.kind == "reads"],
        }
    elif node.annotation in ("style_token", "css_class"):
        out["value"] = node.signature
    if node.kind in ("function", "endpoint", "class"):
        tests = tests_reaching(current_graph(), node.id)
        if tests:
            out["tests"] = tests
    if http_out:
        out["http_hits"] = [
            {"id": e.target, "call_lines": list(e.call_lines)}
            for e in http_out
        ]
    if http_in:
        out["http_callers"] = [
            {"id": e.source, "call_lines": list(e.call_lines)}
            for e in http_in
        ]
    if node.http_calls:
        out["http_calls"] = list(node.http_calls)
    # Petit poucet: surface any auto-derived labels for this node (e.g. ``http_gate``, ``validator``.
    try:
        from evariste_core.scanner.engine import current_annotations as _ann
        anns = _ann().get(node.id, [])
    except Exception:   # pragma: no cover — degenerate install
        anns = []
    if anns:
        out["annotations"] = [a.to_dict() for a in anns]
    return out
