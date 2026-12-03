"""Search tools: weighted multi-field ``seek`` / ``search_symbols`` and ``get_node``."""

from __future__ import annotations

import math
import os
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    # ``Annotation`` is only used in string-form type hints inside the
    # seek helpers below — guard the import so we don't pay an import
    # cost in production paths that never touch the labelling pipeline.
    from evariste.graph.annotations import Annotation
from evariste.mcp.context import Context, clip
from evariste.mcp.graph_ops import ensure_node, incoming_edges, node_out, outgoing_edges
from evariste.graph.model import current_graph
from evariste.scanner.engine import Node

# The original ``seek`` was a strict substring match against ``id`` /
# ``label``. That worked for "I know roughly what the symbol is called"
# queries (``Helper``, ``validate``) but fell over for *intent* queries
# like ``"htf window length flexibility configurable"`` — five words,
# none of which appear as a literal substring of any single qname.
#
# The agent will keep asking those questions because it's how a human
# would describe the thing they want to find. So we widen the search:
#
#   1. Tokenise both the query and every node's searchable text. Match
#      by per-token containment (any query token appearing in any
#      node-token's prefix counts).
#   2. Mine *every* searchable field on the node — id, label, route,
#      docstring, signature, decorators, pattern tags, parameter names
#      and type annotations — plus the petit-poucet annotations the
#      labelling pass attached (``http_gate``, ``validator``,
#      ``external_io``, agent-written notes, …). Annotations carry
#      *intent*; the original substring search ignored them entirely.
#   3. Score and rank. Hits in the *label* and *annotation labels*
#      count more than hits buried in a docstring's prose so the agent
#      doesn't have to skim 50 noise matches to find the one whose
#      *primary identity* is the thing it asked for.
#
# Backward compat: a single-token query that exactly matches a node id
# substring (the old behaviour) still ranks first, because token
# matching subsumes substring matching for short queries.

# Stopwords — kept tiny and English-only on purpose; we're not building
# a search engine, just trimming the most useless tokens from queries
# like "what is the function that handles auth". Anything more
# elaborate would mean tracking false-positive lists per language.
_SEEK_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "of", "to", "for", "in", "on",
    "is", "are", "be", "this", "that", "it", "with", "by", "as",
})

# Per-field weight when computing a node's score. Hits in a "tag-like"
# field (label, annotation labels, route) outweigh hits in long-form
# text (docstring, signature) so a node whose *named identity* matches
# the query ranks above one where the query just happens to appear in
# a sentence somewhere. Numbers are heuristic; the relative ordering is
# the contract, not the exact values.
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
    """Split ``text`` into normalised search tokens.

    Splitting strategy:

    *   Break on every non-alphanumeric (so punctuation, spaces, dotted
        ids all decompose).
    *   Further break runs of letters at camelCase / PascalCase
        boundaries (``getUserById`` → ``get`` ``user`` ``by`` ``id``)
        and at digit boundaries (``ema200`` → ``ema`` ``200``).
    *   Lowercase, drop tokens shorter than 2 characters and stopwords.

    The same tokenizer is used on the query and on every searchable
    field, so an agent's query token (``configurable``) hits a Python
    parameter named ``configurable_window`` whether or not a substring
    walker would have found it.
    """
    if not text:
        return []
    pieces = re.findall(r"[A-Za-z]+|\d+", text)
    out: List[str] = []
    for p in pieces:
        # Split CamelCase: ``getUserId`` → ``get``, ``User``, ``Id``.
        # The regex emits one match per word: a leading uppercase run
        # ("HTTP") OR a capital + lowercase ("User") OR a lowercase run
        # ("get"). Lowercased after.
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


def _token_in_field(tok: str, fset: frozenset, fpref: frozenset, ftuple: Tuple[str, ...]) -> bool:
    if tok in fset:
        return True
    if len(tok) < 3 or tok[:3] not in fpref:
        return False
    return any(ft.startswith(tok) for ft in ftuple)


def collect_edge_annotations(
    source_id: str, target_id: str, edge_kind: str,
) -> List[Dict[str, Any]]:
    """Best-effort lookup of edge annotations for one directed edge,
    returning JSON-ready dicts (``to_dict()`` already drops empty
    ``notes``). Returns ``[]`` when no index is bound or no
    annotations exist for the edge.

    Called from the per-site builders in ``trace`` / ``callers`` /
    ``callees`` so an un-annotated graph pays effectively nothing
    (one dict lookup + one empty-list return), while an annotated
    edge gets its memory surfaced inline next to the call site.
    """
    try:
        from evariste.scanner.engine import current_edge_annotations
        anns = current_edge_annotations().get(
            (source_id, target_id, edge_kind), [],
        )
        return [a.to_dict() for a in anns]
    except Exception:                                                       # pragma: no cover
        return []


# Tiebreaker for kinds — used when two nodes score equally. We prefer
# *concrete* surfaces: an endpoint (the agent can hit it) ranks above
# a class (an agent might rename it) ranks above a free function ranks
# above a module ranks above a global. Order is reversed sort-friendly
# (lower number = higher priority).
_SEEK_KIND_PRIORITY = {
    "endpoint": 0,
    "class":    1,
    "function": 2,
    "module":   3,
    "global":   4,
}


def tool_search_symbols(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Fuzzy multi-token search over every searchable field on a node,
    including petit-poucet annotations.

    Behaviour:

    * Single-word queries (``"validate"``, ``"Helper"``) keep the
      old substring feel — ``"validate"`` still finds ``toy.mod.validate``
      because the prefix rule in :func:`_seek_score_field` matches
      ``validate`` ≤ any token that *equals* it.
    * Multi-word intent queries (``"http window length configurable"``)
      now produce useful results: every node where ≥ 1 of those words
      appears in a searchable field shows up, ranked by how many of
      the query's words landed where (more specific weights for
      label/route/annotations than for prose).

    Returned shape extends the old payload with ``score`` per result
    and a ``tokens`` field on the response, so an agent that wants to
    debug "why didn't my query match" can inspect what was actually
    searched for.
    """
    raw_query = (args.get("query") or args.get("request") or args.get("q") or "").strip()
    if not raw_query:
        raise ValueError("query is required and must be non-empty")
    kind_filter = args.get("kind")
    limit = clip(args.get("limit"), default=20)

    query_tokens = _seek_tokenize(raw_query)
    # Degenerate path: query was just punctuation / a single stopword.
    # Fall back to the literal lowercased query as a single token so
    # the user still gets *something* — better than a cryptic empty
    # result for a typo. The token still flows through the same scorer.
    if not query_tokens:
        query_tokens = [raw_query.lower()]

    try:
        from evariste.scanner.engine import current_annotations as _ann
        ann_map = _ann()
    except Exception:
        ann_map = {}

    # Single-pass match collection: avoids 900k+ repeated set(field_tokens)
    # allocations across the IDF and scoring loops.
    use_idf = bool(args.get("idf"))
    df_counts: Dict[str, int] = {t: 0 for t in query_tokens}
    total_candidates = 0
    matched_nodes: List[Tuple["Node", List[Tuple[int, str]]]] = []

    for n in current_graph().nodes.values():
        if kind_filter and n.kind != kind_filter:
            continue
        fields = _static_node_fields(n, ann_map.get(n.id))
        if not fields:
            continue
        total_candidates += 1
        hits_for_node: List[Tuple[int, str]] = []
        seen_toks: set = set()
        for fname, (fset, fpref, ftuple) in fields.items():
            w = _SEEK_FIELD_WEIGHT.get(fname, 0)
            if not w:
                continue
            for tok in query_tokens:
                if _token_in_field(tok, fset, fpref, ftuple):
                    hits_for_node.append((w, tok))
                    if use_idf and tok not in seen_toks:
                        seen_toks.add(tok)
                        df_counts[tok] += 1
        if hits_for_node:
            matched_nodes.append((n, hits_for_node))

    weight: Dict[str, float] = {
        tok: (math.log((total_candidates + 1) / (df_counts[tok] + 1)) if use_idf and total_candidates else 1.0)
        for tok in query_tokens
    }

    scored: List[Tuple[int, int, str, "Node"]] = []
    for n, hits_for_node in matched_nodes:
        score = sum(w * weight[tok] for w, tok in hits_for_node)
        rounded = int(round(score))
        if rounded > 0:
            scored.append((-rounded, _SEEK_KIND_PRIORITY.get(n.kind, 99), n.id, n))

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
    from evariste.mcp.format import rel_path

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
    from evariste.graph.annotations import is_test_file
    from evariste.scanner.extras import tests_reaching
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
    # Petit poucet: surface any auto-derived labels for this node
    # (e.g. ``http_gate``, ``validator``, ``external_io``). Empty
    # list omitted entirely so a node with no annotations doesn't
    # carry a useless ``"annotations": []`` field in its JSON.
    try:
        from evariste.scanner.engine import current_annotations as _ann
        anns = _ann().get(node.id, [])
    except Exception:   # pragma: no cover — degenerate install
        anns = []
    if anns:
        out["annotations"] = [a.to_dict() for a in anns]
    return out
