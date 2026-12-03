"""How hard each place on a change map is, computed from the graph alone.

The change map (:func:`evariste.agent.recall.change_map`) says *where* a
request lands. This module says *how hard* each place is and what else
breaks if it changes, with no model call: span, callers, whether it is
a contract between apps, whether a test reaches it. The score picks the
model for the turn, so the choice itself costs no tokens.

Tiers:

* ``small``  — a leaf with few callers and a test: a cheap model writes it.
* ``medium`` — several callers, or untested: cheap model, smart verify.
* ``hard``   — a route, schema or fetch other apps read, or a hub: the
  model the user picked.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

from evariste.graph.annotations import is_test_file
from evariste.graph.model import Graph

TIERS = ("small", "medium", "hard")
SMALL_MAX = 35
MEDIUM_MAX = 65
# Roles whose shape another app or a test reads: a change there is a contract change.
CONTRACT_ROLES = ("route", "schema", "model", "fetch", "type")
_MAX_BREAKS = 4


def _tier(score: int) -> str:
    return "small" if score < SMALL_MAX else "medium" if score < MEDIUM_MAX else "hard"


def edge_index(graph: Graph):
    """(callers by callee, fetchers by route) from the graph's edges."""
    in_calls: Dict[str, List[str]] = {}
    in_http: Dict[str, List[str]] = {}
    for edge in graph.edges:
        if edge.kind == "call":
            in_calls.setdefault(edge.target, []).append(edge.source)
        elif edge.kind == "calls_http":
            in_http.setdefault(edge.target, []).append(edge.source)
    return in_calls, in_http


def score_place(graph: Graph, node_id: str, role: str, *,
                in_calls: Dict[str, List[str]], in_http: Dict[str, List[str]],
                tested: bool) -> Dict[str, Any]:
    """Score one place 0–100 and say why."""
    node = graph.nodes.get(node_id)
    span = 1
    if node is not None and node.line is not None and node.end_line:
        span = max(1, node.end_line - node.line + 1)
    callers = [c for c in in_calls.get(node_id, ()) if not _is_test(graph, c)]
    fetchers = in_http.get(node_id, [])
    contract = role.startswith(CONTRACT_ROLES) or bool(fetchers)
    score = min(30, span // 3) + min(30, len(callers) * 4) + min(10, len(fetchers) * 5)
    reasons = [f"{span} lines"]
    if callers:
        reasons.append(f"{len(callers)} callers")
    if contract:
        score += 25
        reasons.append("contract other code reads")
    if not tested:
        score += 10
        reasons.append("no test reaches it")
    score = min(100, score)
    return {"score": score, "tier": _tier(score), "reasons": reasons}


def _is_test(graph: Graph, node_id: str) -> bool:
    node = graph.nodes.get(node_id)
    return node is not None and is_test_file(node.file or "")


def _tests_reaching(graph: Graph, node_id: str, in_calls: Dict[str, List[str]],
                    in_http: Dict[str, List[str]], depth: int = 3, limit: int = 3) -> List[str]:
    """Test functions that call ``node_id`` or hit its route within ``depth`` hops."""
    seen, frontier, found = {node_id}, [node_id], []
    for _ in range(depth):
        nxt = []
        for cur in frontier:
            for src in list(in_calls.get(cur, ())) + list(in_http.get(cur, ())):
                if src in seen:
                    continue
                seen.add(src)
                node = graph.nodes.get(src)
                if node is None:
                    continue
                if is_test_file(node.file or ""):
                    if node.label.startswith("test"):
                        found.append(src)
                        if len(found) >= limit:
                            return found
                    continue
                nxt.append(src)
        frontier = nxt
    return found


def blast_radius(graph: Graph, node_id: str, on_map: set, *,
                 in_calls: Dict[str, List[str]], in_http: Dict[str, List[str]]) -> List[str]:
    """Code outside the map that calls or fetches ``node_id``: what a change can break."""
    out: List[str] = []
    for src in list(in_http.get(node_id, ())) + list(in_calls.get(node_id, ())):
        if src in on_map or src in out or _is_test(graph, src) or src not in graph.nodes:
            continue
        out.append(src)
        if len(out) >= _MAX_BREAKS:
            break
    return out


def plan_change(graph: Graph, steps: Sequence[Dict[str, Any]],
                tests_by_id: Optional[Dict[str, List[str]]] = None) -> Dict[str, Any]:
    """Score every place on the map; the turn's tier is its hardest place.

    Many small places still add up: more than six edits is at least medium.
    """
    in_calls, in_http = edge_index(graph)
    on_map = {s["id"] for s in steps if s.get("id")}
    places: List[Dict[str, Any]] = []
    for step in steps:
        nid = step.get("id")
        if not nid or nid not in graph.nodes or step.get("role") == "same router":
            continue
        tests = (tests_by_id or {}).get(nid)
        if tests is None:
            tests = _tests_reaching(graph, nid, in_calls, in_http)
        place = {"id": nid, "role": step["role"], "tests": tests[:3],
                 **score_place(graph, nid, step["role"], in_calls=in_calls,
                               in_http=in_http, tested=bool(tests))}
        place["breaks"] = blast_radius(graph, nid, on_map, in_calls=in_calls, in_http=in_http)
        places.append(place)
    top = max((p["score"] for p in places), default=0)
    tier = _tier(top)
    if len(places) > 6 and tier == "small":
        tier = "medium"
    return {"score": top, "tier": tier, "places": places}


# A cheap model per provider, for small and medium turns. The model the
# user picked stays on hard turns. ``EVARISTE_CHEAP_MODELS`` overrides:
# ``{"anthropic": "claude-haiku-5-5", "cursor": "composer-2.5-fast"}``.
CHEAP_MODELS: Dict[str, str] = {"anthropic": "claude-haiku-5-5"}
# Medium turns edit real code; a provider listed here gets its middle model
# for them instead of the cheap one.
MID_MODELS: Dict[str, str] = {"anthropic": "claude-sonnet-5-5"}
# Without a configured cheap Cursor model, the first available id that
# reads as a fast/small one.
_CHEAP_HINT = re.compile(r"composer|haiku|mini|flash|fast|lite", re.I)


def cheap_model(provider: str, available: Iterable[str] = ()) -> Optional[str]:
    table = dict(CHEAP_MODELS)
    raw = os.environ.get("EVARISTE_CHEAP_MODELS")
    if raw:
        try:
            table.update({str(k): str(v) for k, v in json.loads(raw).items()})
        except (ValueError, AttributeError):
            pass
    if provider in table:
        return table[provider]
    return next((m for m in available if _CHEAP_HINT.search(m)), None)


def pick_model(provider: str, chosen: str, tier: str,
               available: Iterable[str] = (), *,
               confidence: Optional[float] = None) -> Dict[str, Any]:
    """The model for this turn and why. Hard or low-confidence turns keep ``chosen``."""
    if tier == "hard" or (confidence is not None and confidence < 0.55):
        return {"model": chosen, "tier": tier, "routed": False}
    low = cheap_model(provider, available)
    cheap = (MID_MODELS.get(provider) if tier == "medium" else None) or low
    if not cheap or chosen in (cheap, low):
        return {"model": chosen, "tier": tier, "routed": False}
    return {"model": cheap, "tier": tier, "routed": True}


def landed_checks(graph: Graph, node_ids: Sequence[str]) -> List[str]:
    """Front-to-back checks on what a turn touched, from the graph: a route
    nothing fetches, a fetch that reaches no route. Local, no tokens."""
    _in_calls, in_http = edge_index(graph)
    hits_route = {src for fetchers in in_http.values() for src in fetchers}
    out: List[str] = []
    for nid in node_ids:
        node = graph.nodes.get(nid)
        if node is None or is_test_file(node.file or ""):
            continue
        if node.kind == "endpoint" and node.route and not in_http.get(nid):
            out.append(f"{node.route} ({nid}): no frontend fetch reaches it")
        own = [str(c.get("url") or "") for c in getattr(node, "http_calls", None) or []
               if isinstance(c, dict) and str(c.get("url") or "").startswith("/")]
        if own and nid not in hits_route:
            out.append(f"{node.label} fetches {', '.join(own[:2])} but no route matches")
    return out
