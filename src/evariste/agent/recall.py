"""Procedural loop on the code graph — not a second memory product.

Memorable records how an agent stumbled, then embeds the prompt.
Évariste already has the program as a typed graph. This module is
the missing *loop* around that graph:

* :func:`recall` — ``seek`` plus a boost for ``verified`` stamps, so
  a Cursor hook can inject a compact card before the agent plans.
  No WebSocket, no embedding Worker. The hook shells out to
  ``evariste recall --hook``.
* :func:`stamp_verified` — after a green ask (or ``evariste stamp``),
  write ``verified`` annotations on the nodes that changed. Notes
  hold the prompt / verify command. Persistence is the caller's job
  (SQLite on ask, ``.evariste/memory.json`` locally).
* :func:`install_loop` — one command writes MCP (existing), a
  ``beforeSubmitPrompt`` hook, ``AGENTS.md``, ``CLAUDE.md``, and
  repo-root ``.mcp.json`` (Claude Code). The GPS paragraph is
  :mod:`evariste.agent.gps` — one text, every surface.
* :func:`grep_walk_cost` / :func:`graph_walk_cost` — scripted eval:
  file reads vs one seek, same fixture, numbers you can publish.

Consent: local stamps default **on**. ``evariste disable`` is the
opt-out. A dashboard ask is explicit user action and always stamps.
The Cursor hook also stamps recalled ids when the prompt names a
test command, so memory fills without a separate ``enable`` ritual.

There is no procedure store, no Cloudflare extract, no second graph.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from evariste.graph.annotations import Annotation, index_by_node
from evariste.agent.gps import (
    GPS_CARD_LEAD,
    GPS_CARD_STOP,
    GPS_MARK_BEGIN,
    GPS_MARK_END,
    gps_markdown,
)
from evariste.graph.model import Graph, reset_active_graph, set_active_graph
from evariste.scanner.cache import scan_cached
from evariste.scanner.engine import reset_active_annotations, set_active_annotations


VERIFIED_LABEL = "verified"
VERIFIED_BOOST = 50
NOTES_CAP = 1024
MEMORY_REL = Path(".evariste") / "memory.json"
_AGENTS_BEGIN = GPS_MARK_BEGIN
_AGENTS_END = GPS_MARK_END
_HOOK_MARKER = "evariste recall --hook"
# Prompt names a verify command → hook may stamp recalled ids.
_TEST_CMD = re.compile(
    r"\b(pytest|npm test|pnpm test|yarn test|cargo test|go test|make test)\b",
    re.IGNORECASE,
)


def memory_write_enabled() -> bool:
    """True unless the user ran ``evariste disable``. Default is on."""
    from evariste.core import config as cfg_mod

    return bool(cfg_mod.load().memory_write)


def set_memory_write(enabled: bool) -> None:
    """Persist the consent bit. Scan / recall stay available either way."""
    from evariste.core import config as cfg_mod

    cfg = cfg_mod.load()
    cfg.memory_write = bool(enabled)
    cfg_mod.save(cfg)


def stamp_verified(
    node_ids: Sequence[str],
    *,
    notes: str = "",
    graph: Optional[Graph] = None,
) -> List[Annotation]:
    """Build ``verified`` annotations for ids that exist (if a graph is given).

    Does not write disk or SQLite — the ask route and the CLI stamp
    command each persist through their own store. Duplicate ids collapse.
    Empty / unknown ids are skipped so a stale ``touched[]`` cannot
    insert dangling rows.
    """
    text = (notes or "").strip()
    if len(text) > NOTES_CAP:
        text = text[:NOTES_CAP]
    known = set(graph.nodes) if graph is not None else None
    seen: set[str] = set()
    out: List[Annotation] = []
    for raw in node_ids:
        nid = str(raw or "").strip()
        if not nid or nid in seen:
            continue
        if known is not None and nid not in known:
            continue
        seen.add(nid)
        out.append(Annotation(
            node_id=nid,
            label=VERIFIED_LABEL,
            confidence=1.0,
            source="agent",
            notes=text or None,
        ))
    return out


def load_local_stamps(repo: Union[str, Path]) -> List[Annotation]:
    """Read ``.evariste/memory.json`` from ``repo``. Missing file → []."""
    path = Path(repo) / MEMORY_REL
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    rows = raw.get("stamps") if isinstance(raw, dict) else None
    if not isinstance(rows, list):
        return []
    out: List[Annotation] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        nid = str(row.get("node_id") or "").strip()
        label = str(row.get("label") or VERIFIED_LABEL).strip()
        if not nid:
            continue
        notes = row.get("notes")
        out.append(Annotation(
            node_id=nid,
            label=label,
            confidence=float(row.get("confidence") or 1.0),
            source="agent",
            notes=str(notes) if notes else None,
        ))
    return out


def save_local_stamps(
    repo: Union[str, Path],
    annotations: Iterable[Annotation],
) -> Path:
    """Merge ``annotations`` into the repo-local stamp file (upsert by node+label)."""
    path = Path(repo) / MEMORY_REL
    existing = {
        (a.node_id, a.label): a for a in load_local_stamps(repo)
    }
    for ann in annotations:
        existing[(ann.node_id, ann.label)] = ann
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stamps": [
            {
                "node_id": a.node_id,
                "label": a.label,
                "confidence": a.confidence,
                "notes": a.notes,
            }
            for a in sorted(existing.values(), key=lambda a: (a.node_id, a.label))
        ]
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def recall(
    query: str,
    *,
    root: Optional[Union[str, Path]] = None,
    graph: Optional[Graph] = None,
    stamps: Optional[Sequence[Annotation]] = None,
    limit: int = 24,
    hypergraph: Optional[Any] = None,
    tenant_id: Optional[str] = None,
    stream: Optional[str] = None,
    snapshot_version: Optional[str] = None,
    store: Optional[Any] = None,
    record_episode: bool = False,
) -> Dict[str, Any]:
    """Seek the graph, then float ``verified`` hits to the top.

    ``root`` is scanned with :func:`scan_cached` when ``graph`` is omitted
    so a Cursor hook does not open a hosted WebSocket inside a 5–8 s
    timeout. Local stamps from ``.evariste/memory.json`` merge into the
    annotation index seek already reads.
    """
    from evariste.core.telemetry import span
    from evariste.mcp.context import Context
    from evariste.mcp.tools.search import tool_search_symbols

    q = (query or "").strip()
    if not q:
        return {"query": "", "tokens": [], "count": 0, "hits": [], "verified": 0}

    from evariste.graph.knowledge import (
        get_cached_knowledge_graph,
        local_knowledge_store,
    )

    repo = Path(root) if root is not None else Path.cwd()
    g = graph if graph is not None else scan_cached([repo])
    g_root = _graph_root(g)
    repo_names = sorted({r for r in (_repo_of(g, nid, g_root) for nid in g.nodes) if r})
    search_text, platforms = _split_platforms(q) if len(repo_names) > 1 else (q, set())
    search_text = _singular(search_text)
    extra = list(stamps) if stamps is not None else load_local_stamps(repo)
    local_ks = local_knowledge_store(repo) if (store is None and stamps is None) else None
    if local_ks is not None and local_ks.db_path.is_file():
        try:
            extra.extend(local_ks.list_annotations())
        except Exception:
            pass
    # Keep detector / MCP bookmarks (http_gate, …) and overlay stamps.
    # Replacing the index would wipe the map the GPS is supposed to use.
    from evariste.scanner.engine import current_annotations
    combined: List[Annotation] = []
    for rows in current_annotations().values():
        combined.extend(rows)
    combined.extend(extra)
    index = index_by_node(combined)

    with span("evariste.recall", "recall", query=q[:120], limit=limit):
        g_tok = set_active_graph(g)
        a_tok = set_active_annotations(index)
        try:
            with span("evariste.recall", "tool_search_symbols"):
                payload = tool_search_symbols(
                    {"query": search_text, "limit": max(limit * 4, 16), "idf": True},
                    Context(),
                )
        finally:
            reset_active_annotations(a_tok)
            reset_active_graph(g_tok)

        hits: List[Dict[str, Any]] = []
        verified_ids = {
            a.node_id for a in combined if a.label == VERIFIED_LABEL
        }
        notes_by_id = {
            a.node_id: a.notes for a in combined
            if a.label == VERIFIED_LABEL and a.notes
        }
        from evariste.graph.annotations import is_test_file
        # Test names repeat the words of the code they test, so they crowd
        # out the source. Keep them unless the question is about tests.
        wants_tests = bool(re.search(r"\b(test|tests|fixture|fixtures|pytest|spec)\b", q, re.I))
        for row in payload.get("results") or []:
            item = dict(row)
            nid = str(item.get("id") or "")
            score = int(item.get("score") or 0)
            if is_test_file(str(item.get("file") or "")):
                score = score * 3 // 2 if wants_tests else score // 2
            if nid in verified_ids:
                score += VERIFIED_BOOST
                item["verified"] = True
                if nid in notes_by_id:
                    item["verify"] = notes_by_id[nid]
            else:
                item["verified"] = False
            item["score"] = score
            hits.append(item)
        notes = {a.node_id: a.notes for a in combined
                 if a.notes and a.source != "detector" and a.label != VERIFIED_LABEL}
        with span("evariste.recall", "_text_hits"):
            text = _text_hits(g, q, notes, with_tests=wants_tests)
        by_id = {str(h.get("id")): h for h in hits}
        for nid, row in text.items():
            item = by_id.get(nid)
            if item is None:
                node = g.nodes[nid]
                item = {"id": nid, "kind": node.kind, "label": node.label, "file": node.file,
                        "line": node.line, "score": 0, "verified": nid in verified_ids}
                if node.route:
                    item["route"] = node.route
                if nid in verified_ids:
                    item["score"] = VERIFIED_BOOST
                hits.append(item)
            item["score"] = int(item.get("score") or 0) + row["score"]
            item["matched"] = row["why"][:3]
        from evariste.agent.episodes import learned_episode_prior, start_episode
        ep_boosts, hist_motif = learned_episode_prior(
            q, g, tenant_id=tenant_id, stream=stream, store=store,
        )
        for nid, boost in ep_boosts.items():
            item = by_id.get(nid)
            if item is None and nid in g.nodes:
                node = g.nodes[nid]
                item = {"id": nid, "kind": node.kind, "label": node.label, "file": node.file,
                        "line": node.line, "score": 0, "verified": nid in verified_ids}
                if node.route:
                    item["route"] = node.route
                hits.append(item)
                by_id[nid] = item
            if item is not None:
                item["score"] = int(item.get("score") or 0) + boost

        # Prompt -> Knowledge Graph (ConceptNode) -> Code/AST Node projection
        kg = get_cached_knowledge_graph(
            g,
            annotations=combined,
            root=g_root or repo,
        )
        kg_res = kg.query(q, limit=6)
        kg_concepts = kg_res.get("concepts") or []
        kg_seeds = kg_res.get("code_seeds") or {}
        if kg_seeds:
            max_kg = max(kg_seeds.values()) or 1.0
            for nid, raw_w in sorted(kg_seeds.items(), key=lambda kv: -kv[1])[:24]:
                if nid not in g.nodes:
                    continue
                node = g.nodes[nid]
                if not wants_tests and node.file and is_test_file(node.file):
                    continue
                kg_boost = max(1, min(14, int(round((raw_w / max_kg) * 14.0))))
                item = by_id.get(nid)
                if item is None:
                    item = {"id": nid, "kind": node.kind, "label": node.label, "file": node.file,
                            "line": node.line, "score": 0, "verified": nid in verified_ids}
                    if node.route:
                        item["route"] = node.route
                    if node.ast_kind:
                        item["ast_kind"] = node.ast_kind
                    if node.ast_path:
                        item["ast_path"] = node.ast_path
                    hits.append(item)
                    by_id[nid] = item
                item["score"] = int(item.get("score") or 0) + kg_boost

        hits.sort(key=lambda r: (-int(r.get("score") or 0), str(r.get("id") or "")))
        ranked = hits
        hits = hits[:limit]
        tokens = list(payload.get("tokens") or [])
        from evariste.analysis.diffusion import diffuse
        seed_weights = {
            str(h["id"]): float(max(1, int(h.get("score") or 1)))
            for h in hits[:5] if h.get("id") in g.nodes
        }
        diffusion_mass = diffuse(g, seed_weights, hypergraph=hypergraph, query_tokens=tokens)
        use_rt_order = diffusion_mass if (hypergraph is not None and getattr(hypergraph, "total_runs", 0) > 0) else None
        with span("evariste.recall", "change_map"):
            change = change_map(g, hits, notes, diffusion_mass=use_rt_order)
        matched = {str(h["id"]): h["matched"] for h in hits if h.get("matched")}
        for step in change["steps"]:
            if step.get("id") in matched:
                step["matched"] = matched[step["id"]]
        # "on the website and in the phone app": each named side shows up
        # even when the backend outscores it.
        shown = {s["id"] for s in change["steps"]}
        for side in sorted(platforms):
            repos_for_side = [r for r in repo_names if _PLATFORM_REPO[side].search(r)]
            if not repos_for_side or any(_repo_of(g, x, g_root) in repos_for_side for x in shown):
                continue
            for row in ranked[limit:]:
                if _repo_of(g, str(row.get("id") or ""), g_root) in repos_for_side:
                    change["steps"].append(_step(g, change["root"], row["id"], f"{side} match", notes))
                    break
        from evariste.agent.complexity import plan_change
        from evariste.agent.prob_gate import compute_localization_probability, partition_modifications
        with span("evariste.recall", "plan_change"):
            plan = plan_change(g, change["steps"])
            _attach_plan(g, change["root"], change["steps"], plan)
            gate = compute_localization_probability(
                q, tokens, hits, change["steps"], g,
                diffusion_mass=diffusion_mass,
                annotations=combined,
                history_motif=hist_motif,
            )
            parts = partition_modifications(change["steps"], plan, gate["confidence"])
        if record_episode:
            pred_ids = [str(s["id"]) for s in change["steps"]
                        if s.get("id") and s.get("role") != "same router"]
            start_episode(
                query=q,
                predicted_nodes=pred_ids,
                confidence=gate["confidence"],
                motif=gate["motif"],
                graph=g,
                tenant_id=tenant_id,
                stream=stream,
                snapshot_version=snapshot_version,
                store=store,
            )
    from evariste.core.watermark import watermark_token

    rev_tok = watermark_token(f"{q}|{plan['score']}|{len(change['steps'])}")
    return {
        "query": q,
        "tokens": tokens,
        "count": len(hits),
        "hits": hits,
        "concepts": kg_concepts,
        "map": change["steps"],
        "root": change["root"],
        "implications": change["implications"],
        "code": change["code"],
        "plan": {
            "score": plan["score"],
            "tier": plan["tier"],
            "confidence": gate["confidence"],
            "motif": gate["motif"],
            "p_seed": gate["p_seed"],
            "p_diff": gate["p_diff"],
            "p_motif": gate["p_motif"],
            "micro_steps": parts["micro_count"],
            "rev": rev_tok,
        },
        "verified": sum(1 for h in hits if h.get("verified")),
    }


# What a request quotes, names in code shape, or says in three words is
# matched against code bodies: a UI string or a variable is the likeliest
# place, and no symbol name carries it.
_QUOTED_RE = re.compile(r"[\"'`“”‘’]([^\"'`“”‘’\n]{3,80})[\"'`“”‘’]")
_CODE_WORD_RE = re.compile(
    r"[A-Za-z_$][\w$]*(?:\??\.[A-Za-z_$][\w$]*)+"   # state?.repos, api.get
    r"|\b[a-z]+[A-Z][\w$]*"                          # changeBranch
    r"|\b[A-Z][a-z0-9]+[A-Z][\w$]*"                  # BranchChip
    r"|\b[a-z0-9]+_[a-z0-9_]+\b")                    # recall_card
_WINDOW_STOP = frozenset(
    "a an and are as at be but by can do for from has have i if in into is it its "
    "me my no not of on or our should so that the their them then there this to "
    "us was we what when where which why will with you your".split())
TEXT_SCORE = {"quoted": 60, "code": 40, "words": 20, "note": 30}
TEXT_SCORE_CAP = 160


def _text_patterns(query: str) -> Dict[str, List[str]]:
    quoted = [m.strip() for m in _QUOTED_RE.findall(query) if len(m.strip()) >= 3]
    rest = _QUOTED_RE.sub(" ", query)
    code = [m for m in dict.fromkeys(_CODE_WORD_RE.findall(rest)) if len(m) >= 4]
    words = re.findall(r"[a-z][a-z']+", rest.lower())
    windows = []
    for i in range(len(words) - 2):
        trio = words[i:i + 3]
        if sum(w not in _WINDOW_STOP for w in trio) >= 1 and sum(map(len, trio)) >= 10:
            windows.append(" ".join(trio))
    return {"quoted": [q.lower() for q in dict.fromkeys(quoted)],
            "code": code, "words": list(dict.fromkeys(windows))[:40]}


def _text_hits(graph: Graph, query: str, notes: Dict[str, str], *,
               with_tests: bool = False) -> Dict[str, Dict[str, Any]]:
    """``{node_id: {"score", "why"}}`` for the functions, classes and routes
    whose body or note holds a quoted string, a code word or a three-word
    phrase of the request. Each line goes to its innermost node."""
    from evariste.graph.annotations import is_test_file

    pats = _text_patterns(query)
    if not any(pats.values()):
        return {}
    by_file: Dict[str, List[Any]] = {}
    for node in graph.nodes.values():
        if (node.kind in ("function", "class", "endpoint") and node.file and node.line
                and (with_tests or not is_test_file(node.file))):
            by_file.setdefault(node.file, []).append(node)
    out: Dict[str, Dict[str, Any]] = {}

    def credit(node_id: str, kind: str, pat: str) -> None:
        row = out.setdefault(node_id, {"score": 0, "why": []})
        if pat in row["why"]:
            return
        row["why"].append(pat)
        row["score"] = min(TEXT_SCORE_CAP, row["score"] + TEXT_SCORE[kind])

    for path, nodes in by_file.items():
        # Fast path (A3): if scan-time string/UI literals were indexed on
        # this file's nodes, match against them directly without reading
        # raw source files from disk.
        has_indexed_literals = any(n.literals is not None for n in nodes)
        if has_indexed_literals:
            for node in nodes:
                lits = node.literals or []
                if not lits:
                    continue
                for lit in lits:
                    low = lit.lower()
                    for p in pats["quoted"]:
                        if p in low:
                            credit(node.id, "quoted", p)
                    for p in pats["code"]:
                        if p in lit:
                            credit(node.id, "code", p)
                    for p in pats["words"]:
                        if p in low:
                            credit(node.id, "words", p)
            # If code identifiers weren't in literals, also check signatures/labels
            if pats["code"]:
                for node in nodes:
                    hay = f"{node.label} {node.signature or ''}"
                    for p in pats["code"]:
                        if p in hay:
                            credit(node.id, "code", p)
            continue

        text = _file_text(graph, path)
        if not text:
            continue
        lower = text.lower()
        found = ([("quoted", p) for p in pats["quoted"] if p in lower]
                 + [("code", p) for p in pats["code"] if p in text]
                 + [("words", p) for p in pats["words"] if p in lower])
        if not found:
            continue
        lines = text.splitlines()
        nodes.sort(key=lambda n: (n.end_line or n.line) - n.line)
        for i, line in enumerate(lines, start=1):
            low = line.lower()
            for kind, pat in found:
                if (pat in line) if kind == "code" else (pat in low):
                    owner = next((n for n in nodes if n.line <= i <= (n.end_line or n.line)), None)
                    if owner is not None:
                        credit(owner.id, kind, pat)
    flat = [p for k in ("quoted", "code") for p in pats[k]] + pats["words"]
    for node_id, note in notes.items():
        if node_id in graph.nodes:
            low = note.lower()
            for pat in flat:
                if pat.lower() in low:
                    credit(node_id, "note", pat)
    return out


def _attach_plan(graph: Graph, root: str, steps: List[Dict[str, Any]],
                 plan: Dict[str, Any]) -> None:
    """Put each place's cost, what it can break and its edge notes on its step."""
    from evariste.scanner.engine import current_edge_annotations

    by_id = {p["id"]: p for p in plan["places"]}
    edge_notes: Dict[str, List[str]] = {}
    for (src, tgt, kind), rows in current_edge_annotations().items():
        for row in rows:
            if row.notes and row.source != "detector":
                text = f"{graph.nodes[src].label if src in graph.nodes else src} -{kind}-> " \
                       f"{graph.nodes[tgt].label if tgt in graph.nodes else tgt}: {row.notes}"
                edge_notes.setdefault(src, []).append(text)
                edge_notes.setdefault(tgt, []).append(text)
    for step in steps:
        place = by_id.get(step.get("id") or "")
        if place is not None:
            step["cost"] = f"{place['tier']} {place['score']} ({', '.join(place['reasons'])})"
            if place["breaks"]:
                step["breaks"] = [_step(graph, root, b, "", {})["at"] + f" {graph.nodes[b].label}"
                                  for b in place["breaks"]]
        if edge_notes.get(step.get("id") or ""):
            step["edges"] = edge_notes[step["id"]][:2]


# Where a PM says a feature should show up. In a multi-repo graph these
# words pick repos; as search words they match noise ("app" is in every
# ``app.api…`` id, "phone" pulls in phone verification).
_PLATFORM_WORDS = [
    (re.compile(r"\b(?:phone|mobile|iphone|android|ios)\s+apps?\b", re.I), "mobile"),
    (re.compile(r"\b(?:mobile|iphone|android|ios)\b", re.I), "mobile"),
    (re.compile(r"\b(?:web\s*site|web\s*app|site)\b", re.I), "web"),
]
_PLATFORM_REPO = {
    "mobile": re.compile(r"mobile|ios|android|native|expo", re.I),
    "web": re.compile(r"front|web|site|client|portal", re.I),
}


def _split_platforms(query: str):
    """Remove platform phrases from ``query``; return (rest, platforms)."""
    found = set()
    rest = query
    for pattern, side in _PLATFORM_WORDS:
        if pattern.search(rest):
            found.add(side)
            rest = pattern.sub(" ", rest)
    rest = re.sub(r"\s+", " ", rest).strip()
    return (rest or query), found


def _singular(text: str) -> str:
    """``documents`` → ``document``: code names the entity in the singular,
    and a singular query word still prefix-matches the plural."""
    return re.sub(r"\b([A-Za-z]{4,}?)s\b", r"\1", text)


def _repo_of(graph: Graph, node_id: str, root: str = "") -> str:
    """Repo tag, else the top folder under ``root`` (an untagged scan of
    a folder holding several checkouts)."""
    import os

    node = graph.nodes.get(node_id)
    if node is not None and getattr(node, "repo", None):
        return str(node.repo)
    if "::" in node_id:
        return node_id.split("::", 1)[0]
    if node is not None and root and node.file and node.file.startswith(root + os.sep):
        rel = os.path.relpath(node.file, root)
        top = rel.split(os.sep, 1)[0] if os.sep in rel else ""
        # A folder scanned with its checkouts names ids after each one.
        if top and node_id.startswith(top + "."):
            return top
    return ""


def _graph_root(graph: Graph) -> str:
    """Folder holding every scanned file, so paths print repo-relative."""
    import os

    files = [n.file for n in graph.nodes.values() if n.file and os.path.isabs(n.file)]
    if not files:
        return ""
    try:
        root = os.path.commonpath(files)
    except ValueError:
        return ""
    root = root if not os.path.isfile(root) else os.path.dirname(root)
    # A few files from outside the workspace must not pull the root up
    # to $HOME: descend while one folder holds nearly every file.
    while True:
        heads: Dict[str, int] = {}
        for f in files:
            if f.startswith(root + os.sep):
                rest = f[len(root) + 1:]
                if os.sep in rest:
                    head = rest.split(os.sep, 1)[0]
                    heads[head] = heads.get(head, 0) + 1
        if not heads:
            break
        head, count = max(heads.items(), key=lambda kv: kv[1])
        if count * 10 < len(files) * 9:
            break
        root = os.path.join(root, head)
    # One repo: print paths from its root, where the agent's shell is.
    # Only when every file sits in that same repo: a folder of checkouts
    # (each with its own .git) keeps the folder, and a $HOME that is
    # itself a git repo must not swallow them.
    repo_roots = {_git_root(os.path.dirname(f)) for f in files}
    if len(repo_roots) == 1:
        only = next(iter(repo_roots))
        if only and root.startswith(only):
            return only
    return root


def _git_root(folder: str, _cache: Dict[str, str] = {}) -> str:
    """Nearest folder at or above ``folder`` holding ``.git``; '' if none."""
    import os

    if folder in _cache:
        return _cache[folder]
    probe, found = folder, ""
    while probe and probe != os.path.dirname(probe):
        if os.path.exists(os.path.join(probe, ".git")):
            found = probe
            break
        probe = os.path.dirname(probe)
    _cache[folder] = found
    return found


def _step(graph: Graph, root: str, node_id: str, role: str,
          notes: Dict[str, str]) -> Dict[str, Any]:
    """One stop on the change map: what it is, where exactly, any note."""
    import os

    node = graph.nodes[node_id]
    path = node.file or ""
    if root and path.startswith(root):
        path = os.path.relpath(path, root)
    where = path
    if node.line is not None:
        end = node.end_line if node.end_line and node.end_line > node.line else None
        where = f"{path}:{node.line}" + (f"-{end}" if end else "")
    step: Dict[str, Any] = {"role": role, "id": node_id, "name": node.label, "at": where}
    if node.route:
        step["route"] = node.route
    if notes.get(node_id):
        step["note"] = notes[node_id]
    return step


def change_map(graph: Graph, hits: List[Dict[str, Any]], notes: Dict[str, str], *,
               max_routes: int = 3, max_per_hop: int = 3,
               max_route_calls: int = 4,
               diffusion_mass: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Every place a request touches, walked from the matched routes.

    route → the functions it calls → the models and schemas they use →
    each frontend function that fetches the route → the components that
    use it. Helpers called from everywhere (auth deps, settings) are
    skipped: they never carry the feature. A few other routes of the
    same router are listed as neighbours, since a new route goes next
    to them.
    """
    from evariste.graph.annotations import is_test_file

    out_calls, in_calls, in_http, out_http = graph.adjacency()

    root = _graph_root(graph)
    steps: List[Dict[str, Any]] = []
    seen: set = set()

    def usable(node_id: str) -> bool:
        node = graph.nodes.get(node_id)
        return (node is not None and node_id not in seen
                and node.kind in ("function", "class", "endpoint")
                and not is_test_file(node.file or ""))

    def add(node_id: str, role: str) -> bool:
        if not usable(node_id):
            return False
        seen.add(node_id)
        steps.append(_step(graph, root, node_id, role, notes))
        return True

    def repo_of(node_id: str) -> str:
        return _repo_of(graph, node_id, root)

    def data_role(node_id: str) -> str:
        path = (graph.nodes[node_id].file or "").replace("\\", "/")
        if "/models/" in path or path.endswith("/models.py"):
            return "model"
        if "/schemas/" in path or path.endswith("/schemas.py"):
            return "schema"
        return ""

    def is_hub(node_id: str) -> bool:
        return len(in_calls.get(node_id, ())) > 8

    def rank_by_diffusion(ids: List[str]) -> List[str]:
        if not diffusion_mass:
            return ids
        return [nid for _, nid in sorted(enumerate(ids), key=lambda t: (-diffusion_mass.get(t[1], 0.0), t[0]))]

    data_classes: Dict[tuple, str] = {}
    for node in graph.nodes.values():
        if node.kind == "class" and data_role(node.id):
            data_classes.setdefault((repo_of(node.id), node.label), node.id)

    def data_named_in(text: str, repo: str) -> List[str]:
        """Model / schema classes a signature or body names. A query on a
        model (``select(LegalDocument)``) is no call edge, but it is data."""
        found: List[str] = []
        for name in dict.fromkeys(re.findall(r"\b[A-Z][A-Za-z0-9_]+\b", text)):
            cid = data_classes.get((repo, name))
            if cid:
                found.append(cid)
        return found

    implications: List[str] = []
    extra_code: List[Dict[str, Any]] = []
    routes = [h["id"] for h in hits if h.get("kind") == "endpoint" and h.get("id") in graph.nodes]
    parent = graph.nodes[routes[0]].parent if routes else None
    if parent:
        # The router the request is about: its collection read
        # (``GET /things``) lists and orders the resource, so it leads.
        rank = {rid: i for i, rid in enumerate(routes)}
        router = [n.id for n in graph.nodes.values() if n.parent == parent and n.kind == "endpoint"]
        resource = parent.rsplit(".", 1)[-1]
        router.sort(key=lambda rid: (not _is_collection_read(graph.nodes[rid].route, resource),
                                     rank.get(rid, len(rank)), rid))
        routes = router[:max_routes] + [r for r in routes if r not in router]

    def walk_route(rid: str) -> None:
        if not add(rid, "route"):
            return
        route_node = graph.nodes[rid]
        repo = repo_of(rid)
        shape = " ".join([route_node.signature or ""] + list(route_node.decorators or []))
        schemas = data_named_in(shape, repo)
        for cid in schemas:
            add(cid, data_role(cid))
        walked = 0
        for callee in rank_by_diffusion(out_calls.get(rid, [])):
            if walked >= max_route_calls:
                break
            if repo_of(callee) != repo or is_hub(callee):
                continue
            node = graph.nodes.get(callee)
            role = data_role(callee) if node is not None and node.kind == "class" else "calls"
            if not role or not add(callee, role):
                continue
            walked += 1
            inner_ids = [i for i in out_calls.get(callee, [])
                         if i in graph.nodes and graph.nodes[i].kind == "class"
                         and repo_of(i) == repo and data_role(i)]
            inner_ids += data_named_in(_node_source(graph, callee), repo)
            for inner in inner_ids:
                add(inner, data_role(inner))
        readers: List[str] = []
        for fetcher in in_http.get(rid, []):
            if not add(fetcher, f"fetch ({repo_of(fetcher) or 'client'})"):
                continue
            readers.append(f"{graph.nodes[fetcher].label} ({repo_of(fetcher) or 'client'})")
            for decl in _client_types(graph, root, fetcher):
                if decl["at"] not in {c["at"] for c in extra_code}:
                    extra_code.append(decl)
                    steps.append({"role": f"type ({repo_of(fetcher) or 'client'})",
                                  "id": "", "name": decl["name"], "at": decl["at"]})
            for user in rank_by_diffusion(in_calls.get(fetcher, []))[:max_per_hop]:
                add(user, f"ui ({repo_of(user) or 'client'})")
        line = f"{route_node.route or route_node.label}"
        if schemas:
            line += " returns/takes " + ", ".join(graph.nodes[c].label for c in schemas)
        line += (" — read by " + ", ".join(readers) + ": a field change lands in each of them"
                 if readers else " — no client fetches it yet")
        from evariste.scanner.extras import tests_reaching
        tests = [t["id"].rsplit(".", 1)[-1] for t in tests_reaching(graph, rid)][:3]
        if tests:
            line += f"; tests: {', '.join(tests)}"
        implications.append(line)

    # A matched place that is not a route — a component, a hook, a helper —
    # brings what it touches: who renders or calls it, the client function
    # it goes through, and the route that one fetches.
    def walk_match(hid: str) -> None:
        if not add(hid, "match"):
            return
        side = repo_of(hid) or "client"
        for user in rank_by_diffusion([u for u in in_calls.get(hid, []) if not is_hub(u)])[:max_per_hop]:
            add(user, f"used by ({repo_of(user) or side})")
        for callee in [c for c in out_calls.get(hid, []) if out_http.get(c)][:max_per_hop]:
            add(callee, f"fetch ({repo_of(callee) or side})")
            for route in out_http[callee][:1]:
                add(route, "route it fetches")
        for route in out_http.get(hid, [])[:max_per_hop]:
            add(route, "route it fetches")

    # Places in the order they are likely. When most hits are one router's
    # routes, the request is about that router and its leading routes walk
    # first; otherwise each hit expands where it ranks. Past MAX_STEPS a
    # hit keeps its own line.
    top = max((int(h.get("score") or 0) for h in hits), default=0)
    in_router = sum(1 for h in hits if h.get("kind") == "endpoint"
                    and getattr(graph.nodes.get(str(h.get("id"))), "parent", None) == parent)
    walked: List[str] = []
    if parent and hits and hits[0].get("kind") == "endpoint" and in_router * 2 >= len(hits):
        walked = routes[:max_routes]
        for rid in walked:
            walk_route(rid)
    for hit in hits:
        hid = str(hit.get("id") or "")
        if hid not in graph.nodes or int(hit.get("score") or 0) * 3 < top:
            continue
        if hit.get("kind") == "endpoint":
            if len(walked) >= max_routes:
                add(hid, "same router" if graph.nodes[hid].parent == parent else "route")
                continue
            walked.append(hid)
            walk_route(hid) if len(steps) < MAX_STEPS else add(hid, "route")
        elif len(steps) < MAX_STEPS:
            walk_match(hid)
        else:
            add(hid, "match")

    generated = sorted({name for block in extra_code
                        for pair in re.findall(r"Schemas\[\"(\w+)\"\]|components\[\"schemas\"\]\[\"(\w+)\"\]",
                                               block["text"])
                        for name in pair if name})
    if generated:
        implications.append(
            "client types are generated from the backend OpenAPI (" + ", ".join(generated)
            + "): change the backend schema, then regenerate each app's schema file; "
            "do not hand-edit the generated types")

    if parent:
        neighbours = [n for n in graph.nodes.values()
                      if n.parent == parent and n.kind == "endpoint" and n.id not in seen]
        for node in neighbours[:4]:
            seen.add(node.id)
            steps.append(_step(graph, root, node.id, "same router", notes))
    return {"root": root, "steps": steps, "implications": implications,
            "code": _code_for(graph, steps, extra_code)}


# Source the map carries, so the agent edits without opening files.
# Small and medium nodes inline directly: only large files need excerpt.
CODE_BUDGET = 12000
CODE_MAX_LINES = 60
_CODE_ROLES = ("route", "calls", "schema", "model", "fetch", "type", "ui", "match", "used by")
MAX_STEPS = 24


def _file_text(graph: Graph, path: str) -> str:
    sources = getattr(graph, "sources", None)
    text = sources.get(path) if sources is not None else None
    if text is None:
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        if sources is not None:
            sources[path] = text
    return text


def _file_lines(graph: Graph, path: str) -> List[str]:
    text = _file_text(graph, path)
    return text.splitlines() if text else []


def _node_source(graph: Graph, node_id: str) -> str:
    node = graph.nodes.get(node_id)
    if node is None or not node.file or node.line is None:
        return ""
    lines = _file_lines(graph, node.file)
    end = node.end_line or node.line
    return "\n".join(lines[node.line - 1:end])


def _client_types(graph: Graph, root: str, fetcher_id: str) -> List[Dict[str, Any]]:
    """The TypeScript types a fetch hook names (``api.get<LegalDocument[]>``),
    found by their ``export type`` / ``interface`` in the same app."""
    import os

    node = graph.nodes[fetcher_id]
    names = set(re.findall(r"<\s*([A-Z][A-Za-z0-9_]*)", _node_source(graph, fetcher_id)))
    if not names or not node.file:
        return []
    app_root = _git_root(os.path.dirname(node.file)) or os.path.dirname(node.file)
    found: List[Dict[str, Any]] = []
    for folder, dirs, files in os.walk(app_root):
        dirs[:] = [d for d in dirs if d not in ("node_modules", ".git", "dist", "build", ".expo")]
        for fname in files:
            if not fname.endswith((".ts", ".tsx")):
                continue
            path = os.path.join(folder, fname)
            lines = _file_lines(graph, path)
            for i, text in enumerate(lines):
                m = re.match(r"\s*export\s+(?:interface|type)\s+([A-Za-z0-9_]+)", text)
                if not m or m.group(1) not in names:
                    continue
                end = i
                depth = 0
                for j in range(i, min(len(lines), i + 80)):
                    depth += lines[j].count("{") - lines[j].count("}")
                    end = j
                    if depth <= 0 and ("}" in lines[j] or lines[j].rstrip().endswith(";")):
                        break
                rel = os.path.relpath(path, root) if root else path
                found.append({"name": m.group(1), "role": "type",
                              "at": f"{rel}:{i + 1}-{end + 1}",
                              "text": "\n".join(lines[i:end + 1]), "start": i + 1})
                names.discard(m.group(1))
        if not names:
            break
    return found


def _code_for(graph: Graph, steps: List[Dict[str, Any]],
              extra: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Source for the central places, smallest first, in budget.

    Short symbols (<= 15 lines) are emitted verbatim (``mode="full"``).
    Larger symbols (up to 160 lines) are AST-compressed to skeletons
    (``mode="skeleton"``) so the card covers more places in fewer tokens;
    the agent only fetches ``excerpt(id=..., full=true)`` on symbols it edits.
    """
    from evariste.graph.skeleton import compress_skeleton, source_hash

    skeleton_max_lines = max(CODE_MAX_LINES, 160)
    blocks: List[Dict[str, Any]] = []
    for step in steps:
        if not step.get("id") or not step["role"].startswith(_CODE_ROLES):
            continue
        node = graph.nodes.get(step["id"])
        if node is None or node.line is None:
            continue
        text = _node_source(graph, step["id"])
        if not text:
            continue
        line_count = text.count("\n") + 1
        if line_count > skeleton_max_lines:
            continue
        rows, compressed = compress_skeleton(
            text, file=node.file or "", start_line=node.line,
        )
        if not compressed and line_count > CODE_MAX_LINES:
            continue
        end_ln = node.end_line or (node.line + line_count - 1)
        blocks.append({
            "id": step["id"],
            "file": node.file or "",
            "at": step["at"],
            "role": step["role"],
            "name": step["name"],
            "text": text,
            "rows": rows,
            "mode": "skeleton" if compressed else "full",
            "start": node.line,
            "end": end_ln,
            "sha1": source_hash(text),
            "render_len": sum(len(t) + 8 for _, t in rows),
        })
    for b in extra:
        if b.get("text") and b["text"].count("\n") < CODE_MAX_LINES:
            text = b["text"]
            start = int(b.get("start") or 1)
            rows = [(start + i, ln) for i, ln in enumerate(text.splitlines())]
            blocks.append({
                **b,
                "rows": rows,
                "mode": "full",
                "end": start + len(rows) - 1,
                "sha1": source_hash(text),
                "render_len": sum(len(t) + 8 for _, t in rows),
            })
    order = {id(b): i for i, b in enumerate(blocks)}
    kept: List[Dict[str, Any]] = []
    used = 0
    for block in sorted(blocks, key=lambda b: b["render_len"]):
        if used + block["render_len"] > CODE_BUDGET:
            continue
        used += block["render_len"]
        kept.append(block)
    return sorted(kept, key=lambda b: order[id(b)])


def _is_collection_read(route: Optional[str], resource: str) -> bool:
    """In router ``documents``: ``GET /families/{id}/documents`` yes;
    ``GET /documents/{id}`` and ``GET /documents/{id}/file`` no."""
    if not route or not route.upper().startswith("GET "):
        return False
    last = route.split(" ", 1)[-1].rstrip("/").rsplit("/", 1)[-1].lower()
    return bool(resource) and last.rstrip("s") == resource.lower().rstrip("s")


def recall_card_safe(
    query: str,
    *,
    graph: Optional[Graph] = None,
    stamps: Optional[Sequence[Annotation]] = None,
    root: Optional[Union[str, Path]] = None,
) -> str:
    """Recall card or empty string. Fail-open so a bad graph cannot block ask."""
    try:
        return format_recall_card(
            recall(query, root=root, graph=graph, stamps=stamps),
        )
    except Exception:
        return ""


# The card goes into the agent's context on every request. Past this many
# characters the code blocks go first (excerpt fetches them), then places.
CARD_BUDGET = 8000


def format_recall_card(payload: Dict[str, Any], *, max_hits: int = 5,
                       budget: int = CARD_BUDGET,
                       shown_out: Optional[List[Dict[str, Any]]] = None) -> str:
    """The change map as text: one line per place, exact range, notes,
    cost and what it can break; current code (or AST skeletons for larger
    symbols) while the budget lasts.

    When ``shown_out`` is provided, appends one receipt dict per emitted code
    block so callers can seed :attr:`Context.shown_excerpts` and prevent the
    model from re-excerpting unchanged code already in the prompt.
    """
    hits = list(payload.get("hits") or [])
    steps = list(payload.get("map") or [])
    if not hits and not steps:
        return ""
    verified = {h.get("id"): h for h in hits[:max_hits] if h.get("verified")}
    lines = [GPS_CARD_LEAD, GPS_CARD_STOP, f"request: {payload.get('query') or ''}"]
    if payload.get("root"):
        lines.append(f"paths under: {payload['root']}")
    plan = payload.get("plan") or {}
    if plan.get("tier"):
        conf_str = f", p={plan['confidence']:.2f}" if "confidence" in plan else ""
        rev_str = f", rev={plan['rev']}" if plan.get("rev") else ""
        lines.append(f"cost: {plan['tier']} (score {plan.get('score', 0)}{conf_str}{rev_str}, local, no tokens)")
    concepts = payload.get("concepts") or []
    if concepts:
        c_tags = ", ".join(f"{c['name']} [{c['kind']}]" for c in concepts[:4])
        lines.append(f"concepts: {c_tags}")
    used = sum(len(x) + 1 for x in lines)
    compact = False
    for step in steps:
        route = f" {step['route']}" if step.get("route") else ""
        tag = " verified" if step["id"] in verified else ""
        ref = f"  id={step['id']}" if step.get("id") else ""
        head = f"- {step['role']}{tag}: {step['name']}{route} @ {step['at']}"
        if compact:
            # Past the budget every place still gets its line; only the
            # detail under it goes.
            lines.append(head)
            used += len(head) + 1
            continue
        block = [head + ref]
        if step.get("matched"):
            block.append("    matched: " + "; ".join(f'"{m}"' for m in step["matched"]))
        if step.get("note"):
            block.append(f"    note: {step['note']}")
        for edge in step.get("edges") or []:
            block.append(f"    edge: {edge}")
        if step.get("cost"):
            block.append(f"    cost: {step['cost']}")
        if step.get("breaks"):
            block.append("    can break: " + "; ".join(step["breaks"]))
        if step["id"] in verified and verified[step["id"]].get("verify"):
            block.append(f"    last verify: {verified[step['id']]['verify']}")
        size = sum(len(x) + 1 for x in block)
        if used + size > budget and len(lines) > 3:
            compact = True
            lines.append(head)
            used += len(head) + 1
            continue
        lines.extend(block)
        used += size
    if payload.get("implications"):
        lines.append("What the change crosses:")
        lines.extend(f"- {item}" for item in payload["implications"])
        used += sum(len(x) + 3 for x in payload["implications"]) + 25
    code = list(payload.get("code") or [])
    shown: List[str] = []
    has_skeleton = False
    for block in code:
        start = int(block.get("start") or 1)
        mode = str(block.get("mode") or "full")
        if mode == "skeleton":
            has_skeleton = True
            tag = f"{block['role']} {block['name']}, skeleton"
            if block.get("id"):
                tag += f" — excerpt(id={block['id']}, full=true) to edit"
            text = [f"--- {block['at']} ({tag})"]
        else:
            text = [f"--- {block['at']} ({block['role']} {block['name']})"]
        rows = block.get("rows")
        if rows is not None:
            text += [
                (f"{ln:>5}| {t}" if ln is not None else f"     | {t}")
                for ln, t in rows
            ]
        else:
            text += [f"{start + i:>5}| {t}" for i, t in enumerate(block["text"].splitlines())]
        size = sum(len(x) + 1 for x in text)
        if used + size > budget:
            continue
        shown.extend(text)
        used += size
        if shown_out is not None and block.get("id") and block.get("sha1"):
            shown_out.append({
                "id": block["id"],
                "file": block.get("file") or block.get("at") or "",
                "start_line": start,
                "end_line": int(block.get("end") or (start + block["text"].count("\n"))),
                "mode": mode,
                "source": "recall",
                "sha1": block["sha1"],
            })
    if shown:
        if has_skeleton:
            lines.append(
                "Current code at those places (small symbols exact; larger ones AST skeletons — "
                "use batch excerpt(ids=[...], full=true) only for symbols you will edit):"
            )
        else:
            lines.append("Current code at those places (edit these lines; open a file only "
                         "for lines not shown):")
        lines.extend(shown)
    return "\n".join(lines)


def hook_response(stdin_text: str, *, root: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Parse a Cursor hook payload, recall, return fail-open JSON.

    ``beforeSubmitPrompt`` gets the user text; unknown shapes still
    ``allow`` so a schema drift cannot block the agent.
    """
    prompt = _prompt_from_hook(stdin_text)
    if not prompt:
        return {"permission": "allow"}
    try:
        payload = recall(prompt, root=root)
        card = format_recall_card(payload)
        maybe_stamp_from_prompt(prompt, payload, root=root)
    except Exception:
        return {"permission": "allow"}
    if not card:
        return {"permission": "allow"}
    return {"permission": "allow", "agent_message": card}


def maybe_stamp_from_prompt(
    prompt: str,
    payload: Dict[str, Any],
    *,
    root: Optional[Union[str, Path]] = None,
) -> int:
    """If the prompt names a test command, persist recalled ids as memory.

    This is how the map fills without ``evariste enable``. Opt out with
    ``evariste disable``. Ids come from recall (already on the graph);
    notes are the matched command, not the whole prompt.
    """
    if not memory_write_enabled():
        return 0
    match = _TEST_CMD.search(prompt or "")
    if match is None:
        return 0
    ids = [
        str(hit.get("id") or "")
        for hit in (payload.get("hits") or [])
        if hit.get("id")
    ]
    if not ids:
        return 0
    repo = Path(root) if root is not None else Path.cwd()
    anns = stamp_verified(ids[:5], notes=match.group(0))
    if not anns:
        return 0
    save_local_stamps(repo, anns)
    return len(anns)


def install_loop(
    repo: Union[str, Path],
    *,
    evariste_bin: str,
    mcp_command: Optional[str] = None,
    mcp_entry: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Write the recall hook, AGENTS.md, CLAUDE.md, and ``.mcp.json``.

    ``evariste start`` calls :func:`evariste.cli.commands.install.cmd_add_to_workspace` first,
    then this. Absolute ``evariste_bin`` so Cursor's hook PATH cannot
    miss the CLI. Merges existing ``hooks.json`` (keeps dogfood).
    Claude Code has no hook — ``CLAUDE.md`` + repo ``.mcp.json`` are
    the GPS it actually reads.
    """
    root = Path(repo)
    cursor_dir = root / ".cursor"
    hooks_dir = cursor_dir / "hooks"
    cursor_dir.mkdir(parents=True, exist_ok=True)
    hooks_dir.mkdir(parents=True, exist_ok=True)

    hooks_path = cursor_dir / "hooks.json"
    spec = json.loads(hooks_path.read_text(encoding="utf-8")) if hooks_path.is_file() else {}
    if not isinstance(spec, dict):
        spec = {}
    spec["version"] = 1
    hooks = spec.get("hooks")
    if not isinstance(hooks, dict):
        hooks = {}
    entries = list(hooks.get("beforeSubmitPrompt") or [])
    entries = [
        e for e in entries
        if not (isinstance(e, dict) and _HOOK_MARKER in str(e.get("command") or ""))
    ]
    entries.append({
        "command": f"{evariste_bin} recall --hook",
        "timeout": 8,
        "failClosed": False,
    })
    hooks["beforeSubmitPrompt"] = entries
    spec["hooks"] = hooks
    hooks_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

    section = gps_markdown()
    agents_path = root / "AGENTS.md"
    claude_path = root / "CLAUDE.md"
    _write_marked_section(agents_path, section)
    _write_marked_section(claude_path, section)

    rules_dir = cursor_dir / "rules"
    rules_dir.mkdir(parents=True, exist_ok=True)
    rule_path = rules_dir / "evariste-first.mdc"
    if not rule_path.exists():
        rule_path.write_text(
            "---\n"
            "description: Always use the Évariste code-graph MCP before Grep or Read\n"
            "alwaysApply: true\n"
            "---\n\n"
            "# Évariste first, every request\n\n"
            f"{section}\n",
            encoding="utf-8",
        )

    skill_body = (
        "---\n"
        "name: evariste\n"
        "description: Structural code-graph GPS across repos (routes, callers, schemas, contracts). Use before grep or reading files.\n"
        "---\n\n"
        "# Évariste Code-Graph Skill (`/evariste`)\n\n"
        f"{section}\n\n"
        "## Immediate CLI Fallback (if MCP was just installed in this session)\n\n"
        "If the `evariste` MCP server is not yet connected in the current session, run:\n\n"
        "```bash\n"
        f"{evariste_bin} recall \"<your task description>\"\n"
        "```\n\n"
        "To launch the local Single-Project Architecture Map UI (`evariste-ui`), run:\n\n"
        "```bash\n"
        f"{evariste_bin} up --no-open\n"
        "```\n"
    )
    for skill_dir in (
        root / ".claude" / "skills" / "evariste",
        root / ".agents" / "skills" / "evariste",
    ):
        skill_dir.mkdir(parents=True, exist_ok=True)
        skill_file = skill_dir / "SKILL.md"
        if not skill_file.exists():
            skill_file.write_text(skill_body, encoding="utf-8")

    mcp_path = root / ".mcp.json"
    if mcp_entry is not None:
        write_mcp_json(mcp_path, entry=mcp_entry)
        ignore_secret_files(root, [".mcp.json", ".cursor/mcp.json"])
    else:
        cmd = mcp_command or shutil.which("evariste-mcp") or "evariste-mcp"
        write_mcp_json(mcp_path, cmd)

    return {
        "hooks": str(hooks_path),
        "agents": str(agents_path),
        "claude": str(claude_path),
        "mcp": str(mcp_path),
        "rule": str(rule_path),
    }


def write_mcp_json(
    path: Path,
    command: Optional[str] = None,
    *,
    name: str = "evariste",
    entry: Optional[Dict[str, Any]] = None,
) -> Path:
    """Merge ``mcpServers[name]`` into a Cursor or Claude Code MCP file.

    ``command`` writes a stdio server; ``entry`` (a hosted ``url`` +
    ``headers``) replaces it whole.
    """
    existing: Dict[str, Any] = {}
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            raw = {}
        if isinstance(raw, dict):
            existing = raw
    servers = existing.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
    if entry is None and not command:
        raise ValueError("write_mcp_json needs a command or an entry")
    servers[name] = dict(entry) if entry is not None else {"command": command}
    existing["mcpServers"] = servers
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    return path


def ignore_secret_files(root: Path, names: Sequence[str]) -> None:
    """Append ``names`` to ``root/.gitignore`` unless already listed."""
    gitignore = root / ".gitignore"
    text = gitignore.read_text(encoding="utf-8") if gitignore.is_file() else ""
    listed = {line.strip() for line in text.splitlines()}
    missing = [n for n in names if n not in listed and f"/{n}" not in listed]
    if not missing:
        return
    sep = "" if not text or text.endswith("\n") else "\n"
    gitignore.write_text(text + sep + "\n".join(missing) + "\n", encoding="utf-8")


def _write_marked_section(path: Path, section: str) -> None:
    if path.is_file():
        existing = path.read_text(encoding="utf-8")
        if _AGENTS_BEGIN in existing and _AGENTS_END in existing:
            path.write_text(
                _replace_marked(existing, section), encoding="utf-8",
            )
        else:
            path.write_text(
                existing.rstrip() + "\n\n" + section, encoding="utf-8",
            )
    else:
        path.write_text(section, encoding="utf-8")


def grep_walk_cost(root: Union[str, Path], needle: str) -> int:
    """How many ``*.py`` files a cold agent opens until ``needle`` appears.

    Sorted walk so the number is deterministic. Skips typical junk dirs.
    This is the publishable “without memory” baseline: one Read per file.
    """
    base = Path(root)
    reads = 0
    skip = {".venv", "node_modules", "__pycache__", ".git", "dist", "build"}
    for path in sorted(base.rglob("*.py")):
        if any(part in skip for part in path.parts):
            continue
        reads += 1
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if needle in text:
            return reads
    return reads


def graph_walk_cost(
    graph: Graph,
    query: str,
    target_id: str,
    *,
    stamps: Optional[Sequence[Annotation]] = None,
) -> int:
    """Tool calls for a greedy graph agent: 1 on a seek hit, 999 on a miss.

    Callers compare this to :func:`grep_walk_cost` on the same fixture.
    No LLM, so the number reproduces.
    """
    card = recall(query, graph=graph, stamps=stamps or [], limit=8)
    ids = {str(h.get("id")) for h in card["hits"]}
    return 1 if target_id in ids else 999


def _prompt_from_hook(stdin_text: str) -> str:
    text = (stdin_text or "").strip()
    if not text:
        return ""
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        return text
    if isinstance(raw, str):
        return raw.strip()
    if not isinstance(raw, dict):
        return ""
    for key in ("prompt", "text", "content", "message"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, dict):
            inner = val.get("text") or val.get("content")
            if isinstance(inner, str) and inner.strip():
                return inner.strip()
    return ""


def _replace_marked(existing: str, section: str) -> str:
    pattern = re.compile(
        re.escape(_AGENTS_BEGIN) + r".*?" + re.escape(_AGENTS_END),
        re.DOTALL,
    )
    return pattern.sub(section.strip(), existing, count=1)
