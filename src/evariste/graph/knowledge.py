"""Conceptual Knowledge Graph & local OSS SQLite persistence layer.

Sits directly above the symbol-level Code Graph (:class:`evariste.graph.model.Graph`)
to enable a 2-tier retrieval path:

    Prompt  ──►  Knowledge Graph (ConceptNode / FactEdge)
                    ──►  Code Graph Node (symbol + AST address)

Concepts are derived cheaply at scan/view time from five sources:
  1. ``domain``    — API endpoint / router clusters + their callees & fetchers
  2. ``feature``   — Subsystem / package clusters + cross-subsystem relations
  3. ``invariant`` — Derived & agent-authored Annotations (``http_gate``,
                     ``external_io``, ``verified``, custom tags)
  4. ``doc``       — README / doc headings linked to matching code symbols
  5. ``intent``    — Closed episodic trajectories (past queries → changed nodes)

:class:`LocalKnowledgeStore` backs local OSS sessions with a zero-dependency
SQLite database at ``<repo>/.evariste/knowledge.db`` so annotations, episodes,
and runtime hypergraph transitions persist across CLI/stdio restarts.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from evariste.graph.model import Graph, Node

_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "of", "to", "for", "in", "on", "is", "are",
    "be", "this", "that", "it", "with", "by", "as", "from", "at", "into", "via",
    "src", "lib", "app", "pkg", "core", "utils", "common", "index", "init",
    "api", "v1", "v2", "user", "users", "get", "post", "put", "patch", "delete",
    "head", "options", "py", "ts", "tsx", "js", "jsx", "cs", "java", "dart",
})

_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def _tokenize(text: str) -> List[str]:
    if not text:
        return []
    out: List[str] = []
    for piece in _TOKEN_RE.findall(text):
        for w in _CAMEL_RE.findall(piece):
            wl = w.lower()
            if len(wl) >= 2 and wl not in _STOPWORDS:
                out.append(wl)
    return out


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:48] or "item"


def _humanize(slug: str) -> str:
    parts = [p for p in re.split(r"[_/\-.]+", slug) if p]
    return " ".join(p.upper() if p in ("api", "mcp", "db", "ui", "sql", "jwt", "llm", "git", "ast") else p.capitalize() for p in parts) or slug


@dataclass
class ConceptNode:
    """High-level conceptual vertex in the Knowledge Graph."""

    id: str
    name: str
    kind: str  # "domain" | "feature" | "invariant" | "intent" | "doc"
    summary: str = ""
    keywords: List[str] = field(default_factory=list)
    source: str = "scan"  # "scan" | "annotation" | "episode" | "doc"
    weight: float = 1.0
    node_count: int = 0
    repo: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FactEdge:
    """Weighted semantic edge from a ConceptNode to a Code Node or another ConceptNode."""

    source: str
    target: str
    relation: str  # "implements" | "touches" | "constrained_by" | "verified_by" | "learned_from" | "documents" | "relates_to"
    weight: float = 1.0
    evidence: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class KnowledgeGraph:
    """In-memory conceptual knowledge graph layered over a Code Graph."""

    def __init__(
        self,
        concepts: Optional[Dict[str, ConceptNode]] = None,
        edges: Optional[List[FactEdge]] = None,
    ) -> None:
        self.concepts: Dict[str, ConceptNode] = concepts or {}
        self.edges: List[FactEdge] = edges or []
        self._by_source: Dict[str, List[FactEdge]] = defaultdict(list)
        self._edge_keys: Set[Tuple[str, str, str]] = set()
        for e in self.edges:
            key = (e.source, e.target, e.relation)
            self._edge_keys.add(key)
            self._by_source[e.source].append(e)
        self._index: Optional[Dict[str, Any]] = None

    def add_concept(self, concept: ConceptNode) -> None:
        existing = self.concepts.get(concept.id)
        if existing is None:
            self.concepts[concept.id] = concept
        else:
            existing.weight = max(existing.weight, concept.weight)
            existing.node_count = max(existing.node_count, concept.node_count)
            merged_kw = list(dict.fromkeys(existing.keywords + concept.keywords))[:20]
            existing.keywords = merged_kw
            if concept.summary and not existing.summary:
                existing.summary = concept.summary
        self._index = None

    def add_edge(self, edge: FactEdge) -> None:
        key = (edge.source, edge.target, edge.relation)
        if key in self._edge_keys:
            return
        self._edge_keys.add(key)
        self.edges.append(edge)
        self._by_source[edge.source].append(edge)
        self._index = None

    def _ensure_index(self) -> Dict[str, Any]:
        if self._index is not None:
            return self._index
        postings: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
        df: Counter = Counter()
        for cid, c in self.concepts.items():
            tok_weights: Dict[str, float] = {}
            for t in _tokenize(c.name):
                tok_weights[t] = max(tok_weights.get(t, 0.0), 3.0)
            for kw in c.keywords:
                for t in _tokenize(kw):
                    tok_weights[t] = max(tok_weights.get(t, 0.0), 2.0)
            for t in _tokenize(c.summary):
                tok_weights[t] = max(tok_weights.get(t, 0.0), 1.0)
            for t, w in tok_weights.items():
                postings[t].append((cid, w))
                df[t] += 1
        self._index = {
            "postings": dict(postings),
            "df": df,
            "n": max(1, len(self.concepts)),
        }
        return self._index

    def query(self, text: str, *, limit: int = 8) -> Dict[str, Any]:
        """Activate Knowledge Graph concepts for ``text`` and project onto Code Nodes."""
        q_toks = list(dict.fromkeys(_tokenize(text)))
        if not q_toks or not self.concepts:
            return {"tokens": q_toks, "concepts": [], "code_seeds": {}}

        idx = self._ensure_index()
        postings: Dict[str, List[Tuple[str, float]]] = idx["postings"]
        df: Counter = idx["df"]
        n_concepts: int = idx["n"]

        scores: Dict[str, float] = defaultdict(float)
        matched_toks: Dict[str, List[str]] = defaultdict(list)

        for tok in q_toks:
            # Exact + prefix match on concept vocabulary
            matched_keys: List[str] = []
            if tok in postings:
                matched_keys.append(tok)
            if len(tok) >= 3:
                for vt in postings:
                    if vt != tok and vt.startswith(tok):
                        matched_keys.append(vt)
            seen_c: Set[str] = set()
            for vt in matched_keys:
                idf = math.log((n_concepts + 1.5) / (df[vt] + 0.5)) + 0.5
                for cid, w in postings[vt]:
                    if cid in seen_c:
                        continue
                    seen_c.add(cid)
                    concept = self.concepts[cid]
                    kind_mul = 1.25 if concept.kind in ("domain", "intent") else (1.15 if concept.kind == "invariant" else 1.0)
                    scores[cid] += w * idf * kind_mul
                    matched_toks[cid].append(tok)

        ranked = sorted(
            scores.items(),
            key=lambda kv: (-kv[1], -self.concepts[kv[0]].weight, kv[0]),
        )[:limit]

        activated: List[Dict[str, Any]] = []
        code_seeds: Dict[str, float] = defaultdict(float)

        for cid, sc in ranked:
            c = self.concepts[cid]
            linked_code: List[str] = []
            for e in self._by_source.get(cid, ()):
                if e.relation == "relates_to":
                    # 1-hop damped projection across related concepts
                    for sub_e in self._by_source.get(e.target, ()):
                        if sub_e.relation != "relates_to":
                            code_seeds[sub_e.target] += sc * e.weight * sub_e.weight * 0.25
                else:
                    code_seeds[e.target] += sc * e.weight
                    if len(linked_code) < 8:
                        linked_code.append(e.target)
            activated.append({
                "id": c.id,
                "name": c.name,
                "kind": c.kind,
                "summary": c.summary,
                "score": round(sc, 2),
                "matched": matched_toks[cid][:5],
                "linked_nodes": linked_code,
            })

        return {
            "tokens": q_toks,
            "concepts": activated,
            "code_seeds": dict(code_seeds),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "concepts": [c.to_dict() for c in self.concepts.values()],
            "edges": [e.to_dict() for e in self.edges],
        }

    def to_view_dict(
        self,
        graph: Graph,
        *,
        max_concepts: int = 80,
        max_edges_per_concept: int = 16,
    ) -> Dict[str, Any]:
        """Shape the Knowledge Graph + linked AST-addressed Code Nodes for the UI."""
        # Rank concepts by node_count and weight so the visualization stays crisp
        ordered_concepts = sorted(
            self.concepts.values(),
            key=lambda c: (
                0 if c.kind == "domain" else (1 if c.kind == "feature" else (2 if c.kind == "invariant" else (3 if c.kind == "intent" else 4))),
                -c.weight,
                -c.node_count,
                c.name,
            ),
        )[:max_concepts]
        kept_cids = {c.id for c in ordered_concepts}

        kept_edges: List[Dict[str, Any]] = []
        linked_code_ids: Set[str] = set()
        for c in ordered_concepts:
            c_edges = sorted(
                self._by_source.get(c.id, ()),
                key=lambda e: (-e.weight, e.relation, e.target),
            )
            code_cnt = 0
            rel_cnt = 0
            for e in c_edges:
                if e.relation == "relates_to":
                    if e.target in kept_cids and rel_cnt < 6:
                        kept_edges.append(e.to_dict())
                        rel_cnt += 1
                elif e.target in graph.nodes and code_cnt < max_edges_per_concept:
                    kept_edges.append(e.to_dict())
                    linked_code_ids.add(e.target)
                    code_cnt += 1

        code_nodes: List[Dict[str, Any]] = []
        ast_addressed = 0
        for nid in sorted(linked_code_ids):
            n = graph.nodes[nid]
            has_ast = bool(n.ast_kind or n.ast_path or (n.start_byte is not None and n.end_byte is not None))
            if has_ast:
                ast_addressed += 1
            code_nodes.append({
                "id": n.id,
                "label": n.label,
                "kind": n.kind,
                "repo": n.repo,
                "route": n.route,
                "file": n.file,
                "line": n.line,
                "end_line": n.end_line,
                "signature": n.signature,
                "ast_kind": n.ast_kind,
                "ast_path": n.ast_path,
                "start_byte": n.start_byte,
                "end_byte": n.end_byte,
            })

        by_kind = Counter(c.kind for c in ordered_concepts)
        return {
            "concepts": [c.to_dict() for c in ordered_concepts],
            "edges": kept_edges,
            "code_nodes": code_nodes,
            "stats": {
                "concept_count": len(ordered_concepts),
                "edge_count": len(kept_edges),
                "code_node_count": len(code_nodes),
                "ast_addressed_count": ast_addressed,
                "by_kind": dict(by_kind),
            },
        }


def _subsystem_key(node: Node) -> Optional[Tuple[Optional[str], str]]:
    """Derive a human-meaningful subsystem key ``(repo, slug)`` from a node's path or id."""
    raw = (node.file or "").replace("\\", "/")
    parts = [p for p in raw.split("/") if p and p not in (".", "..")]
    # Strip leading workspace/src boilerplate to reach the domain folder
    markers = ("src", "evariste", "features", "routers", "services", "analysis", "scanner", "mcp", "graph", "agent", "api", "pages", "components")
    slug = ""
    if parts:
        # Look for known semantic roots inside the path
        lower_parts = [p.lower() for p in parts]
        if "features" in lower_parts:
            idx = lower_parts.index("features")
            if idx + 1 < len(parts):
                slug = f"ui_{parts[idx + 1]}"
        elif "routers" in lower_parts:
            idx = lower_parts.index("routers")
            if idx + 1 < len(parts):
                seg = Path(parts[idx + 1]).stem
                slug = f"api_{seg}"
        else:
            for anchor in ("src", "lib", "app"):
                if anchor in lower_parts:
                    idx = lower_parts.index(anchor)
                    tail = [p for p in parts[idx + 1:-1] if p.lower() not in ("evariste",)]
                    if tail:
                        slug = "_".join(tail[:2])
                    elif idx + 1 < len(parts):
                        slug = Path(parts[idx + 1]).stem
                    break
        if not slug and len(parts) >= 2:
            slug = parts[-2]
    if not slug:
        q = node.id.split("::", 1)[-1]
        qparts = [p for p in q.split(".") if p and p not in ("src", "evariste")]
        slug = qparts[0] if qparts else ""
    cleaned = _slug(slug)
    if not cleaned or cleaned in ("tests", "test", "__pycache__", "node_modules"):
        return None
    return (node.repo, cleaned)


def _route_domain(route: str) -> str:
    """Extract the primary domain resource from an HTTP route string."""
    parts = route.strip().split(None, 1)
    path = parts[1] if len(parts) > 1 else parts[0]
    segs = [
        s for s in path.strip("/").split("/")
        if s and not s.startswith("{") and not s.startswith(":")
        and s.lower() not in ("api", "v1", "v2", "user", "users")
    ]
    if not segs:
        return "root"
    return _slug(segs[0])


def build_knowledge_graph(
    graph: Graph,
    *,
    annotations: Optional[Sequence[Any]] = None,
    episodes: Optional[Sequence[Tuple[str, Sequence[str], Optional[str]]]] = None,
    root: Optional[Union[str, Path]] = None,
    repo_tags: Optional[Set[str]] = None,
) -> KnowledgeGraph:
    """Construct a Conceptual Knowledge Graph layered over ``graph``.

    Runs in O(|V| + |E|) time using cached graph adjacency.
    """
    from evariste.graph.annotations import is_test_file

    kg = KnowledgeGraph()
    out_calls, in_calls, in_http, _out_http = graph.adjacency()

    def _allowed(n: Node) -> bool:
        if repo_tags and n.repo is not None and n.repo not in repo_tags:
            return False
        if n.file and is_test_file(n.file):
            return False
        return True

    # 1. Domain concepts from API endpoints
    domain_endpoints: Dict[str, List[Node]] = defaultdict(list)
    for n in graph.nodes.values():
        if n.kind == "endpoint" and n.route and _allowed(n):
            dom = _route_domain(n.route)
            domain_endpoints[dom].append(n)

    node_to_concepts: Dict[str, Set[str]] = defaultdict(set)

    for dom, eps in domain_endpoints.items():
        cid = f"concept::domain:{dom}"
        routes_preview = ", ".join(sorted({e.route or e.label for e in eps})[:4])
        kw: List[str] = [dom]
        repos_seen: Set[str] = set()
        for ep in eps:
            kw.extend(_tokenize(ep.label))
            kw.extend(_tokenize(ep.route or ""))
            if ep.repo:
                repos_seen.add(ep.repo)
        concept = ConceptNode(
            id=cid,
            name=f"{_humanize(dom)} API",
            kind="domain",
            summary=f"{len(eps)} endpoint(s): {routes_preview}",
            keywords=list(dict.fromkeys(kw))[:16],
            source="scan",
            weight=round(1.5 + math.log1p(len(eps)), 2),
            node_count=len(eps),
            repo=next(iter(repos_seen)) if len(repos_seen) == 1 else None,
            metadata={"routes": sorted({e.route for e in eps if e.route})[:12]},
        )
        kg.add_concept(concept)
        for ep in eps:
            kg.add_edge(FactEdge(source=cid, target=ep.id, relation="implements", weight=1.4, evidence=ep.route or ep.label))
            node_to_concepts[ep.id].add(cid)
            # Link direct non-hub service callees and frontend HTTP fetchers
            for callee in out_calls.get(ep.id, [])[:4]:
                cn = graph.nodes.get(callee)
                if cn is not None and _allowed(cn) and len(in_calls.get(callee, ())) <= 12:
                    kg.add_edge(FactEdge(source=cid, target=callee, relation="touches", weight=0.9, evidence=f"called by {ep.label}"))
                    node_to_concepts[callee].add(cid)
            for fetcher in in_http.get(ep.id, [])[:3]:
                fn = graph.nodes.get(fetcher)
                if fn is not None and _allowed(fn):
                    kg.add_edge(FactEdge(source=cid, target=fetcher, relation="touches", weight=1.1, evidence=f"fetches {ep.route}"))
                    node_to_concepts[fetcher].add(cid)

    # 2. Feature / Subsystem concepts from directory/module clusters
    subsystems: Dict[Tuple[Optional[str], str], List[Node]] = defaultdict(list)
    for n in graph.nodes.values():
        if n.kind in ("function", "class", "endpoint") and _allowed(n):
            key = _subsystem_key(n)
            if key is not None:
                subsystems[key].append(n)

    for (repo, sub_slug), members in subsystems.items():
        if len(members) < 2:
            continue
        cid = f"concept::feature:{_slug(f'{repo}_{sub_slug}' if repo else sub_slug)}"
        # Prefer endpoints, classes, and higher-connectivity functions as primary anchors
        members.sort(
            key=lambda m: (
                0 if m.kind == "endpoint" else (1 if m.kind == "class" else 2),
                -(len(in_calls.get(m.id, ())) + len(out_calls.get(m.id, ()))),
                m.id,
            )
        )
        kw = _tokenize(sub_slug)
        doc_snip = ""
        for m in members[:10]:
            kw.extend(_tokenize(m.label))
            if not doc_snip and m.docstring:
                doc_snip = m.docstring.splitlines()[0].strip()[:120]
        top_labels = ", ".join(m.label for m in members[:4])
        summary = doc_snip or f"{len(members)} symbols incl. {top_labels}"
        kg.add_concept(ConceptNode(
            id=cid,
            name=_humanize(sub_slug),
            kind="feature",
            summary=summary,
            keywords=list(dict.fromkeys(kw))[:16],
            source="scan",
            weight=round(1.0 + math.log1p(len(members)) * 0.6, 2),
            node_count=len(members),
            repo=repo,
            metadata={"subsystem": sub_slug},
        ))
        for m in members[:14]:
            kg.add_edge(FactEdge(source=cid, target=m.id, relation="implements", weight=1.0, evidence=m.ast_kind or m.kind))
            node_to_concepts[m.id].add(cid)

    # 3. Invariant / Memory concepts from Annotations
    if annotations:
        by_label: Dict[str, List[Any]] = defaultdict(list)
        for ann in annotations:
            nid = getattr(ann, "node_id", None)
            lbl = getattr(ann, "label", None)
            if nid and lbl and nid in graph.nodes and _allowed(graph.nodes[nid]):
                by_label[str(lbl)].append(ann)
        for lbl, rows in by_label.items():
            cid = f"concept::invariant:{_slug(lbl)}"
            notes = [str(getattr(r, "notes", "") or "").strip() for r in rows if getattr(r, "notes", None)]
            unique_nodes = list(dict.fromkeys(str(getattr(r, "node_id")) for r in rows))
            kw = _tokenize(lbl)
            for nt in notes[:5]:
                kw.extend(_tokenize(nt))
            summary = notes[0][:140] if notes else f"{len(unique_nodes)} symbol(s) tagged '{lbl}'"
            src = "annotation" if any(getattr(r, "source", "") != "detector" for r in rows) else "scan"
            kg.add_concept(ConceptNode(
                id=cid,
                name=_humanize(lbl),
                kind="invariant",
                summary=summary,
                keywords=list(dict.fromkeys(kw))[:16],
                source=src,
                weight=round(1.3 + math.log1p(len(unique_nodes)) * 0.5, 2),
                node_count=len(unique_nodes),
                metadata={"label": lbl, "notes_count": len(notes)},
            ))
            rel = "verified_by" if lbl == "verified" else "constrained_by"
            for r in rows[:20]:
                nid = str(getattr(r, "node_id"))
                note = str(getattr(r, "notes", "") or "")[:100]
                kg.add_edge(FactEdge(source=cid, target=nid, relation=rel, weight=1.25, evidence=note or lbl))
                node_to_concepts[nid].add(cid)

    # 4. Doc concepts from README headings (when local root is available)
    if root is not None:
        readme = Path(root) / "README.md"
        if readme.is_file():
            try:
                text = readme.read_text(encoding="utf-8", errors="ignore")[:24_000]
                headings = re.findall(r"^#{1,3}\s+(.+)$", text, re.M)
                # Build cheap token → code node lookup for linking doc headings
                label_map: Dict[str, List[str]] = defaultdict(list)
                for n in graph.nodes.values():
                    if n.kind in ("module", "class", "function", "endpoint") and _allowed(n):
                        for t in _tokenize(n.label):
                            if len(label_map[t]) < 6:
                                label_map[t].append(n.id)
                for heading in headings[:16]:
                    clean_h = re.sub(r"[`*_#\[\]()]", "", heading).strip()
                    htoks = _tokenize(clean_h)
                    if not htoks:
                        continue
                    linked: Counter = Counter()
                    for t in htoks:
                        for nid in label_map.get(t, ()):
                            linked[nid] += 1
                    top_links = [nid for nid, _ in linked.most_common(6)]
                    if not top_links:
                        continue
                    cid = f"concept::doc:{_slug(clean_h)}"
                    kg.add_concept(ConceptNode(
                        id=cid,
                        name=clean_h[:60],
                        kind="doc",
                        summary=f"README section linked to {len(top_links)} symbol(s)",
                        keywords=list(dict.fromkeys(htoks))[:12],
                        source="doc",
                        weight=1.0,
                        node_count=len(top_links),
                    ))
                    for nid in top_links:
                        kg.add_edge(FactEdge(source=cid, target=nid, relation="documents", weight=0.85, evidence=clean_h[:80]))
                        node_to_concepts[nid].add(cid)
            except OSError:
                pass

    # 5. Intent concepts from closed historical episodes
    if episodes:
        for idx, (ep_query, changed, motif) in enumerate(episodes[:24]):
            valid_changed = [nid for nid in changed if nid in graph.nodes and _allowed(graph.nodes[nid])]
            if not valid_changed:
                continue
            q_clean = " ".join(str(ep_query).split())[:90]
            h8 = hashlib.sha1(q_clean.encode("utf-8", errors="replace")).hexdigest()[:8]
            cid = f"concept::intent:{h8}"
            kg.add_concept(ConceptNode(
                id=cid,
                name=q_clean[:56] + ("…" if len(q_clean) > 56 else ""),
                kind="intent",
                summary=f"Past task ({motif or 'edit'}) modified {len(valid_changed)} symbol(s)",
                keywords=list(dict.fromkeys(_tokenize(q_clean)))[:16],
                source="episode",
                weight=round(1.6 + math.log1p(len(valid_changed)) * 0.4, 2),
                node_count=len(valid_changed),
                metadata={"motif": motif or "", "query": q_clean},
            ))
            for nid in valid_changed[:12]:
                kg.add_edge(FactEdge(source=cid, target=nid, relation="learned_from", weight=1.5, evidence=motif or "episode"))
                node_to_concepts[nid].add(cid)

    # 6. Concept-to-Concept ``relates_to`` edges derived from cross-concept code edges
    pair_weights: Counter = Counter()
    for edge in graph.edges:
        if edge.kind not in ("call", "calls_http", "reads", "writes"):
            continue
        src_cs = node_to_concepts.get(edge.source)
        tgt_cs = node_to_concepts.get(edge.target)
        if not src_cs or not tgt_cs:
            continue
        w = 2 if edge.kind == "calls_http" else 1
        for sc in src_cs:
            for tc in tgt_cs:
                if sc != tc:
                    pair_weights[(sc, tc)] += w

    for (sc, tc), cnt in pair_weights.most_common(120):
        kg.add_edge(FactEdge(
            source=sc,
            target=tc,
            relation="relates_to",
            weight=round(min(3.0, 0.5 + math.log1p(cnt) * 0.6), 2),
            evidence=f"{cnt} code link(s)",
        ))

    return kg


def get_cached_knowledge_graph(
    graph: Graph,
    *,
    annotations: Optional[Sequence[Any]] = None,
    episodes: Optional[Sequence[Tuple[str, Sequence[str], Optional[str]]]] = None,
    root: Optional[Union[str, Path]] = None,
    repo_tags: Optional[Set[str]] = None,
) -> KnowledgeGraph:
    """Return a cached :class:`KnowledgeGraph` attached to ``graph``."""
    ann_len = len(annotations) if annotations else 0
    ep_len = len(episodes) if episodes else 0
    sig = (
        getattr(graph, "_mutation_version", 0),
        len(graph.nodes),
        len(graph.edges),
        ann_len,
        ep_len,
        str(root or ""),
        tuple(sorted(repo_tags)) if repo_tags else (),
    )
    cached = getattr(graph, "_knowledge_cache", None)
    if cached is not None and cached[0] == sig:
        return cached[1]
    kg = build_knowledge_graph(
        graph,
        annotations=annotations,
        episodes=episodes,
        root=root,
        repo_tags=repo_tags,
    )
    try:
        graph._knowledge_cache = (sig, kg)
    except AttributeError:
        pass
    return kg


# --------------------------------------------------------------------------- #
# Local OSS SQLite Persistence (``.evariste/knowledge.db``)                   #
# --------------------------------------------------------------------------- #


class LocalKnowledgeStore:
    """Zero-dependency SQLite persistence for local OSS sessions.

    Stores:
      * node & edge annotations written by ``tool_annotate``
      * open & closed episodic learning records (``start_episode`` / ``close_open_episode``)
      * runtime diffusion hypergraph state (``RuntimeHypergraph``)
    """

    def __init__(self, root: Union[str, Path]) -> None:
        self.root = Path(root).resolve()
        self.db_path = self.root / ".evariste" / "knowledge.db"
        self._lock = threading.Lock()
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        if not self._initialized:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS annotations (
                    node_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'agent',
                    confidence REAL NOT NULL DEFAULT 1.0,
                    notes TEXT,
                    updated_at INTEGER NOT NULL,
                    PRIMARY KEY (node_id, label, source)
                );
                CREATE TABLE IF NOT EXISTS edge_annotations (
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    edge_kind TEXT NOT NULL,
                    label TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'agent',
                    confidence REAL NOT NULL DEFAULT 1.0,
                    notes TEXT,
                    updated_at INTEGER NOT NULL,
                    PRIMARY KEY (source_id, target_id, edge_kind, label, source)
                );
                CREATE TABLE IF NOT EXISTS episodes (
                    id TEXT PRIMARY KEY,
                    stream TEXT,
                    query TEXT NOT NULL,
                    predicted_nodes TEXT NOT NULL,
                    changed_nodes TEXT,
                    confidence REAL NOT NULL DEFAULT 0.0,
                    motif TEXT,
                    precision_score REAL,
                    recall_score REAL,
                    status TEXT NOT NULL DEFAULT 'open',
                    created_at INTEGER NOT NULL,
                    closed_at INTEGER
                );
                CREATE TABLE IF NOT EXISTS hypergraph_state (
                    stream TEXT PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                """
            )
            conn.commit()
            self._initialized = True
        return conn

    # ---- Annotations ------------------------------------------------------ #

    def save_annotation(self, ann: Any) -> None:
        from evariste.graph.annotations import EdgeAnnotation
        now = int(time.time())
        with self._lock:
            conn = self._connect()
            try:
                if isinstance(ann, EdgeAnnotation):
                    conn.execute(
                        """INSERT OR REPLACE INTO edge_annotations
                           (source_id, target_id, edge_kind, label, source, confidence, notes, updated_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (ann.source_id, ann.target_id, ann.edge_kind, ann.label,
                         ann.source, float(ann.confidence), ann.notes, now),
                    )
                else:
                    conn.execute(
                        """INSERT OR REPLACE INTO annotations
                           (node_id, label, source, confidence, notes, updated_at)
                           VALUES (?, ?, ?, ?, ?, ?)""",
                        (ann.node_id, ann.label, ann.source, float(ann.confidence), ann.notes, now),
                    )
                conn.commit()
            finally:
                conn.close()

    def delete_annotation(self, node_id: str, label: str, *, source: str = "agent") -> int:
        if not self.db_path.is_file():
            return 0
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "DELETE FROM annotations WHERE node_id = ? AND label = ? AND source = ?",
                    (node_id, label, source),
                )
                conn.commit()
                return cur.rowcount
            finally:
                conn.close()

    def list_annotations(self) -> List[Any]:
        from evariste.graph.annotations import Annotation
        if not self.db_path.is_file():
            return []
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT node_id, label, confidence, source, notes FROM annotations"
                ).fetchall()
                return [
                    Annotation(
                        node_id=r["node_id"],
                        label=r["label"],
                        confidence=float(r["confidence"]),
                        source=r["source"],
                        notes=r["notes"],
                    )
                    for r in rows
                ]
            finally:
                conn.close()

    def list_edge_annotations(self) -> List[Any]:
        from evariste.graph.annotations import EdgeAnnotation
        if not self.db_path.is_file():
            return []
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT source_id, target_id, edge_kind, label, confidence, source, notes FROM edge_annotations"
                ).fetchall()
                return [
                    EdgeAnnotation(
                        source_id=r["source_id"],
                        target_id=r["target_id"],
                        edge_kind=r["edge_kind"],
                        label=r["label"],
                        confidence=float(r["confidence"]),
                        source=r["source"],
                        notes=r["notes"],
                    )
                    for r in rows
                ]
            finally:
                conn.close()

    # ---- Episodes --------------------------------------------------------- #

    def start_episode(
        self,
        *,
        episode_id: str,
        query: str,
        predicted_nodes: Sequence[str],
        confidence: float,
        motif: str,
        stream: Optional[str] = None,
    ) -> None:
        now = int(time.time())
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """INSERT OR REPLACE INTO episodes
                       (id, stream, query, predicted_nodes, confidence, motif, status, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, 'open', ?)""",
                    (episode_id, stream or "", query, json.dumps(list(predicted_nodes)),
                     float(confidence), motif, now),
                )
                conn.commit()
            finally:
                conn.close()

    def close_latest_episode(
        self,
        *,
        changed_nodes: Sequence[str],
        motif: str,
        stream: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.db_path.is_file():
            return None
        now = int(time.time())
        truth_set = set(changed_nodes)
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """SELECT id, predicted_nodes FROM episodes
                       WHERE stream = ? AND status = 'open'
                       ORDER BY created_at DESC LIMIT 1""",
                    (stream or "",),
                ).fetchone()
                if row is None:
                    return None
                preds = json.loads(row["predicted_nodes"] or "[]")
                pred_set = set(preds)
                hits = len(pred_set & truth_set)
                prec = hits / max(1, len(pred_set))
                rec = hits / max(1, len(truth_set))
                conn.execute(
                    """UPDATE episodes
                       SET changed_nodes = ?, motif = ?, precision_score = ?,
                           recall_score = ?, status = 'closed', closed_at = ?
                       WHERE id = ?""",
                    (json.dumps(list(changed_nodes)), motif, prec, rec, now, row["id"]),
                )
                conn.commit()
                return {
                    "id": row["id"],
                    "motif": motif,
                    "changed_nodes": list(changed_nodes),
                    "precision": prec,
                    "recall_rate": rec,
                }
            finally:
                conn.close()

    def list_closed_episodes(self, *, stream: Optional[str] = None, limit: int = 60) -> List[Tuple[str, List[str], Optional[str]]]:
        if not self.db_path.is_file():
            return []
        with self._lock:
            conn = self._connect()
            try:
                if stream:
                    rows = conn.execute(
                        """SELECT query, changed_nodes, motif FROM episodes
                           WHERE status = 'closed' AND stream = ?
                           ORDER BY closed_at DESC LIMIT ?""",
                        (stream, limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """SELECT query, changed_nodes, motif FROM episodes
                           WHERE status = 'closed'
                           ORDER BY closed_at DESC LIMIT ?""",
                        (limit,),
                    ).fetchall()
                out: List[Tuple[str, List[str], Optional[str]]] = []
                for r in rows:
                    try:
                        changed = json.loads(r["changed_nodes"] or "[]")
                    except Exception:
                        changed = []
                    if changed:
                        out.append((str(r["query"]), [str(x) for x in changed], r["motif"]))
                return out
            finally:
                conn.close()

    # ---- Runtime Hypergraph ----------------------------------------------- #

    def save_hypergraph(self, state: Dict[str, Any], *, stream: Optional[str] = None) -> None:
        now = int(time.time())
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """INSERT OR REPLACE INTO hypergraph_state (stream, state_json, updated_at)
                       VALUES (?, ?, ?)""",
                    (stream or "", json.dumps(state), now),
                )
                conn.commit()
            finally:
                conn.close()

    def load_hypergraph(self, *, stream: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if not self.db_path.is_file():
            return None
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT state_json FROM hypergraph_state WHERE stream = ?",
                    (stream or "",),
                ).fetchone()
                if row is None:
                    return None
                return json.loads(row["state_json"])
            finally:
                conn.close()


_LOCAL_STORE_CACHE: Dict[str, LocalKnowledgeStore] = {}


def local_knowledge_store(root: Optional[Union[str, Path]]) -> Optional[LocalKnowledgeStore]:
    """Return a cached :class:`LocalKnowledgeStore` for ``root`` if it is a valid directory."""
    if root is None:
        return None
    p = Path(root)
    if not p.is_dir():
        return None
    key = str(p.resolve())
    store = _LOCAL_STORE_CACHE.get(key)
    if store is None:
        store = LocalKnowledgeStore(p)
        _LOCAL_STORE_CACHE[key] = store
    return store
