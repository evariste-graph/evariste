"""Dynamic runtime hypergraph and Bayesian static-to-runtime diffusion operator.

Captures how execution, structural data keys, and exceptions diffuse across
graph nodes at runtime (zero-SDK via ``sys.monitoring`` or ``EventStore``),
and propagates query seed impulses across the resulting transition operator.
"""
from __future__ import annotations

import math
import os
import sys
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from evariste.graph.model import Graph

_DIFFUSION_EDGE_KINDS = frozenset({"call", "calls_http", "reads", "writes"})
_ERROR_QUERY_WORDS = frozenset({
    "bug", "error", "errors", "exception", "fail", "fails", "failed",
    "failing", "crash", "crashes", "broken", "fix", "traceback", "500",
})
_MAX_SHAPE_KEYS = 12


@dataclass
class RuntimeHypergraph:
    """Empirical co-activation hyperedges and directed transitions on a code graph."""

    total_runs: int = 0
    edge_counts: Dict[Tuple[str, str], int] = field(default_factory=dict)
    edge_errors: Dict[Tuple[str, str], int] = field(default_factory=dict)
    edge_df: Dict[Tuple[str, str], int] = field(default_factory=dict)
    edge_shapes: Dict[Tuple[str, str], Set[str]] = field(default_factory=dict)
    node_df: Dict[str, int] = field(default_factory=dict)

    def record_hyperedge(
        self,
        transitions: Sequence[Tuple[str, str]],
        *,
        error_edges: Iterable[Tuple[str, str]] = (),
        shapes: Optional[Dict[Tuple[str, str], Iterable[str]]] = None,
    ) -> None:
        """Fold one execution cascade (request or test run) into the hypergraph."""
        if not transitions:
            return
        self.total_runs += 1
        seen_edges: Set[Tuple[str, str]] = set()
        seen_nodes: Set[str] = set()
        for src, tgt in transitions:
            if not src or not tgt or src == tgt:
                continue
            pair = (src, tgt)
            self.edge_counts[pair] = self.edge_counts.get(pair, 0) + 1
            seen_edges.add(pair)
            seen_nodes.add(src)
            seen_nodes.add(tgt)
        for pair in seen_edges:
            self.edge_df[pair] = self.edge_df.get(pair, 0) + 1
        for nid in seen_nodes:
            self.node_df[nid] = self.node_df.get(nid, 0) + 1
        for src, tgt in error_edges:
            if src and tgt and src != tgt:
                pair = (src, tgt)
                self.edge_errors[pair] = self.edge_errors.get(pair, 0) + 1
        if shapes:
            for pair, keys in shapes.items():
                if pair[0] and pair[1] and pair[0] != pair[1]:
                    bucket = self.edge_shapes.setdefault(pair, set())
                    for key in keys:
                        if len(bucket) >= _MAX_SHAPE_KEYS:
                            break
                        bucket.add(str(key)[:48])

    def to_state(self) -> Dict[str, Any]:
        """Compact JSON-serializable state for server-side DB storage."""
        edges_out: Dict[str, Any] = {}
        for (src, tgt), count in self.edge_counts.items():
            key = f"{src}\t{tgt}"
            row: Dict[str, Any] = {"c": count, "df": self.edge_df.get((src, tgt), 1)}
            err = self.edge_errors.get((src, tgt), 0)
            if err:
                row["e"] = err
            shp = self.edge_shapes.get((src, tgt))
            if shp:
                row["k"] = sorted(shp)
            edges_out[key] = row
        return {
            "total_runs": self.total_runs,
            "edges": edges_out,
            "node_df": dict(self.node_df),
        }

    @classmethod
    def from_state(cls, raw: Optional[Dict[str, Any]]) -> "RuntimeHypergraph":
        hg = cls()
        if not raw or not isinstance(raw, dict):
            return hg
        hg.total_runs = int(raw.get("total_runs") or 0)
        for key, row in (raw.get("edges") or {}).items():
            if "\t" not in key or not isinstance(row, dict):
                continue
            src, tgt = key.split("\t", 1)
            pair = (src, tgt)
            hg.edge_counts[pair] = int(row.get("c") or 1)
            hg.edge_df[pair] = int(row.get("df") or 1)
            if row.get("e"):
                hg.edge_errors[pair] = int(row["e"])
            if row.get("k"):
                hg.edge_shapes[pair] = {str(x) for x in row["k"][:_MAX_SHAPE_KEYS]}
        for nid, df in (raw.get("node_df") or {}).items():
            hg.node_df[str(nid)] = int(df)
        return hg

    def ingest_events(self, events: Sequence[Dict[str, Any]], graph: Optional[Graph] = None) -> int:
        """Fold ``EventStore`` or ``MonitoringTracer`` batches into hyperedges."""
        if not events:
            return 0
        qmap = _qname_resolver(graph)
        ingested = 0
        by_id: Dict[Any, str] = {}
        transitions: List[Tuple[str, str]] = []
        err_edges: List[Tuple[str, str]] = []
        shapes: Dict[Tuple[str, str], Set[str]] = {}
        parent_of: Dict[Any, Any] = {}

        for ev in events:
            if not isinstance(ev, dict):
                continue
            kind = ev.get("type")
            if kind == "diffusion":
                ingested += self._ingest_diffusion_frame(ev, qmap)
                continue
            if kind == "call":
                cid = ev.get("id")
                nid = qmap(str(ev.get("qname") or ""))
                if cid is not None and nid:
                    by_id[cid] = nid
                    pid = ev.get("parent")
                    parent_of[cid] = pid
                    caller = by_id.get(pid) if pid is not None else None
                    if caller and caller != nid:
                        transitions.append((caller, nid))
                        args = ev.get("args")
                        if isinstance(args, dict) and args:
                            shapes.setdefault((caller, nid), set()).update(
                                str(k) for k in list(args.keys())[:_MAX_SHAPE_KEYS]
                            )
            elif kind == "return":
                cid = ev.get("id")
                if ev.get("error") and cid in by_id:
                    pid = ev.get("parent", parent_of.get(cid))
                    caller = by_id.get(pid) if pid is not None else None
                    if caller:
                        err_edges.append((caller, by_id[cid]))
                if ev.get("parent") is None and transitions:
                    self.record_hyperedge(transitions, error_edges=err_edges, shapes=shapes)
                    transitions, err_edges, shapes = [], [], {}
                    ingested += 1

        if transitions:
            self.record_hyperedge(transitions, error_edges=err_edges, shapes=shapes)
            ingested += 1
        return ingested

    def _ingest_diffusion_frame(self, ev: Dict[str, Any], qmap: Callable[[str], str]) -> int:
        raw_trans = ev.get("transitions") or []
        trans: List[Tuple[str, str]] = []
        errs: List[Tuple[str, str]] = []
        shapes: Dict[Tuple[str, str], Set[str]] = {}
        for item in raw_trans:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            src, tgt = qmap(str(item[0])), qmap(str(item[1]))
            if not src or not tgt or src == tgt:
                continue
            trans.append((src, tgt))
            if len(item) >= 3 and item[2]:
                errs.append((src, tgt))
            if len(item) >= 4 and isinstance(item[3], list) and item[3]:
                shapes.setdefault((src, tgt), set()).update(str(k) for k in item[3][:_MAX_SHAPE_KEYS])
        if not trans:
            return 0
        self.record_hyperedge(trans, error_edges=errs, shapes=shapes)
        return 1


def _qname_resolver(graph: Optional[Graph]) -> Callable[[str], str]:
    if graph is None or not graph.nodes:
        return lambda q: q
    suffix_map: Dict[str, str] = {}
    for nid in graph.nodes:
        if "::" in nid:
            suffix_map.setdefault(nid.split("::", 1)[1], nid)
    def resolve(qname: str) -> str:
        if not qname:
            return ""
        if qname in graph.nodes:
            return qname
        return suffix_map.get(qname, "")
    return resolve


def _static_prior_adj(graph: Graph) -> Dict[str, Dict[str, float]]:
    sig = (getattr(graph, "_mutation_version", 0), len(graph.nodes), len(graph.edges))
    cached = getattr(graph, "_prior_adj_cache", None)
    if cached is not None and cached[0] == sig:
        return cached[1]

    in_deg: Dict[str, int] = {}
    raw_adj: Dict[str, Dict[str, float]] = {}
    for edge in graph.edges:
        if edge.kind not in _DIFFUSION_EDGE_KINDS:
            continue
        if edge.source not in graph.nodes or edge.target not in graph.nodes:
            continue
        in_deg[edge.target] = in_deg.get(edge.target, 0) + 1
        base_w = 1.6 if edge.kind == "calls_http" else (1.2 if edge.kind in ("reads", "writes") else 1.0)
        raw_adj.setdefault(edge.source, {})[edge.target] = max(
            raw_adj.get(edge.source, {}).get(edge.target, 0.0), base_w
        )
        # Coupling also flows upstream to callers/fetchers with damped symmetry
        back_w = 1.4 if edge.kind == "calls_http" else 0.55
        raw_adj.setdefault(edge.target, {})[edge.source] = max(
            raw_adj.get(edge.target, {}).get(edge.source, 0.0), back_w
        )

    prior: Dict[str, Dict[str, float]] = {}
    for src, targets in raw_adj.items():
        weighted = {
            tgt: w / math.log(2.0 + in_deg.get(tgt, 0))
            for tgt, w in targets.items()
        }
        total = sum(weighted.values())
        if total > 0:
            prior[src] = {tgt: val / total for tgt, val in weighted.items()}
    try:
        graph._prior_adj_cache = (sig, prior)
    except AttributeError:
        pass
    return prior


def diffuse(
    graph: Graph,
    seeds: Dict[str, float],
    *,
    hypergraph: Optional[RuntimeHypergraph] = None,
    query_tokens: Iterable[str] = (),
    alpha: float = 0.22,
    steps: int = 6,
    prior_kappa: float = 2.0,
) -> Dict[str, float]:
    """Propagate ``seeds`` across the Bayesian static-to-runtime operator.

    Uses a cached static prior and computes blended transition rows lazily
    only for nodes visited on the local diffusion frontier (``mass >= 1e-6``).
    Returns stationary diffusion mass per node id (summing to ~1.0).
    """
    valid_seeds = {nid: float(w) for nid, w in seeds.items() if nid in graph.nodes and w > 0}
    if not valid_seeds:
        return {}
    seed_sum = sum(valid_seeds.values())
    p0 = {nid: w / seed_sum for nid, w in valid_seeds.items()}

    prior = _static_prior_adj(graph)
    q_set = {t.lower() for t in query_tokens if t}
    wants_error = bool(q_set & _ERROR_QUERY_WORDS)

    rt_adj: Dict[str, Dict[str, float]] = {}
    if hypergraph is not None and hypergraph.edge_counts:
        runs = max(1, hypergraph.total_runs)
        for (src, tgt), cnt in hypergraph.edge_counts.items():
            if src not in graph.nodes or tgt not in graph.nodes:
                continue
            df = hypergraph.edge_df.get((src, tgt), 1)
            ihf = math.log(1.0 + (runs + 1.0) / (df + 0.5))
            weight = float(cnt) * ihf
            keys = hypergraph.edge_shapes.get((src, tgt))
            if keys and any(k.lower() in q_set for k in keys):
                weight *= 1.75
            errs = hypergraph.edge_errors.get((src, tgt), 0)
            if wants_error and errs > 0:
                weight *= 2.0
            rt_adj.setdefault(src, {})[tgt] = rt_adj.get(src, {}).get(tgt, 0.0) + weight
            back_scale = 1.5 if (wants_error and errs > 0) else 0.65
            rt_adj.setdefault(tgt, {})[src] = rt_adj.get(tgt, {}).get(src, 0.0) + weight * back_scale

    # Local-horizon lazy transition cache: only blend rows for nodes actually
    # reached from the seeds within ``steps`` hops.
    transition_cache: Dict[str, Optional[Dict[str, float]]] = {}

    def _row_for(src: str) -> Optional[Dict[str, float]]:
        if src in transition_cache:
            return transition_cache[src]
        p_row = prior.get(src)
        r_row = rt_adj.get(src)
        if not p_row and not r_row:
            transition_cache[src] = None
            return None
        if not r_row:
            transition_cache[src] = p_row
            return p_row
        p_row = p_row or {}
        r_sum = sum(r_row.values())
        denom = prior_kappa + r_sum
        merged: Dict[str, float] = {}
        for tgt in set(p_row) | set(r_row):
            merged[tgt] = (prior_kappa * p_row.get(tgt, 0.0) + r_row.get(tgt, 0.0)) / denom
        norm = sum(merged.values())
        row = {t: v / norm for t, v in merged.items()} if norm > 0 else None
        transition_cache[src] = row
        return row

    vec = dict(p0)
    for _ in range(max(1, steps)):
        nxt: Dict[str, float] = {nid: alpha * w for nid, w in p0.items()}
        for src, mass in vec.items():
            if mass < 1e-6:
                continue
            row = _row_for(src)
            if not row:
                nxt[src] = nxt.get(src, 0.0) + (1.0 - alpha) * mass
                continue
            carry = (1.0 - alpha) * mass
            for tgt, prob in row.items():
                nxt[tgt] = nxt.get(tgt, 0.0) + carry * prob
        vec = nxt

    total = sum(vec.values())
    if total <= 0:
        return p0
    return {nid: val / total for nid, val in vec.items() if val >= 1e-5}


class MonitoringTracer:
    """Zero-SDK in-memory runtime hypergraph tracer using PEP 669 ``sys.monitoring``.

    Maps ``(realpath(file), firstlineno) -> node_id`` directly from a ``Graph``
    without modifying or importing anything in user source files.
    """

    def __init__(self, graph: Graph) -> None:
        self.hypergraph = RuntimeHypergraph()
        self._line_map: Dict[Tuple[str, int], str] = {}
        self._tracked_files: Set[str] = set()
        for nid, node in graph.nodes.items():
            if node.file and node.line and node.kind in ("function", "endpoint"):
                ln = int(node.line)
                rp = os.path.realpath(node.file)
                self._line_map[(node.file, ln)] = nid
                self._line_map[(rp, ln)] = nid
                self._tracked_files.add(node.file)
                self._tracked_files.add(rp)
        self._code_nid: Dict[Any, str] = {}
        self._local = threading.local()
        self._frames_out: List[Dict[str, Any]] = []
        self._tool_id: Optional[int] = None
        self._prev_profile: Any = None
        self._active = False

    def _stack(self) -> List[str]:
        stk = getattr(self._local, "stack", None)
        if stk is None:
            stk = []
            self._local.stack = stk
        return stk

    def _run_buf(self) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], Dict[Tuple[str, str], Set[str]]]:
        buf = getattr(self._local, "buf", None)
        if buf is None:
            buf = ([], [], {})
            self._local.buf = buf
        return buf

    @staticmethod
    def _extract_frame_keys(code: Any, frame: Optional[Any] = None) -> List[str]:
        keys: List[str] = []
        nargs = getattr(code, "co_argcount", 0) + getattr(code, "co_kwonlyargcount", 0)
        for name in (getattr(code, "co_varnames", ()) or ())[:nargs]:
            if name not in ("self", "cls"):
                keys.append(name)
                if frame is not None and len(keys) < _MAX_SHAPE_KEYS:
                    val = frame.f_locals.get(name)
                    if isinstance(val, dict):
                        keys.extend(str(k) for k in list(val.keys())[:4])
        return keys[:_MAX_SHAPE_KEYS]

    def _resolve_code(self, code: Any) -> Optional[str]:
        nid = self._code_nid.get(code)
        if nid is not None:
            return nid
        fname = getattr(code, "co_filename", "")
        if not fname or fname.startswith("<"):
            return None
        if fname not in self._tracked_files:
            rp = os.path.realpath(fname)
            if rp not in self._tracked_files:
                return None
            fname = rp
        nid = self._line_map.get((fname, int(getattr(code, "co_firstlineno", 0))))
        if nid:
            self._code_nid[code] = nid
        return nid

    def _on_start(self, code: Any, frame: Optional[Any] = None) -> Optional[str]:
        nid = self._resolve_code(code)
        if not nid:
            return None
        stk = self._stack()
        trans, _errs, shapes = self._run_buf()
        if stk and stk[-1] != nid:
            pair = (stk[-1], nid)
            trans.append(pair)
            keys = self._extract_frame_keys(code, frame)
            if keys:
                shapes.setdefault(pair, set()).update(keys)
        stk.append(nid)
        return nid

    def _on_return(self, code: Any) -> bool:
        nid = self._code_nid.get(code) or self._resolve_code(code)
        if not nid:
            return False
        stk = self._stack()
        if stk and stk[-1] == nid:
            stk.pop()
        if not stk:
            trans, errs, shapes = self._run_buf()
            if trans:
                self.hypergraph.record_hyperedge(trans, error_edges=errs, shapes=shapes)
                err_set = set(errs)
                self._frames_out.append({
                    "type": "diffusion",
                    "transitions": [
                        [u, v, (u, v) in err_set, sorted(shapes.get((u, v), ()))]
                        for u, v in trans
                    ],
                })
            self._local.buf = ([], [], {})
        return True

    def _on_raise(self, code: Any) -> None:
        nid = self._code_nid.get(code) or self._resolve_code(code)
        stk = self._stack()
        if nid and len(stk) >= 2 and stk[-1] == nid:
            _trans, errs, _shapes = self._run_buf()
            errs.append((stk[-2], nid))

    def __enter__(self) -> "MonitoringTracer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def start(self) -> None:
        if self._active:
            return
        mon = getattr(sys, "monitoring", None)
        if mon is not None:
            for tid in range(2, 6):
                if mon.get_tool(tid) is None:
                    self._tool_id = tid
                    break
            if self._tool_id is not None:
                tid = self._tool_id
                mon.use_tool_id(tid, "evariste_diffusion")
                ev = mon.events
                disable = mon.DISABLE

                def _mon_start(code: Any, _offset: int) -> Any:
                    return disable if self._on_start(code) is None else None

                def _mon_return(code: Any, _offset: int, _ret: Any) -> Any:
                    return None if self._on_return(code) else disable

                mon.register_callback(tid, ev.PY_START, _mon_start)
                mon.register_callback(tid, ev.PY_RETURN, _mon_return)
                mon.register_callback(tid, ev.PY_UNWIND, lambda c, _o, _e: self._on_raise_unwind(c))
                mon.set_events(tid, ev.PY_START | ev.PY_RETURN | ev.PY_UNWIND)
                self._active = True
                return
        self._prev_profile = sys.gettrace()
        sys.settrace(self._trace_hook)
        self._active = True

    def _on_raise_unwind(self, code: Any) -> None:
        self._on_raise(code)
        self._on_return(code)

    def _trace_hook(self, frame: Any, event: str, _arg: Any) -> Any:
        if event == "call":
            if self._on_start(frame.f_code, frame) is None:
                return None
            frame.f_trace_lines = False
            return self._trace_hook
        if event == "exception":
            self._on_raise(frame.f_code)
            return self._trace_hook
        if event == "return":
            self._on_return(frame.f_code)
        return self._trace_hook

    def stop(self) -> None:
        if not self._active:
            return
        self._active = False
        mon = getattr(sys, "monitoring", None)
        if mon is not None and self._tool_id is not None:
            tid = self._tool_id
            mon.set_events(tid, 0)
            mon.register_callback(tid, mon.events.PY_START, None)
            mon.register_callback(tid, mon.events.PY_RETURN, None)
            mon.register_callback(tid, mon.events.PY_UNWIND, None)
            mon.free_tool_id(tid)
            self._tool_id = None
            return
        sys.settrace(self._prev_profile)
        self._prev_profile = None

    def drain_event_batch(self) -> List[Dict[str, Any]]:
        """Drain compact anonymous diffusion frames ready for ``POST /v1/events``."""
        out = list(self._frames_out)
        self._frames_out.clear()
        return out
