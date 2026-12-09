"""Static log-coverage detector."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional

from evariste_core.graph.model import Graph, Node


# A function body longer than this (in source lines) with zero log calls earns a ``silent_hot_path`` gap.
_HOT_LINES: int = 20

# Severity names — kept as module constants so renderers can switch
# on them without string literals.
_SEV_CRITICAL = "critical"
_SEV_WARNING = "warning"
_SEV_INFO = "info"


# Records


@dataclass(frozen=True)
class LogGap:
    """One gap in log coverage."""
    node_id: str
    severity: str                   # "critical" | "warning" | "info"
    reason: str                     # see module docstring for the vocab
    detail: str = ""
    line: Optional[int] = None      # populated for ``swallowed_exception``

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Drop ``line`` when absent so JSON consumers don't need a null-check (same convention as.
        if d.get("line") is None:
            d.pop("line", None)
        return d


# Helpers


def _is_scannable(node: Node) -> bool:
    """A node contributes to coverage iff the scanner populated at least one of its log fields."""
    if node.kind not in ("function", "endpoint"):
        return False
    return node.log_calls is not None or node.except_blocks is not None


def _function_size(node: Node) -> int:
    """Source-line body size — 0 when either endpoint is missing."""
    if node.line is None or node.end_line is None:
        return 0
    return int(node.end_line) - int(node.line) + 1


# Gap detectors


def _detect_swallowed_exceptions(graph: Graph) -> List[LogGap]:
    """Flag every ``except:`` whose ``has_log`` is False."""
    out: List[LogGap] = []
    for node in graph.nodes.values():
        if not _is_scannable(node):
            continue
        for eb in node.except_blocks or []:
            if eb.get("has_log"):
                continue
            out.append(LogGap(
                node_id=node.id,
                severity=_SEV_CRITICAL,
                reason="swallowed_exception",
                detail=(
                    f"except block at line {eb.get('line')} has no log call "
                    f"and no visible re-raise — any exception caught here "
                    f"will vanish without a trace"
                ),
                line=eb.get("line"),
            ))
    return out


def _detect_missing_endpoint_logs(graph: Graph) -> List[LogGap]:
    """Flag every ``endpoint`` with zero log calls."""
    out: List[LogGap] = []
    for node in graph.nodes.values():
        if node.kind != "endpoint":
            continue
        if not _is_scannable(node):
            continue
        if node.log_calls:
            continue
        out.append(LogGap(
            node_id=node.id,
            severity=_SEV_WARNING,
            reason="missing_endpoint_log",
            detail=(
                "HTTP endpoint has zero log calls — "
                "if this is covered by a middleware access log, "
                "annotate it ``logged_via_middleware`` to silence"
            ),
        ))
    return out


def _detect_silent_hot_paths(graph: Graph) -> List[LogGap]:
    """Flag every function with ``size > _HOT_LINES`` and no log calls."""
    out: List[LogGap] = []
    for node in graph.nodes.values():
        if node.kind != "function":
            continue
        if not _is_scannable(node):
            continue
        if node.log_calls:
            continue
        if _function_size(node) <= _HOT_LINES:
            continue
        out.append(LogGap(
            node_id=node.id,
            severity=_SEV_INFO,
            reason="silent_hot_path",
            detail=(
                f"function is {_function_size(node)} lines long with no "
                f"log calls — add at least an entry/exit log, or annotate "
                f"``pure_logic`` if truly log-free by design"
            ),
        ))
    return out


_ALL_GAP_DETECTORS = (
    _detect_swallowed_exceptions,
    _detect_missing_endpoint_logs,
    _detect_silent_hot_paths,
)


# Public API


def derive_log_gaps(graph: Graph) -> List[LogGap]:
    """Run every registered detector and return their union, sorted (severity DESC, node_id ASC, line ASC) so the first N."""
    out: List[LogGap] = []
    for detector in _ALL_GAP_DETECTORS:
        out.extend(detector(graph))

    sev_rank = {_SEV_CRITICAL: 0, _SEV_WARNING: 1, _SEV_INFO: 2}
    out.sort(key=lambda g: (sev_rank.get(g.severity, 3),
                            g.node_id,
                            g.line if g.line is not None else 0))
    return out


def _summarise(graph: Graph, gaps: Iterable[LogGap]) -> Dict[str, Any]:
    """Scalars the report returns at the top level."""
    functions = functions_logged = 0
    endpoints = endpoints_logged = 0
    except_total = except_logged = 0
    level_counts: Counter = Counter()

    for node in graph.nodes.values():
        if not _is_scannable(node):
            continue
        if node.kind == "endpoint":
            endpoints += 1
            if node.log_calls:
                endpoints_logged += 1
        elif node.kind == "function":
            functions += 1
            if node.log_calls:
                functions_logged += 1
        for eb in node.except_blocks or []:
            except_total += 1
            if eb.get("has_log"):
                except_logged += 1
        for lc in node.log_calls or []:
            level_counts[str(lc.get("level") or "unknown")] += 1

    sev_counts: Counter = Counter(g.severity for g in gaps)
    return {
        "functions": functions,
        "functions_logged": functions_logged,
        "endpoints": endpoints,
        "endpoints_logged": endpoints_logged,
        "except_blocks": except_total,
        "except_blocks_logged": except_logged,
        "log_calls_by_level": dict(sorted(level_counts.items())),
        "critical_gaps": int(sev_counts.get(_SEV_CRITICAL, 0)),
        "warning_gaps": int(sev_counts.get(_SEV_WARNING, 0)),
        "info_gaps": int(sev_counts.get(_SEV_INFO, 0)),
    }


def _verdict(summary: Dict[str, Any]) -> str:
    """Collapse the gap scoreboard into one of ``pass|warn|fail``."""
    if summary["critical_gaps"] > 0:
        return "fail"
    if summary["warning_gaps"] > 0 or summary["info_gaps"] > 0:
        return "warn"
    return "pass"


def log_report(
    graph: Graph,
    *,
    scope: Optional[str] = None,
    include_info: bool = True,
) -> Dict[str, Any]:
    """Top-level entry point used by the ``logs`` MCP tool."""
    scoped_graph = _scope_graph(graph, scope)
    gaps = derive_log_gaps(scoped_graph)
    # Summary scoreboard is always computed from the UNFILTERED gap set so the operator can tell "the detector.
    summary = _summarise(scoped_graph, gaps)
    visible = gaps if include_info else [
        g for g in gaps if g.severity != _SEV_INFO
    ]
    return {
        "verdict": _verdict(summary),
        "scope": scope,
        "summary": summary,
        "gaps": [g.to_dict() for g in visible],
    }


def _scope_graph(graph: Graph, scope: Optional[str]) -> Graph:
    """Return either ``graph`` itself (no scope) or a filtered view."""
    if not scope:
        return graph
    view = Graph()
    for nid, node in graph.nodes.items():
        if nid.startswith(scope):
            view.nodes[nid] = node
    return view
