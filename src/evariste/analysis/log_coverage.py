"""Static log-coverage detector.

Takes a :class:`evariste.graph.model.Graph` whose function nodes have
``log_calls`` + ``except_blocks`` populated by :mod:`evariste.scanner.engine`
and returns a structured report that answers one question:

    "Is this project logging enough that something going wrong in
    production would leave a triageable trace?"

Three gap kinds are flagged, in decreasing severity:

* ``swallowed_exception`` — an ``except:`` block that neither logs
  nor re-raises.  Highest signal: an exception caught here will
  vanish without a trace.
* ``missing_endpoint_log`` — an HTTP endpoint handler with zero log
  calls.  HTTP is the project's boundary; silence here means prod
  incidents start with "we don't know what the request even was".
* ``silent_hot_path`` — any function with ``size > _HOT_LINES`` lines
  and zero log calls.  Noisy heuristic (lots of pure-logic helpers
  legitimately don't need to log), surfaced as ``info`` severity so
  callers can filter it out when they want a strict verdict.

Verdict rule (``log_report()['verdict']``):

* ``"pass"``   — zero ``critical``-severity gaps
* ``"warn"``   — some ``warning`` gaps but no ``critical``
* ``"fail"``   — at least one ``critical`` gap

The report is designed to be the single source of truth for
``evariste logs`` (CLI) and the ``logs`` MCP tool, with a shape
stable enough that CI can gate merges on ``verdict == "pass"`` or on
``summary.critical_gaps == 0``.

Why this lives in its own module instead of inside :mod:`.audit`:

:mod:`.audit` is per-file (one path in, one AuditReport out).  Log
coverage is intrinsically whole-graph: an endpoint in ``routes.py``
is "missing a log" only in context of the ``logger`` import that
lives in ``logging_setup.py``.  Keeping the detector graph-wide lets
us compute cross-module facts cheaply and keeps :mod:`.audit`'s
per-file contract clean.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional

from evariste.graph.model import Graph, Node


# A function body longer than this (in source lines) with zero log
# calls earns a ``silent_hot_path`` gap.  The threshold is deliberate:
# below ~15 lines you can usually read the whole thing and reason
# about its behaviour without a trace; above ~20 lines a hidden
# branch is likely and runtime observability starts to pay off.
_HOT_LINES: int = 20

# Severity names — kept as module constants so renderers can switch
# on them without string literals.
_SEV_CRITICAL = "critical"
_SEV_WARNING = "warning"
_SEV_INFO = "info"


# --------------------------------------------------------------------------- #
# Records                                                                     #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LogGap:
    """One gap in log coverage.

    ``reason`` is a short, stable identifier the renderers group on
    and tests pin against (same convention as :class:`.audit.Smell`
    — identifier is contract, message is cosmetic).

    ``detail`` carries human-friendly context (e.g. "except at line
    314 has no log; swallows ValueError silently").  Rendered as-is
    in the ``logs`` tool output.
    """
    node_id: str
    severity: str                   # "critical" | "warning" | "info"
    reason: str                     # see module docstring for the vocab
    detail: str = ""
    line: Optional[int] = None      # populated for ``swallowed_exception``

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Drop ``line`` when absent so JSON consumers don't need a
        # null-check (same convention as :class:`.annotations.Annotation`
        # does for ``notes``).
        if d.get("line") is None:
            d.pop("line", None)
        return d


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def _is_scannable(node: Node) -> bool:
    """A node contributes to coverage iff the scanner populated at
    least one of its log fields.  Nodes from a language whose visitor
    doesn't speak logs yet (TS/Java today) have both fields ``None``
    and are silently skipped — right default for mixed-language scans
    where we don't want to flag every TS endpoint as "no log".
    """
    if node.kind not in ("function", "endpoint"):
        return False
    return node.log_calls is not None or node.except_blocks is not None


def _function_size(node: Node) -> int:
    """Source-line body size — 0 when either endpoint is missing.

    Matches :class:`.audit.FunctionFact.size`: inclusive, 1-indexed,
    ``line`` + ``end_line`` → ``end_line - line + 1``.  Returning 0
    for incomplete metadata makes the ``> _HOT_LINES`` threshold a
    safe no-op (nodes without end_line never trigger).
    """
    if node.line is None or node.end_line is None:
        return 0
    return int(node.end_line) - int(node.line) + 1


# --------------------------------------------------------------------------- #
# Gap detectors                                                               #
# --------------------------------------------------------------------------- #


def _detect_swallowed_exceptions(graph: Graph) -> List[LogGap]:
    """Flag every ``except:`` whose ``has_log`` is False.

    One gap per handler — same qname gets listed multiple times when
    multiple except blocks are bare, which is the right behaviour (an
    operator triaging the report wants line numbers, not a summary).
    """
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
    """Flag every ``endpoint`` with zero log calls.

    Endpoints are the project's HTTP boundary.  An unlogged endpoint
    means a prod incident starts with "we don't know what request
    came in" — the single easiest observability win.  Rated
    ``warning`` not ``critical`` because many teams log via a central
    middleware (an access log) rather than inside each handler; the
    detector can't see middleware wiring, so this is advisory.
    """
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
    """Flag every function with ``size > _HOT_LINES`` and no log calls.

    Noisy by design — many legitimate pure-logic helpers are long and
    don't need observability.  Severity is ``info`` so a strict
    verdict ignores it (``verdict`` is driven by ``critical`` + the
    ``warning`` endpoint check, not this one).
    """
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


# --------------------------------------------------------------------------- #
# Public API                                                                  #
# --------------------------------------------------------------------------- #


def derive_log_gaps(graph: Graph) -> List[LogGap]:
    """Run every registered detector and return their union, sorted
    (severity DESC, node_id ASC, line ASC) so the first N results are
    the most important ones.

    Deterministic across runs — same input yields the same list in
    the same order.  Important for CI gating and for diffable
    snapshots in tests.
    """
    out: List[LogGap] = []
    for detector in _ALL_GAP_DETECTORS:
        out.extend(detector(graph))

    sev_rank = {_SEV_CRITICAL: 0, _SEV_WARNING: 1, _SEV_INFO: 2}
    out.sort(key=lambda g: (sev_rank.get(g.severity, 3),
                            g.node_id,
                            g.line if g.line is not None else 0))
    return out


def _summarise(graph: Graph, gaps: Iterable[LogGap]) -> Dict[str, Any]:
    """Scalars the report returns at the top level.

    * ``functions`` / ``functions_logged`` — denominator + numerator
      for coverage %.  Only counts scannable (= Python today) nodes
      so TS/Java noise doesn't drag the number down.
    * ``endpoints`` / ``endpoints_logged`` — same, scoped to the
      HTTP boundary.
    * ``except_blocks`` / ``except_blocks_logged`` — the key
      exception-triage number.
    * ``log_calls_by_level`` — the histogram the audit tool already
      ships at per-file granularity, aggregated graph-wide.
    * ``critical_gaps`` / ``warning_gaps`` / ``info_gaps`` — scoreboard.
    """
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
    """Collapse the gap scoreboard into one of ``pass|warn|fail``.

    * ``fail`` as soon as there's ONE ``critical`` gap — a single
      swallowed exception is enough for CI red.
    * ``warn`` when the only issues are ``warning`` / ``info``.
    * ``pass`` otherwise.
    """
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
    """Top-level entry point used by the ``logs`` MCP tool.

    ``scope`` restricts both the gap scan and the summary to nodes
    whose id starts with the given qname prefix — the same selector
    convention :func:`.mcp._tool_arg_discrepancies` uses for
    ``mismatch``.  ``None`` means whole graph.

    ``include_info`` controls whether ``silent_hot_path`` gaps are
    returned.  Strict CI invocations set it to ``False`` so the
    noisiest category doesn't dominate the output.
    """
    scoped_graph = _scope_graph(graph, scope)
    gaps = derive_log_gaps(scoped_graph)
    # Summary scoreboard is always computed from the UNFILTERED gap
    # set so the operator can tell "the detector found N info gaps
    # but strict mode hid them" from "there weren't any to begin with".
    # The returned ``gaps`` list, below, is the filtered one.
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
    """Return either ``graph`` itself (no scope) or a filtered view.

    We can't share the graph instance when scoping — the summary
    pass walks ``graph.nodes.values()`` and we don't want the full
    list — so we build a lightweight view.  Edges don't matter here
    (all detectors are node-local), so we skip copying them.
    """
    if not scope:
        return graph
    view = Graph()
    for nid, node in graph.nodes.items():
        if nid.startswith(scope):
            view.nodes[nid] = node
    return view
