"""Static log-coverage detector + ``logs`` MCP tool.

Three concerns, three groups:

1. The AST walker in :mod:`evariste.scanner.engine` correctly tags functions
   with ``log_calls`` + ``except_blocks``.
2. :mod:`evariste.analysis.log_coverage` turns those into the right gaps with
   the right severities (and the verdict stays stable).
3. The ``logs`` MCP tool wires them together end-to-end and honours
   ``scope`` / ``strict`` / ``limit``.
"""
from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Dict, List

import pytest

from evariste.analysis import log_coverage
from evariste.graph.model import Graph, Node
from evariste.mcp.context import Context
from evariste.mcp.tools.analysis import tool_logs
from evariste.scanner.engine import scan


# --------------------------------------------------------------------------- #
# Scanner integration — ast walker populates the new Node fields              #
# --------------------------------------------------------------------------- #


def _scan_tmp(tmp_path: Path, name: str, src: str) -> Graph:
    """Write ``src`` to ``tmp_path/name`` and return the fresh graph.

    Each call gets its own ``Graph()`` so tests don't leak nodes into
    the module-level :data:`evariste.graph.model.GRAPH` singleton via the
    orchestrator's default-arg trick.
    """
    (tmp_path / name).write_text(textwrap.dedent(src), encoding="utf-8")
    g = Graph()
    scan(str(tmp_path), graph=g)
    return g


def _fn(graph: Graph, qname_suffix: str) -> Node:
    """Pick the first node whose id ends with ``qname_suffix``.

    The module qname depends on where pytest put the tmpdir, which is
    noisy; this helper lets tests pin on the *bare* function name
    without caring about the prefix.
    """
    hits = [n for nid, n in graph.nodes.items() if nid.endswith(qname_suffix)]
    assert hits, f"no node ends with {qname_suffix!r} in graph"
    return hits[0]


def test_scanner_tags_logger_calls_with_level_and_in_except(tmp_path: Path) -> None:
    """logger.info / logger.error are classified with their level;
    the one inside ``except:`` has ``in_except=True``."""
    g = _scan_tmp(tmp_path, "svc.py", """
        import logging
        logger = logging.getLogger(__name__)

        def do_work(payload):
            logger.info("start")
            try:
                process(payload)
            except ValueError as e:
                logger.error("boom: %s", e)
                raise
    """)
    node = _fn(g, ".do_work")
    assert node.log_calls is not None
    levels = [(c["level"], c["in_except"]) for c in node.log_calls]
    assert ("info", False) in levels
    assert ("error", True) in levels


def test_scanner_detects_bare_except_as_no_log(tmp_path: Path) -> None:
    """An ``except:`` block that neither logs nor shows a log call
    marks ``has_log=False`` — the data the swallowed-exception gap
    detector depends on."""
    g = _scan_tmp(tmp_path, "swallow.py", """
        def eat_it():
            try:
                dangerous()
            except Exception:
                pass
    """)
    node = _fn(g, ".eat_it")
    assert node.except_blocks is not None
    assert len(node.except_blocks) == 1
    assert node.except_blocks[0]["has_log"] is False


def test_scanner_normalises_warn_to_warning(tmp_path: Path) -> None:
    """``.warn()`` is the legacy spelling; we normalise so the
    histogram and gap detectors don't fork on vocabulary."""
    g = _scan_tmp(tmp_path, "legacy.py", """
        import logging
        log = logging.getLogger(__name__)

        def warn_only():
            log.warn("hey")
    """)
    node = _fn(g, ".warn_only")
    assert node.log_calls is not None
    assert node.log_calls[0]["level"] == "warning"


def test_scanner_handles_self_dot_logger(tmp_path: Path) -> None:
    """``self.logger.info(...)`` and ``self._log.debug(...)`` resolve
    through the receiver-chain heuristic (left root = ``self``,
    middle hop = conventional logger name)."""
    g = _scan_tmp(tmp_path, "cls.py", """
        class Service:
            def __init__(self):
                self.logger = None
            def do(self):
                self.logger.info("hi")
            def do_private(self):
                self._log.debug("x")
    """)
    assert _fn(g, "Service.do").log_calls[0]["level"] == "info"
    assert _fn(g, "Service.do_private").log_calls[0]["level"] == "debug"


def test_scanner_ignores_lookalikes_on_random_objects(tmp_path: Path) -> None:
    """``user.info(...)`` on a non-logger object must NOT be counted —
    that's how coverage % gets corrupted by false positives."""
    g = _scan_tmp(tmp_path, "nope.py", """
        def pull(user):
            return user.info()
    """)
    node = _fn(g, ".pull")
    # Function has no log calls — field is None (keeps the Node small).
    assert node.log_calls is None


def test_scanner_classifies_print_as_weak_coverage(tmp_path: Path) -> None:
    """``print()`` is treated as a log level so the hot-path gap
    doesn't fire on a function that at least prints something."""
    g = _scan_tmp(tmp_path, "weak.py", """
        def chatty():
            print("hello")
    """)
    node = _fn(g, ".chatty")
    assert node.log_calls is not None
    assert node.log_calls[0]["level"] == "print"


def test_scanner_does_not_attribute_nested_fn_logs_to_parent(
    tmp_path: Path,
) -> None:
    """A log call inside a nested ``def`` is the nested fn's log, not
    the parent's. Essential: without this the parent falsely passes
    coverage because of a child's work."""
    g = _scan_tmp(tmp_path, "nested.py", """
        def outer():
            def inner():
                logger.info("in inner")
            return inner
    """)
    outer = _fn(g, ".outer")
    inner = _fn(g, ".outer.inner")
    assert outer.log_calls is None
    assert inner.log_calls is not None
    assert inner.log_calls[0]["level"] == "info"


# --------------------------------------------------------------------------- #
# Gap detectors — pure functions over Graph                                   #
# --------------------------------------------------------------------------- #


def _node(**kw) -> Node:
    """Factory with sane defaults so tests only have to spell out the
    fields they care about."""
    kw.setdefault("label", kw["id"].rsplit(".", 1)[-1])
    kw.setdefault("kind", "function")
    kw.setdefault("file", "/tmp/f.py")
    kw.setdefault("line", 1)
    kw.setdefault("end_line", 5)
    return Node(**kw)


def test_swallowed_exception_is_critical() -> None:
    """One silent except: → exactly one critical gap."""
    g = Graph()
    g.nodes["m.f"] = _node(
        id="m.f",
        log_calls=None,
        except_blocks=[{"line": 10, "end_line": 12, "has_log": False}],
    )
    gaps = log_coverage.derive_log_gaps(g)
    assert len(gaps) == 1
    assert gaps[0].reason == "swallowed_exception"
    assert gaps[0].severity == "critical"
    assert gaps[0].line == 10


def test_except_with_log_does_not_trigger() -> None:
    """``has_log=True`` means the detector trusts the walker — no
    second-guessing based on log level."""
    g = Graph()
    g.nodes["m.f"] = _node(
        id="m.f",
        log_calls=[{"line": 11, "level": "error", "in_except": True}],
        except_blocks=[{"line": 10, "end_line": 12, "has_log": True}],
    )
    gaps = log_coverage.derive_log_gaps(g)
    assert gaps == []


def test_endpoint_without_logs_is_warning() -> None:
    """Endpoints get flagged even when short — HTTP boundary matters."""
    g = Graph()
    g.nodes["m.ep"] = _node(
        id="m.ep", kind="endpoint", route="GET /x",
        log_calls=None, except_blocks=[],  # scannable (empty list != None)
    )
    gaps = log_coverage.derive_log_gaps(g)
    assert len(gaps) == 1
    assert gaps[0].reason == "missing_endpoint_log"
    assert gaps[0].severity == "warning"


def test_short_function_with_no_log_is_not_flagged() -> None:
    """Below the hot-path threshold a silent function is fine."""
    g = Graph()
    g.nodes["m.tiny"] = _node(
        id="m.tiny", line=1, end_line=5,
        log_calls=None, except_blocks=[],
    )
    gaps = log_coverage.derive_log_gaps(g)
    assert gaps == []


def test_long_silent_function_is_info() -> None:
    """Above the hot-path threshold → ``silent_hot_path`` info gap."""
    g = Graph()
    g.nodes["m.big"] = _node(
        id="m.big", line=1, end_line=50,
        log_calls=None, except_blocks=[],
    )
    gaps = log_coverage.derive_log_gaps(g)
    assert len(gaps) == 1
    assert gaps[0].reason == "silent_hot_path"
    assert gaps[0].severity == "info"


def test_gaps_sorted_critical_first() -> None:
    """Sort order is severity DESC, so ``gaps[0]`` is always the
    worst thing in the project — useful for alerting."""
    g = Graph()
    g.nodes["m.bigsilent"] = _node(
        id="m.bigsilent", line=1, end_line=50,
        log_calls=None, except_blocks=[],
    )
    g.nodes["m.swallow"] = _node(
        id="m.swallow",
        log_calls=None,
        except_blocks=[{"line": 2, "end_line": 3, "has_log": False}],
    )
    g.nodes["m.endpoint"] = _node(
        id="m.endpoint", kind="endpoint", route="GET /x",
        log_calls=None, except_blocks=[],
    )
    gaps = log_coverage.derive_log_gaps(g)
    sevs = [g.severity for g in gaps]
    # critical before warning before info — strictly non-decreasing rank.
    rank = {"critical": 0, "warning": 1, "info": 2}
    assert sevs == sorted(sevs, key=rank.__getitem__)
    assert sevs[0] == "critical"


# --------------------------------------------------------------------------- #
# Report + verdict                                                             #
# --------------------------------------------------------------------------- #


def test_report_pass_when_no_gaps() -> None:
    """Empty graph → ``pass`` (vacuously). Guards against the detector
    emitting phantom gaps when it has nothing to look at."""
    report = log_coverage.log_report(Graph())
    assert report["verdict"] == "pass"
    assert report["gaps"] == []
    assert report["summary"]["critical_gaps"] == 0


def test_report_fail_on_single_swallow() -> None:
    """One critical gap is enough to fail — the stricter the better
    for CI gating."""
    g = Graph()
    g.nodes["m.f"] = _node(
        id="m.f",
        log_calls=None,
        except_blocks=[{"line": 10, "end_line": 11, "has_log": False}],
    )
    report = log_coverage.log_report(g)
    assert report["verdict"] == "fail"
    assert report["summary"]["critical_gaps"] == 1


def test_report_warn_on_warning_only() -> None:
    """Only an unlogged endpoint — no critical, no info required."""
    g = Graph()
    g.nodes["m.ep"] = _node(
        id="m.ep", kind="endpoint", route="GET /x",
        log_calls=None, except_blocks=[],
    )
    report = log_coverage.log_report(g)
    assert report["verdict"] == "warn"


def test_report_scope_filter_restricts_both_summary_and_gaps() -> None:
    """Scoped call: only nodes under ``m.auth`` contribute to summary
    AND gaps. Separate prefix must disappear entirely."""
    g = Graph()
    g.nodes["m.auth.login"] = _node(
        id="m.auth.login",
        log_calls=None,
        except_blocks=[{"line": 1, "end_line": 2, "has_log": False}],
    )
    g.nodes["m.billing.charge"] = _node(
        id="m.billing.charge",
        log_calls=None,
        except_blocks=[{"line": 1, "end_line": 2, "has_log": False}],
    )
    rpt = log_coverage.log_report(g, scope="m.auth")
    assert len(rpt["gaps"]) == 1
    assert rpt["gaps"][0]["node_id"] == "m.auth.login"


def test_report_strict_drops_info_gaps() -> None:
    """CI-ready mode: ``include_info=False`` hides ``silent_hot_path``.
    Verdict stays ``warn`` because info never affects it."""
    g = Graph()
    g.nodes["m.big"] = _node(
        id="m.big", line=1, end_line=50,
        log_calls=None, except_blocks=[],
    )
    rpt = log_coverage.log_report(g, include_info=False)
    assert rpt["gaps"] == []
    # Summary scoreboard still records the info gap count — only the
    # returned list is filtered.  Keeps "what's left" and "what we hid"
    # separable for the operator.
    assert rpt["summary"]["info_gaps"] == 1


def test_log_level_histogram_aggregates_graph_wide() -> None:
    """``summary.log_calls_by_level`` sums across every scanned
    function.  This is the metric a CI gate can diff over time."""
    g = Graph()
    g.nodes["m.a"] = _node(
        id="m.a",
        log_calls=[
            {"line": 1, "level": "info", "in_except": False},
            {"line": 2, "level": "info", "in_except": False},
        ],
        except_blocks=[],
    )
    g.nodes["m.b"] = _node(
        id="m.b",
        log_calls=[{"line": 1, "level": "error", "in_except": True}],
        except_blocks=[{"line": 1, "end_line": 2, "has_log": True}],
    )
    rpt = log_coverage.log_report(g)
    assert rpt["summary"]["log_calls_by_level"] == {"error": 1, "info": 2}


# --------------------------------------------------------------------------- #
# ``logs`` MCP tool wiring                                                    #
# --------------------------------------------------------------------------- #


@pytest.fixture()
def _ctx() -> Context:
    """Minimal MCP Context — the ``logs`` tool only reads the global
    graph so defaults (no server_url, no auth_token) are enough."""
    return Context()


def test_logs_tool_returns_verdict_and_summary(
    _ctx: Context, tmp_path: Path, bind_graph,
) -> None:
    """End-to-end: scan a file with a swallowed exception, run the
    tool, confirm the verdict is ``fail`` and the gap surfaces."""
    g = _scan_tmp(tmp_path, "svc.py", """
        def eat():
            try:
                work()
            except Exception:
                pass
    """)
    bind_graph(g)
    out = tool_logs({}, _ctx)
    assert out["verdict"] == "fail"
    assert out["summary"]["critical_gaps"] == 1
    assert any(gap["reason"] == "swallowed_exception" for gap in out["gaps"])


def test_logs_tool_respects_scope_arg(
    _ctx: Context, tmp_path: Path, bind_graph,
) -> None:
    """``scope`` must filter — a swallow in the ``billing`` package
    is invisible when scope points at ``auth``."""
    (tmp_path / "auth.py").write_text("def ok():\n    pass\n")
    (tmp_path / "billing.py").write_text(textwrap.dedent("""
        def eat():
            try:
                work()
            except Exception:
                pass
    """))
    g = Graph()
    scan(str(tmp_path), graph=g)
    bind_graph(g)
    scoped = tool_logs({"scope": "auth"}, _ctx)
    assert scoped["summary"]["critical_gaps"] == 0
    assert scoped["verdict"] == "pass"


def test_logs_tool_limit_truncates_only_the_list(
    _ctx: Context, bind_graph,
) -> None:
    """``limit`` caps ``gaps`` but ``gaps_total`` reports the real
    count — a CI step can compare the two to decide "did we see
    everything?"."""
    g = Graph()
    for i in range(5):
        g.nodes[f"m.f{i}"] = _node(
            id=f"m.f{i}",
            log_calls=None,
            except_blocks=[{"line": i, "end_line": i + 1, "has_log": False}],
        )
    bind_graph(g)
    out = tool_logs({"limit": 2}, _ctx)
    assert len(out["gaps"]) == 2
    assert out["gaps_total"] == 5


def test_logs_tool_strict_removes_info_gaps(
    _ctx: Context, bind_graph,
) -> None:
    """``strict=True`` is the CI switch — only critical + warning
    remain visible even if info gaps exist."""
    g = Graph()
    g.nodes["m.big"] = _node(
        id="m.big", line=1, end_line=50,
        log_calls=None, except_blocks=[],
    )
    bind_graph(g)
    assert tool_logs({}, _ctx)["gaps"] != []
    assert tool_logs({"strict": True}, _ctx)["gaps"] == []
