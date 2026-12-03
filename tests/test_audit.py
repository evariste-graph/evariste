"""
Tests for :mod:`evariste.analysis.audit` and the ``evariste audit FILE`` CLI.

We exercise three layers:

1. :func:`audit_file` directly on synthetic source files — fastest
   and asserts on the structured :class:`AuditReport`.
2. The text/markdown renderers — guard the output format so a
   downstream user pasting the markdown into a code-review thread
   keeps getting the same headings.
3. The CLI smoke test (``python -m evariste.cli.main audit``) — catches
   wiring regressions in the argparse plumbing without spawning
   subprocess overhead.
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from evariste.analysis import audit


def _write(p: Path, text: str) -> Path:
    p.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
    return p


# --------------------------------------------------------------------------- #
# Smell detectors                                                             #
# --------------------------------------------------------------------------- #


def test_mutable_global_smell(tmp_path: Path) -> None:
    """``global X`` inside a function must be flagged with severity
    ``high`` — module state leaking through the function boundary
    is the kind of bug ``audit`` exists to catch."""
    f = _write(tmp_path / "g.py", """
        X = 0

        def inc():
            global X
            X += 1
    """)
    r = audit.audit_file(f)
    codes = {s.code for s in r.smells}
    assert "mutable-global" in codes
    assert all(s.severity == "high"
               for s in r.smells if s.code == "mutable-global")


def test_lazy_cache_smell(tmp_path: Path) -> None:
    """Module-level ``_FOO = None`` plus ``global _FOO`` inside a
    function is the classic lazy cache that never invalidates —
    we want it flagged as a *separate* smell from generic
    ``mutable-global`` because the failure mode is different."""
    f = _write(tmp_path / "c.py", """
        _CACHE = None

        def get():
            global _CACHE
            if _CACHE is None:
                _CACHE = expensive()
            return _CACHE

        def expensive():
            return 42
    """)
    r = audit.audit_file(f)
    codes = {s.code for s in r.smells}
    assert "lazy-cache" in codes
    assert any(s.severity == "high"
               for s in r.smells if s.code == "lazy-cache")


def test_magic_default_returns_flagged(tmp_path: Path) -> None:
    """``return 0.30`` / ``return 0.04`` — silent fallback values the
    caller can't distinguish from real results."""
    f = _write(tmp_path / "m.py", """
        def vol_or_default(x):
            if x is None:
                return 0.30
            return x

        def rate(d):
            try_compute = compute(d)
            return 0.04
    """)
    r = audit.audit_file(f)
    codes = [s.code for s in r.smells]
    # Two magic-default returns expected (0.30 and 0.04).
    assert codes.count("magic-default") >= 2


def test_chained_iloc_flagged(tmp_path: Path) -> None:
    """Pandas chained indexing — silent footgun in pandas 2.x."""
    f = _write(tmp_path / "p.py", """
        def first(df):
            return df.iloc[0]['col']
    """)
    r = audit.audit_file(f)
    assert any(s.code == "chained-iloc" for s in r.smells)


def test_iterrows_flagged_as_perf_smell(tmp_path: Path) -> None:
    f = _write(tmp_path / "i.py", """
        def slow(df):
            for i, r in df.iterrows():
                pass
    """)
    r = audit.audit_file(f)
    codes = {s.code for s in r.smells}
    assert "iterrows" in codes


def test_clean_module_has_no_smells(tmp_path: Path) -> None:
    """A small, well-shaped module shouldn't trip any detector."""
    f = _write(tmp_path / "ok.py", """
        '''A clean module.'''

        def add(a: int, b: int) -> int:
            '''Return a + b.'''
            return a + b

        def sub(a: int, b: int) -> int:
            '''Return a - b.'''
            return a - b
    """)
    r = audit.audit_file(f)
    assert not r.smells, f"unexpected smells: {r.smells!r}"
    assert r.score >= 90, f"clean module scored {r.score}"
    assert r.grade in {"A", "B"}


# --------------------------------------------------------------------------- #
# Aggregate metrics                                                           #
# --------------------------------------------------------------------------- #


def test_function_size_and_fan_in_recorded(tmp_path: Path) -> None:
    """Per-function facts must reflect actual size + call edges.

    Évariste's call edges are de-duped per (caller, callee) pair —
    so ``helper`` called three times from ``caller`` shows fan-in 1
    (one unique caller), not 3 (three call sites).  That's the
    metric we want for "how many places depend on this function".
    """
    f = _write(tmp_path / "f.py", """
        def helper():
            return 1

        def two_callers_caller():
            return helper() + helper()

        def other_caller():
            return helper()
    """)
    r = audit.audit_file(f)
    by_q = {fn.qname: fn for fn in r.functions}
    assert by_q[f"{f.stem}.helper"].fan_in == 2  # two distinct callers
    assert by_q[f"{f.stem}.two_callers_caller"].fan_out >= 1
    assert by_q[f"{f.stem}.other_caller"].fan_out >= 1


def test_god_method_triggers_flag(tmp_path: Path) -> None:
    """A 200+ line function should fire the ``god-method`` flag and
    significantly drop the score.

    We bypass :func:`_write`'s dedent path because the body has
    leading whitespace that we *want* preserved (it has to stay
    indented under the def).  Writing the file directly keeps the
    test's intent legible.
    """
    body = "\n".join("    pass" for _ in range(220))
    f = tmp_path / "g.py"
    f.write_text("def kitchen_sink():\n" + body + "\n", encoding="utf-8")
    r = audit.audit_file(f)
    assert any("god-method" in flag for flag in r.flags)
    assert r.score < 90


def test_zero_error_handling_in_long_file_flagged(tmp_path: Path) -> None:
    """A long file with zero ``try`` / ``except`` should be flagged.

    We pad the file with no-op functions so the LoC-threshold trips
    (the rule only fires above ~200 LoC to avoid false alarms on
    tiny scripts that don't need exception handling)."""
    # We need >200 LoC, where LoC excludes blanks/comments.  Each
    # function definition contributes 2 code lines, so 130 of them
    # gives ~260 LoC well clear of the threshold.
    body = "\n\n".join(f"def fn_{i}():\n    return {i}" for i in range(130))
    f = tmp_path / "noex.py"
    f.write_text(body + "\n", encoding="utf-8")
    r = audit.audit_file(f)
    assert any("zero try/except" in flag for flag in r.flags)


# --------------------------------------------------------------------------- #
# Renderers                                                                   #
# --------------------------------------------------------------------------- #


def test_render_text_contains_verdict_block(tmp_path: Path) -> None:
    f = _write(tmp_path / "t.py", "def a():\n    return 1\n")
    r = audit.audit_file(f)
    text = audit.render_text(r)
    assert "Évariste audit" in text
    assert "Verdict" in text
    assert "Score" in text


def test_render_markdown_contains_required_sections(tmp_path: Path) -> None:
    """The markdown renderer is the artifact users paste into PRs;
    the section headings are the contract."""
    f = _write(tmp_path / "m.py", """
        '''doc.'''

        X = 0

        def inc():
            global X
            X += 1
    """)
    r = audit.audit_file(f)
    md = audit.render_markdown(r)
    for section in ("# Évariste audit",
                    "## Inventory",
                    "## Error handling",
                    "## Code smells",
                    "## Verdict"):
        assert section in md, f"missing section {section!r}"


def test_to_dict_is_json_round_trippable(tmp_path: Path) -> None:
    f = _write(tmp_path / "j.py", "def a():\n    return 1\n")
    r = audit.audit_file(f)
    d = r.to_dict()
    # JSON-trippability is the contract for the future MCP tool +
    # any consumer that wants the structured payload.
    blob = json.dumps(d)
    again = json.loads(blob)
    assert again["verdict"]["score"] == r.score
    assert again["lines"]["total"] == r.lines_total


# --------------------------------------------------------------------------- #
# Graph rendering                                                             #
# --------------------------------------------------------------------------- #


def test_render_graph_writes_dot_always(tmp_path: Path) -> None:
    """The DOT rendering is dependency-free; it must always succeed
    even if matplotlib / networkx aren't installed."""
    f = _write(tmp_path / "g.py", """
        def a():
            b()
            c()
        def b(): pass
        def c(): pass
    """)
    out_dir = tmp_path / "out"
    artifacts = audit.render_graph(f, out_dir)
    assert "dot" in artifacts
    dot_text = artifacts["dot"].read_text()
    assert "digraph audit" in dot_text
    # Each declared function should appear as a node.
    assert f"{f.stem}.a" in dot_text
    assert f"{f.stem}.b" in dot_text


def test_render_graph_writes_svg_when_matplotlib_present(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    pytest.importorskip("networkx")
    f = _write(tmp_path / "g.py", """
        def a(): b()
        def b(): pass
    """)
    out_dir = tmp_path / "out"
    artifacts = audit.render_graph(f, out_dir)
    assert "svg" in artifacts
    assert "png" in artifacts
    assert artifacts["svg"].stat().st_size > 0


# --------------------------------------------------------------------------- #
# CLI plumbing                                                                #
# --------------------------------------------------------------------------- #


def test_cli_audit_writes_markdown_and_graph(tmp_path: Path) -> None:
    """End-to-end: invoke the CLI through ``main()`` and confirm
    the side-effect files land in ``--out``.  We don't shell out
    to ``python -m`` to keep the test fast; the CLI dispatcher is
    importable.
    """
    f = _write(tmp_path / "demo.py", """
        '''demo.'''

        def fn_a(): return fn_b() + fn_c()
        def fn_b(): return 1
        def fn_c(): return 2
    """)
    out_dir = tmp_path / "out"
    from evariste.cli import main as cli
    rc = cli.main([
        "audit", str(f), "--out", str(out_dir),
        "--no-graph",  # skip plotting to keep the test cheap
    ])
    assert rc == 0
    md = out_dir / "demo_audit.md"
    assert md.exists()
    assert "Évariste audit" in md.read_text()


def test_cli_audit_json_mode_emits_payload(tmp_path: Path, capsys) -> None:
    """``--json`` should suppress the human report and emit the
    serialisable ``to_dict()`` payload on stdout."""
    f = _write(tmp_path / "j.py", "def a():\n    return 1\n")
    from evariste.cli import main as cli
    rc = cli.main([
        "audit", str(f), "--out", str(tmp_path / "out"),
        "--no-graph", "--no-markdown", "--json",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["verdict"]["grade"] in {"A", "B", "C", "D", "F"}


def test_cli_audit_rejects_directory(tmp_path: Path, capsys) -> None:
    """The command takes a single file; a directory should fail
    cleanly with a non-zero exit code (so CI loops can detect it)."""
    from evariste.cli import main as cli
    rc = cli.main(["audit", str(tmp_path), "--no-graph", "--no-markdown"])
    assert rc != 0


# --------------------------------------------------------------------------- #
# TSX / JS smell detectors                                                    #
# --------------------------------------------------------------------------- #
# These exercise the TSX branch of ``audit_file``. The structural
# checks (lines_total, functions, docstring_pct) come from the TS
# tree-sitter analyzer; the smell detectors are regex-driven on the
# source text. Each test here pins a specific smell code so the
# detector surface stays stable for downstream UI consumers.


def test_tsx_language_tag_and_import_count(tmp_path: Path) -> None:
    """A ``.tsx`` file should set ``language="tsx"`` and count ES
    imports via the TSX importer regex (not the Python one)."""
    f = _write(tmp_path / "App.tsx", """
        import React from "react";
        import { useState } from "react";
        import "./app.css";
        export function App() { return <div/>; }
    """)
    r = audit.audit_file(f)
    assert r.language == "tsx"
    assert r.n_imports == 3


def test_tsx_eval_smell(tmp_path: Path) -> None:
    """``eval(...)`` must land as a ``high``-severity ``eval`` smell."""
    f = _write(tmp_path / "x.tsx", """
        export function run(code: string) {
            return eval(code);
        }
    """)
    r = audit.audit_file(f)
    codes = {s.code for s in r.smells}
    assert "eval" in codes
    assert all(s.severity == "high" for s in r.smells if s.code == "eval")


def test_tsx_dangerously_set_inner_html(tmp_path: Path) -> None:
    """``dangerouslySetInnerHTML`` is the React XSS surface — flag it."""
    f = _write(tmp_path / "x.tsx", """
        export function Html({ raw }: { raw: string }) {
            return <div dangerouslySetInnerHTML={{ __html: raw }} />;
        }
    """)
    r = audit.audit_file(f)
    assert "dangerously-set-inner-html" in {s.code for s in r.smells}


def test_tsx_ts_ignore_flagged(tmp_path: Path) -> None:
    """``@ts-ignore`` suppresses a real type error — ``high``."""
    f = _write(tmp_path / "x.tsx", """
        // @ts-ignore
        const x: number = "oops";
    """)
    r = audit.audit_file(f)
    assert "ts-ignore" in {s.code for s in r.smells}


def test_tsx_any_annotation_and_as_any(tmp_path: Path) -> None:
    """``: any`` on a parameter and ``as any`` on a cast should both
    emit distinct smells so the user can see each receipt."""
    f = _write(tmp_path / "x.tsx", """
        export function f(x: any) {
            return (x as any).foo;
        }
    """)
    r = audit.audit_file(f)
    codes = {s.code for s in r.smells}
    assert "any-annotation" in codes
    assert "as-any-cast" in codes


def test_tsx_use_effect_detector_deferred_to_react_hooks(tmp_path: Path) -> None:
    """The regex-based `useEffect`-no-deps detector was removed —
    the ``react_hooks`` MCP tool (AST-based) is the right place
    for hook-dependency analysis. Here we only assert that the
    audit does NOT fire a ``use-effect-no-deps`` smell anymore,
    so a well-formed effect doesn't trip a false positive.

    This test exists specifically because the previous regex
    produced 5 false positives on the real-world ChatPane
    component — same shape as the ``send`` body here:
    multi-line effects whose callback contains an inner ``;``.
    """
    f = _write(tmp_path / "x.tsx", """
        import { useEffect } from "react";
        export function C() {
            // Has a dep array — must NOT be flagged.
            useEffect(() => { localStorage.setItem('k', 'v'); }, []);
            return null;
        }
    """)
    r = audit.audit_file(f)
    assert "use-effect-no-deps" not in {s.code for s in r.smells}


def test_tsx_console_log_leftover(tmp_path: Path) -> None:
    """``console.log`` is dev noise — ``info`` smell, not ``high``."""
    f = _write(tmp_path / "x.tsx", """
        export function f() {
            console.log("debug");
            return 1;
        }
    """)
    r = audit.audit_file(f)
    log_smells = [s for s in r.smells if s.code == "console-log"]
    assert log_smells
    assert all(s.severity == "info" for s in log_smells)


def test_tsx_direct_dom_access(tmp_path: Path) -> None:
    """``document.getElementById`` inside a component is a smell —
    React has ``useRef`` for this."""
    f = _write(tmp_path / "x.tsx", """
        export function C() {
            const el = document.getElementById("x");
            return null;
        }
    """)
    r = audit.audit_file(f)
    assert "direct-dom-access" in {s.code for s in r.smells}


def test_tsx_module_var_smell(tmp_path: Path) -> None:
    """Module-level ``var`` is hoisted + mutable — the equivalent of
    a Python module-level global."""
    f = _write(tmp_path / "x.ts", """
        var cache = {};
        export function get(k: string) { return cache[k]; }
    """)
    r = audit.audit_file(f)
    assert "module-var" in {s.code for s in r.smells}


def test_tsx_scores_cleanly(tmp_path: Path) -> None:
    """A tiny clean TSX file should grade A — proves the scorer
    doesn't punish TSX files with Python-only rules by accident."""
    f = _write(tmp_path / "clean.tsx", """
        import React from "react";

        /**
         * A trivial, documented component — nothing for audit to flag.
         */
        export function Hello({ name }: { name: string }) {
            return <div>Hello, {name}</div>;
        }
    """)
    r = audit.audit_file(f)
    assert r.grade in {"A", "B"}, f"expected high grade, got {r.grade}: {r.flags}"
    assert "eval" not in {s.code for s in r.smells}
