"""
Single-file static audit.

The premise: someone hands you a script (a research notebook export, a
backtest engine, a cron job script).  You want a *one-shot* assessment
that combines:

* Évariste's call-graph view (what calls what),
* a code-smell scan (mutable globals, lazy caches, magic constants,
  pandas chained indexing, missing error handling, hidden I/O),
* a verdict with a specific list of receipts so the agent can cite
  line numbers, not adjectives.

Wired into the CLI as :command:`evariste audit FILE`.  Also importable
so an MCP tool / dashboard panel can call it directly without going
through argparse.

Design notes
------------
* The graph build re-uses :func:`evariste.scanner.engine.scan` so the audit
  shares language detection, visitor logic, and resolve-pending
  semantics with every other tool — no parallel parser to maintain.
* Code-smell detection is regex-driven on the source text.  We do
  *not* re-walk the AST: the smells we flag (literal magic numbers,
  bare ``return 0.30``, ``inplace=True``, chained ``.iloc[0]['x']``
  indexing, etc.) are easier to grep than to AST-match, and the
  regex hits land on specific line numbers we can cite.
* Output is split into a small dataclass tree so the same data can
  feed three renderers: stdout (tabular text), markdown
  (``audit.md``), and a dict for JSON/MCP responses.
"""
from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

from evariste.scanner import engine as static


# --------------------------------------------------------------------------- #
# Report data classes                                                         #
# --------------------------------------------------------------------------- #


@dataclass
class FunctionFact:
    """One row in the per-function table.

    ``size`` is in source lines (``end_line - line + 1``).  ``fan_in``
    / ``fan_out`` are call-edge degrees.  ``complexity`` is a weighted
    proxy: ``fan_out + size / 5`` — large bodies and high fan-out are
    both signals of "this function does too many things".  Not a real
    cyclomatic-complexity calculation; we don't need one for the
    verdict and skipping it keeps audit costs down for big repos.
    """
    qname: str
    size: int
    fan_in: int
    fan_out: int
    has_doc: bool
    complexity: float


@dataclass
class Smell:
    """One code-smell finding pointing at a specific line range.

    ``code`` is a short stable identifier (``mutable-global``,
    ``magic-default``, ``chained-iloc``) — used by the renderers to
    group smells and by tests to assert on detection without depending
    on the exact human-readable message.
    """
    code: str
    severity: str               # "info" | "warn" | "high"
    message: str
    line: int
    snippet: str = ""           # the matched source line, trimmed


@dataclass
class AuditReport:
    """Full audit payload for one file."""
    path: str
    language: str
    lines_total: int
    lines_blank: int
    lines_comment: int
    lines_code: int
    n_imports: int
    n_globals: int                # heuristic, see :func:`_count_module_globals`
    functions: List[FunctionFact] = field(default_factory=list)
    classes: List[str] = field(default_factory=list)
    endpoints: List[Tuple[str, str]] = field(default_factory=list)  # (qname, route)
    n_call_edges: int = 0
    n_contains_edges: int = 0
    docstring_pct: float = 0.0
    n_print: int = 0
    n_log: int = 0
    n_try: int = 0
    n_except: int = 0
    n_raise: int = 0
    n_assert: int = 0
    n_global_keyword: int = 0
    smells: List[Smell] = field(default_factory=list)
    decorators: Dict[str, int] = field(default_factory=dict)
    score: int = 100
    grade: str = "A"
    flags: List[str] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """JSON-friendly representation (used by the MCP tool wrapper)."""
        return {
            "path": self.path,
            "language": self.language,
            "lines": {
                "total": self.lines_total,
                "code": self.lines_code,
                "blank": self.lines_blank,
                "comment": self.lines_comment,
            },
            "imports": self.n_imports,
            "module_globals": self.n_globals,
            "functions": [
                {"qname": f.qname, "size": f.size, "fan_in": f.fan_in,
                 "fan_out": f.fan_out, "has_doc": f.has_doc,
                 "complexity": round(f.complexity, 2)}
                for f in self.functions
            ],
            "classes": self.classes,
            "endpoints": [{"qname": q, "route": r} for q, r in self.endpoints],
            "edges": {"call": self.n_call_edges, "contains": self.n_contains_edges},
            "docstring_pct": round(self.docstring_pct, 1),
            "error_handling": {
                "try": self.n_try, "except": self.n_except,
                "raise": self.n_raise, "assert": self.n_assert,
                "print": self.n_print, "log": self.n_log,
                "global_keyword": self.n_global_keyword,
            },
            "smells": [
                {"code": s.code, "severity": s.severity,
                 "message": s.message, "line": s.line, "snippet": s.snippet}
                for s in self.smells
            ],
            "decorators": self.decorators,
            "verdict": {"score": self.score, "grade": self.grade,
                        "flags": self.flags, "note": self.note},
        }


# --------------------------------------------------------------------------- #
# Smell detectors                                                             #
# --------------------------------------------------------------------------- #
# Each detector scans the source text once and yields :class:`Smell`s.
# Keeping them as small named functions makes adding/removing a check
# a one-line change and lets tests target each detector directly.


_PY_GLOBAL_KW = re.compile(r"^\s*global\s+\w", re.MULTILINE)
_PY_PRINT     = re.compile(r"\bprint\s*\(")
_PY_LOG       = re.compile(r"\blog(?:ger|ging)?\s*\.\s*(?:debug|info|warning|error|critical)\s*\(")
_PY_TRY       = re.compile(r"^\s*try\s*:", re.MULTILINE)
_PY_EXCEPT    = re.compile(r"^\s*except\b", re.MULTILINE)
_PY_RAISE     = re.compile(r"^\s*raise\b", re.MULTILINE)
_PY_ASSERT    = re.compile(r"^\s*assert\b", re.MULTILINE)
_PY_IMPORT    = re.compile(r"^\s*(?:import|from)\s+\S", re.MULTILINE)

# Top-level assignments that aren't def/class/import/from.  Heuristic:
# a line whose first character is a letter, that contains ``= `` and
# *doesn't* start with ``def``/``class``/``import``/``from``/``@``.
# Misses dataclass field assignments inside class bodies (which is
# what we want — they're fields, not module-level state).
_TOP_LEVEL_ASSIGN = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?::\s*[^=]+)?\s*=\s",
    re.MULTILINE,
)

# Pandas anti-patterns.
_CHAINED_ILOC = re.compile(r"\.iloc\[\s*[-\d]+\s*\]\s*\[")
_INPLACE_TRUE = re.compile(r"\binplace\s*=\s*True\b")
_ITERROWS     = re.compile(r"\.iterrows\s*\(")
_APPLY_LAMBDA = re.compile(r"\.apply\s*\(\s*lambda\b")
_SETTING_WITH_COPY = re.compile(r"\.loc\[[^\]]+\]\s*\[[^\]]+\]\s*=")  # df.loc[...]['x'] = ...

# Magic-default returns: ``return 0.30`` / ``return 0.04`` etc., where
# the literal isn't a sentinel like 0, 1, -1, True, False, None.
_MAGIC_RETURN = re.compile(
    r"^\s*return\s+(-?\d+\.\d+|-?\d{2,})(?!\s*[*+\-/])\s*(?:#.*)?$",
    re.MULTILINE,
)

# I/O on import (anything not inside a def/class).  We approximate by
# scanning the file in two passes: top-level ``open(``, ``read_*``,
# ``requests.``, etc., that appears at column 0 indentation.
_TOP_LEVEL_IO = re.compile(
    r"^(?:[A-Za-z_][A-Za-z0-9_]*\s*=\s*)?"
    r"(?:open|requests\.|httpx\.|urlopen|subprocess\.|"
    r"pd\.read_\w+|np\.load\w*|json\.load\b)",
    re.MULTILINE,
)


# --------------------------------------------------------------------------- #
# TSX / JS / JSX regexes + detectors                                          #
# --------------------------------------------------------------------------- #
# Design posture mirrors the Python detectors above: regex-driven for
# speed, each pattern scoped to a specific receipt we want to show the
# user. We prefer missing a true positive over flagging a false one.

# Imports. Covers ``import ... from "x"``, ``import "x"``, and
# ``const x = require("y")`` CommonJS form.
_TS_IMPORT = re.compile(
    r"^\s*(?:import\b[^;\n]+|const\s+[^=]+=\s*require\s*\()",
    re.MULTILINE,
)

# ``console.log/.warn/.error/.info/.debug`` as a stand-in for Python's
# ``print``. Doesn't match ``console.assert`` on purpose (that's
# assertion-shaped, not log-shaped).
_TS_CONSOLE = re.compile(r"\bconsole\s*\.\s*(?:log|warn|error|info|debug|trace)\s*\(")

# Explicit logger calls (loglevel, pino, winston shapes).
_TS_LOGGER = re.compile(
    r"\b(?:log|logger)\s*\.\s*(?:info|warn|warning|error|debug|trace|fatal)\s*\("
)

# ``try { ... }`` / ``catch (e) { ... }`` / ``throw ...``.
_TS_TRY   = re.compile(r"^\s*try\s*\{", re.MULTILINE)
_TS_CATCH = re.compile(r"\bcatch\s*(?:\([^)]*\))?\s*\{")
_TS_THROW = re.compile(r"^\s*throw\b", re.MULTILINE)

# TSX smell patterns ------------------------------------------------------

# ``: any`` / ``as any`` — explicit opt-out of the type system.
_TS_ANY_ANNOTATION = re.compile(r":\s*any\b(?!\s*\})")
_TS_AS_ANY = re.compile(r"\bas\s+any\b")

# ``@ts-ignore`` / ``@ts-nocheck`` / ``@ts-expect-error`` without reason
_TS_IGNORE = re.compile(r"//\s*@ts-(?:ignore|nocheck|expect-error)\b")

# ``dangerouslySetInnerHTML`` — XSS surface + React escape hatch.
_TS_DANGEROUS_HTML = re.compile(r"\bdangerouslySetInnerHTML\s*=")

# ``eval(`` / ``new Function(`` — classic footguns.
_TS_EVAL = re.compile(r"\beval\s*\(")
_TS_NEW_FUNCTION = re.compile(r"\bnew\s+Function\s*\(")

# ``console.log`` leftover — flagged separately from the plain count so
# we can produce one smell per occurrence (receipts).
_TS_CONSOLE_LOG_ONLY = re.compile(r"\bconsole\s*\.\s*log\s*\(")

# ``useEffect`` without-deps detection is deliberately NOT regex-
# driven in this module. The original pattern lived here and
# produced 5 false positives on real multi-line effects where
# ``localStorage.setItem(k, v);`` inside the callback made the
# non-greedy quantifier terminate at the inner semicolon,
# matching an effect that actually HAD a dep array.
#
# The AST-based detector in :func:`evariste.scanner.languages.typescript.find_hook_issues` is the
# right place for this check — it covers useEffect / useMemo /
# useCallback / useImperativeHandle / useLayoutEffect /
# useInsertionEffect in one pass and gets the dep array identifier
# scoping right (the regex here couldn't tell ``[]`` from ``[x]``
# from ``[x, y]``). The audit's text-regex pass stays for signals
# that are legitimately grep-shaped (``: any``, ``@ts-ignore``,
# ``dangerouslySetInnerHTML``, ``eval``) — hooks aren't.

# ``document.getElementById`` / ``.querySelector`` inside a component
# body — React has ``ref`` for this; direct DOM access is a smell.
_TS_DOM_ACCESS = re.compile(
    r"\bdocument\s*\.\s*(?:getElementById|querySelector|querySelectorAll)\s*\("
)

# Non-null assertion overuse: ``foo!.bar`` or ``foo!``. We count
# occurrences; the detector only emits a Smell when the count is
# above a threshold (10) rather than flagging every single site.
_TS_BANG = re.compile(r"[a-zA-Z0-9_\)\]]\!(?:\.|;|\)|,|\s|\[)")

# Nested ternaries: ``a ? b : c ? d : e`` — detected by two ``?`` and
# three ``:`` within a short window on the same line.
_TS_NESTED_TERNARY = re.compile(
    r"^[^?\n]*\?[^?\n:]+:[^?\n]*\?[^?\n:]+:",
    re.MULTILINE,
)

# ``var x =`` at top level — module-level mutable state footgun.
_TS_TOP_VAR = re.compile(r"^\s*var\s+[A-Za-z_]\w*\s*=", re.MULTILINE)

# ``let x = ...`` at the file's top level (no indentation) — not
# always wrong (dependency injection, env parsing), but worth flagging.
_TS_TOP_LET = re.compile(r"^let\s+[A-Za-z_]\w*\s*=", re.MULTILINE)


def _count_module_globals_tsx(src: str) -> int:
    """Approximate 'module-level mutable state' for TSX files.

    Counts ``let`` and ``var`` declarations that appear at column 0.
    ``const`` is intentionally excluded — module-level constants are
    the healthy default; ``let`` / ``var`` are the shared-state smell.
    """
    return len(_TS_TOP_LET.findall(src)) + len(_TS_TOP_VAR.findall(src))


def _count_tsx_comment_lines(lines: List[str], src: str) -> int:
    """Count lines dominated by ``//`` and lines inside ``/* ... */``.

    Not a lexer — we just approximate so the ``lines_code`` ratio in
    the audit matches reader intuition. Blank lines inside a block
    comment are intentionally counted as comment lines.
    """
    n = sum(1 for l in lines if l.lstrip().startswith("//"))
    in_block = False
    for ln in lines:
        s = ln.strip()
        if not in_block:
            if "/*" in s:
                in_block = True
                n += 1
                if "*/" in s[s.index("/*") + 2:]:
                    in_block = False
        else:
            n += 1
            if "*/" in s:
                in_block = False
    return n


def _detect_smells_tsx(src: str) -> List[Smell]:
    """Run every TSX smell detector against the source text.

    Follows the exact same shape as :func:`_detect_smells_python`:
    each hit becomes a :class:`Smell` with a stable ``code`` and a
    one-line snippet so the renderer can quote receipts. Severity
    rules of thumb used here:

    * ``high``  — footguns that are almost certainly bugs or XSS
      surfaces (``eval``, ``new Function``, ``dangerouslySetInnerHTML``,
      ``@ts-ignore``).
    * ``warn``  — anti-patterns that compile but hurt (``: any``,
      ``useEffect`` without a dep array, DOM access outside refs,
      module-level mutable state).
    * ``info``  — stylistic cleanup (``console.log`` leftovers,
      nested ternaries, non-null-assertion overuse).
    """
    smells: List[Smell] = []

    def _line_of(idx: int) -> int:
        return src.count("\n", 0, idx) + 1

    def _snippet(idx: int) -> str:
        start = src.rfind("\n", 0, idx) + 1
        end = src.find("\n", idx)
        if end < 0:
            end = len(src)
        return src[start:end].strip()[:120]

    # eval / new Function — classic injection vectors.
    for m in _TS_EVAL.finditer(src):
        smells.append(Smell(
            code="eval",
            severity="high",
            message="`eval()` executes arbitrary code — remove or replace",
            line=_line_of(m.start()),
            snippet=_snippet(m.start()),
        ))
    for m in _TS_NEW_FUNCTION.finditer(src):
        smells.append(Smell(
            code="new-function",
            severity="high",
            message="`new Function(...)` is `eval` in disguise",
            line=_line_of(m.start()),
            snippet=_snippet(m.start()),
        ))

    # dangerouslySetInnerHTML — not always wrong, but always worth a
    # second pair of eyes.
    for m in _TS_DANGEROUS_HTML.finditer(src):
        smells.append(Smell(
            code="dangerously-set-inner-html",
            severity="high",
            message="`dangerouslySetInnerHTML` — confirm the input is sanitised",
            line=_line_of(m.start()),
            snippet=_snippet(m.start()),
        ))

    # @ts-ignore / nocheck / expect-error — type-system opt-outs.
    for m in _TS_IGNORE.finditer(src):
        smells.append(Smell(
            code="ts-ignore",
            severity="high",
            message="`@ts-ignore` suppresses a real type error — fix the type or scope the ignore",
            line=_line_of(m.start()),
            snippet=_snippet(m.start()),
        ))

    # ``: any`` and ``as any`` — flagged at ``warn`` so a single
    # legitimate case doesn't tank the grade.
    for m in _TS_ANY_ANNOTATION.finditer(src):
        smells.append(Smell(
            code="any-annotation",
            severity="warn",
            message="`: any` — type system opt-out, prefer `unknown` or a real shape",
            line=_line_of(m.start()),
            snippet=_snippet(m.start()),
        ))
    for m in _TS_AS_ANY.finditer(src):
        smells.append(Smell(
            code="as-any-cast",
            severity="warn",
            message="`as any` cast — unsafe, prefer a narrower type",
            line=_line_of(m.start()),
            snippet=_snippet(m.start()),
        ))

    # ``useEffect`` without-deps detection moved out — see the
    # comment on the removed regex above. Callers that want this
    # check should hit the AST-based ``react_hooks`` MCP tool.

    # Direct DOM access.
    for m in _TS_DOM_ACCESS.finditer(src):
        smells.append(Smell(
            code="direct-dom-access",
            severity="warn",
            message="direct DOM access — prefer `useRef` or a controlled component",
            line=_line_of(m.start()),
            snippet=_snippet(m.start()),
        ))

    # Module-level ``var`` — classic mutable shared state.
    for m in _TS_TOP_VAR.finditer(src):
        smells.append(Smell(
            code="module-var",
            severity="warn",
            message="module-level `var` — hoisted + mutable, convert to `const` or `let` inside a function",
            line=_line_of(m.start()),
            snippet=_snippet(m.start()),
        ))

    # ``console.log`` leftovers (info — development noise).
    for m in _TS_CONSOLE_LOG_ONLY.finditer(src):
        smells.append(Smell(
            code="console-log",
            severity="info",
            message="`console.log` leftover — remove or replace with a real logger",
            line=_line_of(m.start()),
            snippet=_snippet(m.start()),
        ))

    # Nested ternaries.
    for m in _TS_NESTED_TERNARY.finditer(src):
        smells.append(Smell(
            code="nested-ternary",
            severity="info",
            message="nested ternary — hoist into an `if/else` or a lookup",
            line=_line_of(m.start()),
            snippet=_snippet(m.start()),
        ))

    # Non-null assertion overuse — one Smell for the whole file if
    # the count is high enough. Prevents flooding the report.
    bang_hits = list(_TS_BANG.finditer(src))
    if len(bang_hits) >= 10:
        first = bang_hits[0]
        smells.append(Smell(
            code="non-null-assertion-overuse",
            severity="info",
            message=(
                f"{len(bang_hits)} non-null assertions (`!`) — each one hides "
                f"a possible undefined at runtime"
            ),
            line=_line_of(first.start()),
            snippet=_snippet(first.start()),
        ))

    smells.sort(key=lambda s: (s.severity != "high", s.severity != "warn", s.line))
    return smells


def _detect_smells_python(src: str) -> List[Smell]:
    """Run every Python smell detector against the source text.

    Each detector receives the full source so multi-line patterns and
    line-number recovery work naturally.  Severity scale is small on
    purpose: ``info`` flags an opportunity for cleanup, ``warn`` flags
    a real risk, ``high`` flags something that is almost certainly a
    bug or a footgun (silently-swallowed errors, mutable global state
    that breaks parallel runs).
    """
    smells: List[Smell] = []

    def _line_of(idx: int) -> int:
        return src.count("\n", 0, idx) + 1

    def _snippet(idx: int) -> str:
        ln_start = src.rfind("\n", 0, idx) + 1
        ln_end = src.find("\n", idx)
        if ln_end < 0:
            ln_end = len(src)
        return src[ln_start:ln_end].strip()[:120]

    for m in _PY_GLOBAL_KW.finditer(src):
        smells.append(Smell(
            code="mutable-global", severity="high",
            message=("uses ``global`` keyword — module-level state "
                     "mutated from inside a function (breaks "
                     "thread-safety, repeat-runs, and cache "
                     "invalidation)"),
            line=_line_of(m.start()), snippet=_snippet(m.start()),
        ))

    for m in _MAGIC_RETURN.finditer(src):
        snippet = _snippet(m.start())
        # Skip plain numeric constants in obvious places (a function
        # that just returns 0 / -1 as sentinel is fine).
        smells.append(Smell(
            code="magic-default", severity="warn",
            message=("magic-number return — silent fallback; the "
                     "caller can't distinguish 'computed value' "
                     "from 'failed and used a default'"),
            line=_line_of(m.start()), snippet=snippet,
        ))

    for m in _CHAINED_ILOC.finditer(src):
        smells.append(Smell(
            code="chained-iloc", severity="warn",
            message=("pandas chained indexing ``.iloc[i]['col']`` — "
                     "FutureWarning in pandas 2.x; assignments through "
                     "this chain silently drop"),
            line=_line_of(m.start()), snippet=_snippet(m.start()),
        ))

    for m in _INPLACE_TRUE.finditer(src):
        smells.append(Smell(
            code="inplace-true", severity="info",
            message=("``inplace=True`` is deprecated for most pandas "
                     "ops; prefer assignment so copy-on-write works"),
            line=_line_of(m.start()), snippet=_snippet(m.start()),
        ))

    for m in _ITERROWS.finditer(src):
        smells.append(Smell(
            code="iterrows", severity="info",
            message=("``.iterrows()`` is ~20× slower than vectorised "
                     "ops or ``.itertuples()``; usually a perf trap"),
            line=_line_of(m.start()), snippet=_snippet(m.start()),
        ))

    for m in _TOP_LEVEL_IO.finditer(src):
        # Skip if the I/O is inside a function — match must be at column 0.
        snippet = _snippet(m.start())
        smells.append(Smell(
            code="import-time-io", severity="high",
            message=("file/network I/O at module top level — runs on "
                     "every import, can fail on machines without the "
                     "data, blocks subprocess startup"),
            line=_line_of(m.start()), snippet=snippet,
        ))

    for m in _SETTING_WITH_COPY.finditer(src):
        smells.append(Smell(
            code="setting-with-copy", severity="warn",
            message=("``df.loc[...]['x'] = ...`` is a copy-then-discard "
                     "assignment in modern pandas; the dataframe is not "
                     "mutated"),
            line=_line_of(m.start()), snippet=_snippet(m.start()),
        ))

    return smells


# --------------------------------------------------------------------------- #
# Counters / statistics                                                       #
# --------------------------------------------------------------------------- #


def _count_module_globals(src: str) -> int:
    """Count top-level assignments that aren't imports / dataclass-field
    declarations / dunder constants.

    Heuristic: regex on column-0 ``IDENT [: type] = …`` lines, then
    subtract obvious dunders (``__all__``, ``__version__``).
    Conservative — false negatives are fine; we want a *floor* the
    user can audit, not an upper bound.
    """
    hits = list(_TOP_LEVEL_ASSIGN.finditer(src))
    return sum(
        1 for m in hits
        if not m.group(1).startswith("__")
    )


def _detect_lazy_cache_globals(src: str, smells: List[Smell]) -> None:
    """Pattern: ``_FOO = None`` at module level + ``def x(): global _FOO``
    inside a function. This is the classic "lazy cache that never
    invalidates" — a hidden side-channel that breaks repeat-runs.

    We attach this as a separate smell from generic ``mutable-global``
    because the *failure mode* is different: lazy caches silently
    serve stale data when the input changes; bare globals usually
    just race.
    """
    # Module-level ``_NAME = None``.
    cache_names = set(re.findall(
        r"^(_[A-Z][A-Za-z0-9_]*)\s*(?::\s*[^=]+)?\s*=\s*None\s*$",
        src, flags=re.MULTILINE,
    ))
    for name in cache_names:
        # Look for ``global <name>`` inside the file.
        m = re.search(rf"^\s*global\s+{re.escape(name)}\b", src, re.MULTILINE)
        if m is None:
            continue
        line = src.count("\n", 0, m.start()) + 1
        smells.append(Smell(
            code="lazy-cache",
            severity="high",
            message=(f"lazy module cache ``{name}`` is loaded on first "
                     "call and never invalidated — passing different "
                     "args (e.g. data_dir) on a later call still returns "
                     "the original cache"),
            line=line, snippet=f"global {name}",
        ))


# --------------------------------------------------------------------------- #
# Public entry points                                                         #
# --------------------------------------------------------------------------- #


def audit_file(path: Path) -> AuditReport:
    """Build an :class:`AuditReport` for a single source file.

    Currently optimised for Python; falls back to a degraded report
    (no smells, no try/except counts) for JS/TS/Java because the
    smell detectors are Python-specific.  The graph metrics still work
    for every language Évariste's static module supports — that's
    where most of the value lives anyway.
    """
    path = Path(path).resolve()
    src = path.read_text(encoding="utf-8", errors="replace")
    src_lines = src.splitlines()

    g = static.Graph()
    static.scan(str(path), graph=g, module=path.stem, external=False)

    funcs = [n for n in g.nodes.values() if n.kind == "function"]
    classes = [n.id for n in g.nodes.values() if n.kind == "class"]
    endpoints = [(n.id, n.route or "")
                 for n in g.nodes.values() if n.kind == "endpoint"]

    # Fan-in / fan-out.
    fan_in: Dict[str, int] = {}
    fan_out: Dict[str, int] = {}
    n_call = n_contains = 0
    for e in g.edges:
        if e.kind == "call":
            n_call += 1
            fan_out[e.source] = fan_out.get(e.source, 0) + 1
            fan_in[e.target] = fan_in.get(e.target, 0) + 1
        elif e.kind == "contains":
            n_contains += 1

    # Per-function facts.
    facts: List[FunctionFact] = []
    docced = 0
    for n in funcs:
        size = (n.end_line - n.line + 1) if (n.line and n.end_line) else 0
        fi = fan_in.get(n.id, 0)
        fo = fan_out.get(n.id, 0)
        has_doc = bool((n.docstring or "").strip())
        if has_doc:
            docced += 1
        facts.append(FunctionFact(
            qname=n.id, size=size, fan_in=fi, fan_out=fo,
            has_doc=has_doc, complexity=fo + size / 5.0,
        ))
    facts.sort(key=lambda f: -f.complexity)

    doc_pct = (docced / max(1, len(funcs))) * 100.0

    # Decorators.
    decor: Dict[str, int] = {}
    for n in g.nodes.values():
        for d in (n.decorators or []):
            decor[d] = decor.get(d, 0) + 1

    # Source-text stats.
    lines_total = len(src_lines)
    lines_blank = sum(1 for l in src_lines if not l.strip())
    lines_comment = sum(1 for l in src_lines if l.strip().startswith("#"))
    lines_code = lines_total - lines_blank - lines_comment

    # Per-language counts + smells. We dispatch on suffix so the same
    # ``AuditReport`` shape covers Python, TSX/TS/JSX/JS and (as a
    # degraded fallback) any other language Évariste's static module
    # can walk. The scorer below is language-agnostic — it reads
    # structural counts (function size, dust ratio, docstring_pct)
    # that every analyzer populates.
    suffix = path.suffix.lower()
    is_py = suffix == ".py"
    is_tsx = suffix in {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"}
    if is_py:
        n_imports = len(_PY_IMPORT.findall(src))
        n_globals = _count_module_globals(src)
        n_print = len(_PY_PRINT.findall(src))
        n_log = len(_PY_LOG.findall(src))
        n_try = len(_PY_TRY.findall(src))
        n_except = len(_PY_EXCEPT.findall(src))
        n_raise = len(_PY_RAISE.findall(src))
        n_assert = len(_PY_ASSERT.findall(src))
        n_global_kw = len(_PY_GLOBAL_KW.findall(src))
        smells = _detect_smells_python(src)
        _detect_lazy_cache_globals(src, smells)
    elif is_tsx:
        n_imports = len(_TS_IMPORT.findall(src))
        n_globals = _count_module_globals_tsx(src)
        n_print = len(_TS_CONSOLE.findall(src))
        n_log = len(_TS_LOGGER.findall(src))
        n_try = len(_TS_TRY.findall(src))
        n_except = len(_TS_CATCH.findall(src))
        n_raise = len(_TS_THROW.findall(src))
        # ``assert`` has no direct JS counterpart (``console.assert`` is
        # the closest thing). Leave at 0 so the scorer's assert-heavy
        # rules don't fire against TSX files.
        n_assert = 0
        # ``global`` keyword also doesn't map cleanly to JS — ``var``
        # at module scope is the equivalent footgun; we fold it into
        # the TSX smell detector instead of this count.
        n_global_kw = 0
        smells = _detect_smells_tsx(src)
    else:
        n_imports = n_globals = 0
        n_print = n_log = n_try = n_except = n_raise = n_assert = 0
        n_global_kw = 0
        smells = []

    # Comment lines: for TSX, use ``//`` as the leading-comment
    # marker instead of ``#``. Block comments span multiple lines so
    # we approximate by also counting lines inside ``/* ... */``
    # spans. Cheap enough for an audit; precise enough for ratios.
    if is_tsx:
        lines_comment = _count_tsx_comment_lines(src_lines, src)
        lines_code = lines_total - lines_blank - lines_comment

    report = AuditReport(
        path=str(path),
        language=(
            "python" if is_py
            else "tsx" if is_tsx
            else path.suffix.lower().lstrip(".")
        ),
        lines_total=lines_total, lines_blank=lines_blank,
        lines_comment=lines_comment, lines_code=lines_code,
        n_imports=n_imports, n_globals=n_globals,
        functions=facts, classes=classes, endpoints=endpoints,
        n_call_edges=n_call, n_contains_edges=n_contains,
        docstring_pct=doc_pct,
        n_print=n_print, n_log=n_log, n_try=n_try, n_except=n_except,
        n_raise=n_raise, n_assert=n_assert,
        n_global_keyword=n_global_kw,
        smells=smells, decorators=decor,
    )
    _score(report)
    return report


def _score(r: AuditReport) -> None:
    """Mutate the report in place to set ``score`` / ``grade`` / ``flags``.

    The scoring is heuristic and deliberately readable — every rule
    deducts a fixed amount and adds a one-line flag string the user
    can show to whoever wrote the code.  We're not pretending it's a
    formal metric; it's a triage hint.
    """
    s = 100
    flags: List[str] = []

    if r.docstring_pct < 30 and r.functions:
        s -= 8
        flags.append(f"docstring coverage {r.docstring_pct:.0f}% — most functions have no contract")
    if r.n_globals > 30:
        s -= 12
        flags.append(f"{r.n_globals} module-level globals — implicit shared state")
    if r.n_print > 10 and r.n_log == 0:
        s -= 5
        flags.append(f"{r.n_print} print() calls and zero logging — output goes to stdout, not anywhere triageable")
    if r.n_global_keyword > 0:
        s -= 8
        flags.append(f"{r.n_global_keyword} ``global`` keyword usage(s) — see lazy-cache smells")
    if r.n_try == 0 and r.lines_code > 200:
        s -= 12
        flags.append("zero try/except across the whole file — first NaN/missing-key wins")
    sized = [f.size for f in r.functions if f.size]
    if sized:
        if max(sized) >= 200:
            s -= 10
            flags.append(f"largest function is {max(sized)} lines — god-method anti-pattern")
        big = sum(1 for x in sized if x >= 80)
        if big:
            s -= min(15, big * 4)
            flags.append(f"{big} function(s) ≥ 80 lines — needs decomposition")
    if r.lines_total > 1000:
        s -= 8
        flags.append(f"{r.lines_total}-line monolithic file — should be split into a package")
    high_smells = [x for x in r.smells if x.severity == "high"]
    if high_smells:
        s -= min(20, len(high_smells) * 4)
        flags.append(f"{len(high_smells)} high-severity smell(s) — see smells section")
    dust_count = sum(1 for f in r.functions
                     if f.fan_in == 0 and "." in f.qname
                     and f.qname.count(".") == 1)
    if r.functions and dust_count / len(r.functions) > 0.3:
        s -= 8
        flags.append(f"{dust_count}/{len(r.functions)} functions have zero callers (>30%) — likely dead or driven by an external script")
    s = max(0, min(100, s))
    grade = ("A" if s >= 90 else "B" if s >= 75 else
             "C" if s >= 60 else "D" if s >= 40 else "F")
    r.score = s
    r.grade = grade
    r.flags = flags


# --------------------------------------------------------------------------- #
# Renderers                                                                   #
# --------------------------------------------------------------------------- #


def render_text(r: AuditReport) -> str:
    """Console-friendly verdict.  No ANSI colours — keeps it pipeable
    into ``less``/``grep`` cleanly and works in CI logs."""
    out: List[str] = []
    bar = "=" * 78
    out.append(bar)
    out.append(f"  Évariste audit — {Path(r.path).name}")
    out.append(f"  ({r.lines_total} lines, language={r.language})")
    out.append(bar)
    out.append("")
    out.append("## Inventory")
    out.append(f"  LoC               : {r.lines_code}")
    out.append(f"  Imports           : {r.n_imports}")
    out.append(f"  Module globals    : {r.n_globals}")
    out.append(f"  Functions         : {len(r.functions)}")
    out.append(f"  Classes           : {len(r.classes)}")
    out.append(f"  Endpoints         : {len(r.endpoints)}")
    out.append(f"  Call edges        : {r.n_call_edges}")
    out.append("")
    out.append("## Hygiene")
    out.append(f"  docstring coverage: {r.docstring_pct:.1f}%")
    out.append(f"  print()           : {r.n_print}")
    out.append(f"  logger calls      : {r.n_log}")
    out.append(f"  try / except      : {r.n_try} / {r.n_except}")
    out.append(f"  raise / assert    : {r.n_raise} / {r.n_assert}")
    out.append(f"  global keyword    : {r.n_global_keyword}")
    out.append("")

    if r.functions:
        sizes = [f.size for f in r.functions if f.size]
        if sizes:
            out.append("## Function sizes (lines)")
            out.append(f"  min/median/mean/max : {min(sizes)} / "
                       f"{int(statistics.median(sizes))} / "
                       f"{int(statistics.mean(sizes))} / {max(sizes)}")
            big = [(f.qname, f.size) for f in r.functions if f.size >= 60]
            if big:
                out.append(f"  Functions ≥ 60 lines: {len(big)}")
                for qn, ln in sorted(big, key=lambda t: -t[1])[:15]:
                    out.append(f"    {ln:>4}  {qn}")
            out.append("")

        out.append("## Top complexity (fan-out × size)")
        for f in r.functions[:10]:
            out.append(f"  out={f.fan_out:<3} in={f.fan_in:<3} body={f.size:<4} "
                       f"cx={f.complexity:>5.1f}  {f.qname}")
        out.append("")

    if r.smells:
        by_code: Dict[str, List[Smell]] = {}
        for sm in r.smells:
            by_code.setdefault(sm.code, []).append(sm)
        out.append("## Smells")
        for code, group in sorted(by_code.items(), key=lambda kv: kv[0]):
            sev = group[0].severity
            out.append(f"  [{sev:>4}]  {code}  ({len(group)} hit{'s' if len(group)!=1 else ''})")
            for sm in group[:3]:
                out.append(f"           L{sm.line}: {sm.snippet}")
            if len(group) > 3:
                out.append(f"           ... and {len(group) - 3} more")
        out.append("")

    if r.decorators:
        out.append("## Decorators / frameworks")
        for d, c in sorted(r.decorators.items(), key=lambda kv: -kv[1])[:15]:
            out.append(f"  {c:<3} × {d}")
        out.append("")

    out.append(bar)
    out.append("  Verdict")
    out.append(bar)
    out.append(f"  Score : {r.score}/100   Grade {r.grade}")
    if r.flags:
        out.append(f"  Red flags ({len(r.flags)}):")
        for f in r.flags:
            out.append(f"    - {f}")
    else:
        out.append("  No red flags raised.")
    return "\n".join(out)


def render_markdown(r: AuditReport) -> str:
    """Markdown report suitable for committing into a repo or pasting
    into a code-review thread."""
    out: List[str] = []
    out.append(f"# Évariste audit — `{Path(r.path).name}`\n")
    out.append(f"- **File**: `{r.path}`")
    out.append(f"- **Language**: {r.language}")
    out.append(f"- **Score**: **{r.score}/100** (grade **{r.grade}**)")
    out.append("")
    out.append("## Inventory")
    out.append("| metric | value |\n|---|---|")
    rows = [
        ("Lines (total)", r.lines_total),
        ("Lines of code", r.lines_code),
        ("Blank", r.lines_blank),
        ("Comment", r.lines_comment),
        ("Imports", r.n_imports),
        ("Module-level globals (heuristic)", r.n_globals),
        ("Functions", len(r.functions)),
        ("Classes", len(r.classes)),
        ("Endpoints", len(r.endpoints)),
        ("Call edges", r.n_call_edges),
        ("Docstring coverage", f"{r.docstring_pct:.1f}%"),
    ]
    for k, v in rows:
        out.append(f"| {k} | {v} |")
    out.append("")
    out.append("## Error handling")
    out.append("| | count |\n|---|---:|")
    for k, v in [("try", r.n_try), ("except", r.n_except),
                 ("raise", r.n_raise), ("assert", r.n_assert),
                 ("logger calls", r.n_log), ("print()", r.n_print),
                 ("`global` keyword", r.n_global_keyword)]:
        out.append(f"| {k} | {v} |")
    out.append("")

    if r.functions:
        big = [f for f in r.functions if f.size >= 60]
        if big:
            out.append("## Largest functions (≥ 60 lines)")
            out.append("| size | fan-in | fan-out | qname |\n|---:|---:|---:|---|")
            for f in sorted(big, key=lambda x: -x.size)[:25]:
                out.append(f"| {f.size} | {f.fan_in} | {f.fan_out} | `{f.qname}` |")
            out.append("")

    if r.smells:
        out.append("## Code smells")
        out.append("| severity | code | line | snippet |\n|---|---|---:|---|")
        for sm in sorted(r.smells, key=lambda s: ({"high":0,"warn":1,"info":2}[s.severity], s.line)):
            snip = sm.snippet.replace("|", r"\|")
            out.append(f"| {sm.severity} | `{sm.code}` | {sm.line} | `{snip}` |")
        out.append("")
        out.append("### Smell glossary")
        out.append("- **mutable-global** — `global X` mutates module state from a function.")
        out.append("- **lazy-cache** — module-level `_X = None` then `global _X` inside a function. "
                   "Caches forever; ignores changes to its inputs.")
        out.append("- **magic-default** — `return 0.30` / `return 0.04` style: silent fallback "
                   "that the caller can't tell apart from a real result.")
        out.append("- **import-time-io** — file/network read at module top level — runs every import.")
        out.append("- **chained-iloc** — `df.iloc[i]['col']` — FutureWarning in pandas 2.x; "
                   "assignments through this path silently disappear.")
        out.append("- **setting-with-copy** — `df.loc[...]['col'] = ...` mutates a copy, not the frame.")
        out.append("- **inplace-true** — `inplace=True` is on the deprecation path.")
        out.append("- **iterrows** — `.iterrows()` is ~20× slower than vectorised ops.")
        out.append("")

    if r.flags:
        out.append("## Verdict")
        for f in r.flags:
            out.append(f"- {f}")
        out.append("")

    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Graph rendering — SVG + PNG + DOT                                           #
# --------------------------------------------------------------------------- #


def render_graph(path: Path, out_dir: Path) -> Dict[str, Path]:
    """Render the call graph for ``path`` to SVG, PNG, and DOT in
    ``out_dir``.  Returns a dict of ``{ext: path}`` for the files
    actually written.

    ``matplotlib`` and ``networkx`` are imported lazily here so a
    user who only wants the textual report doesn't pay for the
    plotting stack.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    g = static.Graph()
    static.scan(str(path), graph=g, module=path.stem, external=False)

    written: Dict[str, Path] = {}
    base = out_dir / f"{path.stem}_graph"

    # DOT first (no extra deps).
    dot_path = base.with_suffix(".dot")
    dot_path.write_text(_render_dot(g, path.stem), encoding="utf-8")
    written["dot"] = dot_path

    # SVG / PNG via matplotlib + networkx, only if installed.
    try:
        import matplotlib  # type: ignore
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
        import networkx as nx  # type: ignore
    except Exception:
        return written

    written.update(_render_matplotlib(g, path.stem, base, plt, nx))
    return written


def _render_dot(g: static.Graph, prefix: str) -> str:
    """Build a graphviz ``.dot`` representation that uses the same
    colour palette as the matplotlib renderer, so a downstream
    ``dot -Tpng …`` produces a visually consistent picture.
    """
    lines = [f"// Évariste call graph — {prefix}", "digraph audit {",
             "  rankdir=LR;",
             '  bgcolor="#0e1116";',
             '  node [style="filled,rounded", shape=box, '
             'fontname="Helvetica", fontcolor="#e8ecf4", '
             'color="#0e1116", fontsize=10];',
             '  edge [color="#5a6273", arrowsize=0.7];']
    keep = {"function", "class", "endpoint"}
    colour = {"function": "#3a7ad6", "class": "#d68b3a", "endpoint": "#3ad690"}
    pfx = prefix + "."
    for nid, n in g.nodes.items():
        if n.kind not in keep:
            continue
        label = nid[len(pfx):] if nid.startswith(pfx) else nid
        label = label.replace('"', '\\"')
        lines.append(f'  "{nid}" [label="{label}", fillcolor="{colour[n.kind]}"];')
    for e in g.edges:
        if e.kind != "call":
            continue
        if e.source in g.nodes and e.target in g.nodes:
            if (g.nodes[e.source].kind in keep and
                    g.nodes[e.target].kind in keep):
                lines.append(f'  "{e.source}" -> "{e.target}";')
    lines.append("}")
    return "\n".join(lines) + "\n"


def _render_matplotlib(g: static.Graph, prefix: str, base: Path,
                       plt, nx) -> Dict[str, Path]:
    """Build a spring-layout matplotlib figure and write SVG + PNG.

    Node size scales with fan-in (most-called nodes are biggest);
    colour encodes kind.  Labels are drawn only for "interesting"
    nodes (fan_in ≥ 1 or fan_out ≥ 3) so a 200-node graph stays
    readable.
    """
    G = nx.DiGraph()
    fan_in: Dict[str, int] = {}
    fan_out: Dict[str, int] = {}
    for e in g.edges:
        if e.kind == "call":
            fan_in[e.target] = fan_in.get(e.target, 0) + 1
            fan_out[e.source] = fan_out.get(e.source, 0) + 1
    keep = {"function", "class", "endpoint"}
    colour = {"function": "#3a7ad6", "class": "#d68b3a", "endpoint": "#3ad690"}
    pfx = prefix + "."
    for nid, n in g.nodes.items():
        if n.kind not in keep:
            continue
        size = min(2400, 250 + fan_in.get(nid, 0) * 280)
        label = nid[len(pfx):] if nid.startswith(pfx) else nid
        G.add_node(nid, size=size, colour=colour[n.kind], label=label)
    for e in g.edges:
        if e.kind == "call" and e.source in G and e.target in G:
            G.add_edge(e.source, e.target)
    if not G.nodes:
        return {}

    pos = nx.spring_layout(G, k=1.4, iterations=200, seed=11)
    fig, ax = plt.subplots(figsize=(20, 14))
    fig.patch.set_facecolor("#0e1116")
    ax.set_facecolor("#0e1116")
    sizes = [G.nodes[n]["size"] for n in G.nodes]
    colours = [G.nodes[n]["colour"] for n in G.nodes]
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#5a6273",
                           arrows=True, arrowsize=14, alpha=0.7,
                           width=1.0,
                           connectionstyle="arc3,rad=0.06")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=sizes,
                           node_color=colours, edgecolors="#0e1116",
                           linewidths=1.5)
    label_pos = {n: (x, y + 0.025) for n, (x, y) in pos.items()}
    big = {n: G.nodes[n]["label"] for n in G.nodes
           if fan_in.get(n, 0) >= 1 or fan_out.get(n, 0) >= 3}
    nx.draw_networkx_labels(G, label_pos, labels=big, ax=ax,
                            font_color="#e8ecf4", font_size=8,
                            font_weight="bold")
    ax.set_title(f"{Path(base).stem} — Évariste call graph "
                 f"({len(G.nodes)} nodes / {len(G.edges)} call edges)",
                 color="#e8ecf4", fontsize=16, pad=12)
    handles = [plt.Line2D([0], [0], marker="o", color="w",
                          markerfacecolor=c, markersize=11, label=k)
               for k, c in colour.items()]
    leg = ax.legend(handles=handles, loc="lower right",
                    facecolor="#1a1f29", edgecolor="#2a2f3a",
                    labelcolor="#e8ecf4")
    leg.get_frame().set_alpha(0.9)
    ax.axis("off")
    plt.tight_layout()
    svg_path = base.with_suffix(".svg")
    png_path = base.with_suffix(".png")
    fig.savefig(svg_path, format="svg", facecolor=fig.get_facecolor())
    fig.savefig(png_path, format="png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return {"svg": svg_path, "png": png_path}
