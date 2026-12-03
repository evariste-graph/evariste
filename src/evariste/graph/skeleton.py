"""AST-aware structural skeleton compression for source excerpts.

Turns medium/large symbol bodies into compact skeletons (decorators, signatures,
types, control-flow headers, calls, returns, raises) while preserving exact
original line numbers so an LLM can read 3–5× more symbols in the same token
budget, then ask for ``excerpt(id=…, full=true)`` only on the exact symbols it
plans to edit.

Lives in :mod:`evariste.graph` (leaf package) so both :mod:`evariste.agent`
and :mod:`evariste.mcp` can use it without layering violations.
"""
from __future__ import annotations

import ast
import hashlib
import re
import textwrap
from typing import List, Optional, Set, Tuple

# Symbols at or below this many lines are already small enough that returning
# them verbatim is clearer and barely larger than a skeleton with ellipsis lines.
DEFAULT_MIN_LINES = 16

# Require at least this fraction of lines removed before emitting a skeleton;
# otherwise return exact lines untouched.
_MIN_SAVINGS_RATIO = 0.20

_BRACE_EXTS = frozenset({".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".cs", ".java", ".dart"})

_BRACE_KEEP_RE = re.compile(
    r"^\s*("
    r"export\b|import\b|class\b|interface\b|type\b|enum\b|struct\b|record\b|"
    r"function\b|async\b|public\b|private\b|protected\b|internal\b|static\b|"
    r"override\b|virtual\b|abstract\b|readonly\b|const\s+\w+\s*=|let\s+\w+\s*=|"
    r"return\b|throw\b|await\b|if\s*\(|else\b|switch\s*\(|try\b|catch\b|finally\b|"
    r"@\w+|\[[A-Z]\w*"
    r")"
)
_BRACE_METHOD_RE = re.compile(
    r"^\s*(?:(?:public|private|protected|internal|static|async|override|virtual|readonly|export)\s+)*"
    r"[A-Za-z_][\w<>,\s\[\]?]*\s*\([^)]*\)\s*(?::\s*[^={]+)?\s*(?:\{|=>)"
)


def source_hash(text: str) -> str:
    """Short stable content hash used by the session dedup ledger.

    Any edit to the file changes this hash immediately, guaranteeing that a
    dedup pointer is never served after the underlying code has changed.
    """
    return hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()[:12]


def _python_keep_indices(lines: List[str]) -> Optional[Set[int]]:
    """Return 0-based line indices to retain for a Python symbol skeleton."""
    raw = "\n".join(lines)
    dedented = textwrap.dedent(raw)
    try:
        tree = ast.parse(dedented)
    except SyntaxError:
        return None

    keep: Set[int] = set()
    docstring_lines: Set[int] = set()
    n = len(lines)

    def mark_range(lo_1: int, hi_1: int) -> None:
        for i in range(max(0, lo_1 - 1), min(n, hi_1)):
            keep.add(i)

    def mark_header(node: ast.AST) -> None:
        start = getattr(node, "lineno", None)
        if start is None:
            return
        # Include decorators right above the definition
        for dec in getattr(node, "decorator_list", ()) or ():
            d_lo = getattr(dec, "lineno", None)
            d_hi = getattr(dec, "end_lineno", d_lo)
            if d_lo is not None and d_hi is not None:
                mark_range(d_lo, d_hi)
        body = getattr(node, "body", None) or []
        first_body = getattr(body[0], "lineno", None) if body else None
        if first_body is not None and first_body > start:
            mark_range(start, first_body - 1)
        else:
            mark_range(start, start)

    def collect_docstring(body: List[ast.stmt]) -> None:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            lo = getattr(body[0], "lineno", None)
            hi = getattr(body[0], "end_lineno", lo)
            if lo is not None and hi is not None:
                for i in range(max(0, lo - 1), min(n, hi)):
                    docstring_lines.add(i)

    def has_call(expr: Optional[ast.AST]) -> bool:
        if expr is None:
            return False
        return any(isinstance(sub, (ast.Call, ast.Await)) for sub in ast.walk(expr))

    def walk_body(stmts: List[ast.stmt], *, depth: int) -> None:
        collect_docstring(stmts)
        for stmt in stmts:
            lo = getattr(stmt, "lineno", None)
            hi = getattr(stmt, "end_lineno", lo)
            if lo is None:
                continue
            if (lo - 1) in docstring_lines:
                continue
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                mark_header(stmt)
                walk_body(stmt.body, depth=depth + 1)
            elif isinstance(stmt, (ast.Return, ast.Raise, ast.Yield, ast.YieldFrom)):
                # Keep full return/raise if short (<=3 lines), else first line
                if hi is not None and (hi - lo) <= 2:
                    mark_range(lo, hi)
                else:
                    mark_range(lo, lo)
            elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                mark_range(lo, lo)
            elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)):
                # Keep header line + recurse into branches
                mark_range(lo, lo)
                if depth <= 2:
                    for attr in ("body", "orelse", "finalbody"):
                        sub = getattr(stmt, attr, None)
                        if isinstance(sub, list) and sub:
                            walk_body(sub, depth=depth + 1)
                    for h in getattr(stmt, "handlers", None) or ():
                        h_lo = getattr(h, "lineno", None)
                        if h_lo is not None:
                            mark_range(h_lo, h_lo)
                        if getattr(h, "body", None):
                            walk_body(h.body, depth=depth + 1)
            elif isinstance(stmt, ast.AnnAssign):
                # Class/schema fields and typed assignments are high-signal contracts
                if depth <= 1 or has_call(stmt.value):
                    mark_range(lo, lo)
            elif isinstance(stmt, ast.Assign):
                if depth <= 1 or has_call(stmt.value):
                    mark_range(lo, lo)
            elif isinstance(stmt, ast.Expr) and has_call(stmt.value):
                mark_range(lo, lo)

    walk_body(tree.body, depth=0)
    keep -= docstring_lines
    return keep


def _brace_keep_indices(lines: List[str]) -> Set[int]:
    """Structural line selection for TS/JS/C#/Java/Dart symbols."""
    keep: Set[int] = set()
    in_block_comment = False
    for idx, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        if in_block_comment:
            if "*/" in s:
                in_block_comment = False
            continue
        if s.startswith("/*"):
            if "*/" not in s:
                in_block_comment = True
            continue
        if s.startswith("//") or s.startswith("*"):
            continue
        if idx < 3 or idx == len(lines) - 1:
            keep.add(idx)
            continue
        if _BRACE_KEEP_RE.match(line) or _BRACE_METHOD_RE.match(line):
            keep.add(idx)
            continue
        # Keep calls/mutations like foo.bar(...) at shallow indentation
        if "(" in s and not s.startswith((".", ")", "}")):
            indent = len(line) - len(line.lstrip())
            if indent <= 8:
                keep.add(idx)
    return keep


def _collapse_runs(
    lines: List[str],
    keep: Set[int],
    start_line: int,
    comment_prefix: str,
) -> List[Tuple[Optional[int], str]]:
    """Build (lineno_or_None, text) rows with compact ellipsis markers."""
    out: List[Tuple[Optional[int], str]] = []
    skipped = 0
    for idx, text in enumerate(lines):
        if idx in keep:
            if skipped >= 2:
                out.append((None, f"    {comment_prefix} … {skipped} lines"))
            elif skipped == 1:
                prev = idx - 1
                if lines[prev].strip():
                    out.append((start_line + prev, lines[prev]))
            skipped = 0
            out.append((start_line + idx, text))
        else:
            skipped += 1
    if skipped >= 2:
        out.append((None, f"    {comment_prefix} … {skipped} lines"))
    elif skipped == 1 and lines and lines[-1].strip():
        out.append((start_line + len(lines) - 1, lines[-1]))
    return out


def compress_skeleton(
    code: str,
    *,
    file: str = "",
    start_line: int = 1,
    min_lines: int = DEFAULT_MIN_LINES,
) -> Tuple[List[Tuple[Optional[int], str]], bool]:
    """Compress a symbol's source into a line-numbered structural skeleton.

    Returns ``(rows, was_compressed)`` where each row is ``(lineno, text)``
    with ``lineno is None`` for collapsed ellipsis markers. If the symbol is
    short or compression saves less than 20%, returns all lines verbatim with
    ``was_compressed=False``.
    """
    lines = code.splitlines()
    if len(lines) < min_lines:
        return [(start_line + i, ln) for i, ln in enumerate(lines)], False

    ext = ""
    if file:
        dot = file.rfind(".")
        if dot != -1:
            ext = file[dot:].lower()

    keep: Optional[Set[int]] = None
    comment_prefix = "#"
    if ext == ".py" or (not ext and re.search(r"^\s*(?:async\s+)?(?:def|class)\s+", code, re.M)):
        keep = _python_keep_indices(lines)
        comment_prefix = "#"
    elif ext in _BRACE_EXTS:
        keep = _brace_keep_indices(lines)
        comment_prefix = "//"
    else:
        # Generic fallback: try Python AST first, else brace heuristic
        keep = _python_keep_indices(lines)
        if keep is None:
            keep = _brace_keep_indices(lines)
            comment_prefix = "//"

    if not keep:
        return [(start_line + i, ln) for i, ln in enumerate(lines)], False

    rows = _collapse_runs(lines, keep, start_line, comment_prefix)
    # Only claim skeleton compression when it materially shrinks the output
    if len(rows) > len(lines) * (1.0 - _MIN_SAVINGS_RATIO):
        return [(start_line + i, ln) for i, ln in enumerate(lines)], False
    return rows, True
