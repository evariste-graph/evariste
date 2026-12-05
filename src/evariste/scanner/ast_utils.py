"""AST address & literal extraction helpers shared across all language scanners.

Captures two scan-time facts while each file's AST is already in memory:

1. **Exact AST address** (``start_byte``, ``end_byte``, ``ast_kind``, ``ast_path``)
   so every Code Graph ``Node`` maps cleanly to its concrete AST subtree across
   Python, TypeScript/JS, Java, C#, and Dart.
2. **Scoped string / UI text literals** (``literals``) per function/class body
   (stopping at nested definitions so inner symbols own their own strings),
   eliminating full-file text scans in ``recall._text_hits``.
"""

from __future__ import annotations

import ast
from typing import Any, List, Optional, Sequence, Tuple

_MAX_LITERALS = 48
_MIN_LIT_LEN = 2
_MAX_LIT_LEN = 160

_TS_STRING_TYPES = frozenset({
    "string",
    "string_fragment",
    "template_string",
    "jsx_text",
    "string_literal",
    "verbatim_string_literal",
    "raw_string_literal",
    "interpolated_string_expression",
    "string_content",
})

_TS_NESTED_DEF_TYPES = frozenset({
    "function_declaration",
    "function_expression",
    "arrow_function",
    "method_definition",
    "class_declaration",
    "class",
    "method_declaration",
    "constructor_declaration",
    "interface_declaration",
    "struct_declaration",
    "record_declaration",
    "function_signature",
})


def build_line_byte_offsets(source_bytes: bytes) -> List[int]:
    """Return 0-based byte offset of the start of each 1-based line."""
    offsets = [0]
    pos = 0
    for line in source_bytes.splitlines(keepends=True):
        pos += len(line)
        offsets.append(pos)
    return offsets


def python_byte_span(
    node: ast.AST,
    line_offsets: Optional[Sequence[int]],
) -> Tuple[Optional[int], Optional[int]]:
    """Convert Python AST ``(lineno, col_offset, end_lineno, end_col_offset)``
    into exact UTF-8 ``(start_byte, end_byte)`` offsets."""
    if not line_offsets:
        return None, None
    lineno = getattr(node, "lineno", None)
    col = getattr(node, "col_offset", None)
    end_lineno = getattr(node, "end_lineno", None)
    end_col = getattr(node, "end_col_offset", None)
    if lineno is None or col is None:
        return None, None
    n_lines = len(line_offsets)
    start_b = line_offsets[min(max(0, lineno - 1), n_lines - 1)] + col
    if end_lineno is not None and end_col is not None:
        end_b = line_offsets[min(max(0, end_lineno - 1), n_lines - 1)] + end_col
    else:
        end_b = line_offsets[min(lineno, n_lines - 1)]
    return start_b, max(start_b, end_b)


def _clean_literal(raw: str) -> Optional[str]:
    s = " ".join(raw.strip().split())
    if len(s) < _MIN_LIT_LEN or len(s) > _MAX_LIT_LEN:
        return None
    return s


def extract_python_literals(node: ast.AST) -> Optional[List[str]]:
    """Extract deduplicated string constants owned directly by ``node``
    (skipping nested defs/classes so each symbol owns its own literals)."""
    found: List[str] = []
    seen: set = set()

    def walk(cur: ast.AST, is_root: bool = False) -> None:
        if len(found) >= _MAX_LITERALS:
            return
        if not is_root and isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(cur, ast.Constant) and isinstance(cur.value, str):
            cleaned = _clean_literal(cur.value)
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                found.append(cleaned)
            return
        for child in ast.iter_child_nodes(cur):
            walk(child, False)
            if len(found) >= _MAX_LITERALS:
                return

    walk(node, True)
    return found or None


def build_ast_path(scope_stack: Sequence[str], ast_kind: str, name: str) -> str:
    """Build a stable structural AST path like ``mod/ClassDef:Foo/FunctionDef:bar``."""
    prefix = "/".join(s.rsplit(".", 1)[-1] for s in scope_stack if s)
    leaf = f"{ast_kind}[{name}]"
    return f"{prefix}/{leaf}" if prefix else leaf


def extract_ts_literals(node: Any, source_bytes: bytes) -> Optional[List[str]]:
    """Extract deduplicated string and JSX text literals inside a tree-sitter
    node without descending into nested function/class declarations."""
    if node is None or not source_bytes:
        return None
    found: List[str] = []
    seen: set = set()

    def walk(cur: Any, is_root: bool = False) -> None:
        if len(found) >= _MAX_LITERALS:
            return
        ctype = getattr(cur, "type", "")
        if not is_root and ctype in _TS_NESTED_DEF_TYPES:
            return
        if ctype in _TS_STRING_TYPES:
            raw = source_bytes[cur.start_byte:cur.end_byte].decode("utf-8", errors="replace")
            if ctype != "jsx_text" and len(raw) >= 2 and raw[0] in ("'", '"', "`") and raw[-1] == raw[0]:
                raw = raw[1:-1]
            cleaned = _clean_literal(raw)
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                found.append(cleaned)
            return
        for child in getattr(cur, "children", ()) or ():
            walk(child, False)
            if len(found) >= _MAX_LITERALS:
                return

    walk(node, True)
    return found or None
