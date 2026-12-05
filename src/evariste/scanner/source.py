"""Per-symbol source inspection.

Given a node id from the static graph, produce:

* the **source text** of the function (or class) — so the UI can show
  "the script on the right" when a node is clicked;
* its **signature** — parameters with type hints, defaults, and any
  ``Depends(...)`` wrappers (FastAPI DI detection);
* a list of **issues** — lightweight code-smell checks. We deliberately
  keep this short and high-precision: we'd rather miss a problem than
  cry wolf. (There are plenty of linters for exhaustive analysis; our
  job here is to surface the few smells that a human reader would
  immediately spot.)

Also: :func:`call_sites` — given an edge (source → target), return the
line numbers and the actual line of code where the call happens.

All functions raise :class:`KeyError` on unknown ids rather than
silently returning empty payloads — that way the server can turn the
error into a clean 404.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from evariste.scanner.engine import GRAPH, Graph, Node, unparse_safe

# --------------------------------------------------------------------------- #
# Tiny per-file AST cache. Parsing a file is cheap but we serve this from     #
# a web handler and users will spam clicks — caching ~matters.                #
# --------------------------------------------------------------------------- #


def capture_sources(graph: Graph, *, max_file: int = 200_000, max_total: int = 8_000_000) -> None:
    """Store the text of every node file that still exists on disk.

    Keys are the absolute path on ``Node.file`` — the same string
    the snapshot keeps after the clone directory is deleted. Excerpt
    looks that string up when ``open()`` fails.
    """
    total = sum(len(v) for v in graph.sources.values())
    for node in graph.nodes.values():
        path = node.file
        if not path or path in graph.sources:
            continue
        file = Path(path)
        if not file.is_file():
            continue
        try:
            text = file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if len(text) > max_file:
            text = text[:max_file] + "\n…truncated…"
        if total + len(text) > max_total:
            break
        graph.sources[path] = text
        total += len(text)


@functools.lru_cache(maxsize=256)
def _parse_python_cached(text_hash: str, text: str) -> Optional[ast.Module]:
    """Parse Python source once per unique content hash."""
    try:
        return ast.parse(text)
    except SyntaxError:
        return None


def _load_raw_text(node: Node, graph: Graph) -> str:
    """Load file text from disk or snapshot copy without parsing AST."""
    text: Optional[str] = None
    if node.file and Path(node.file).is_file():
        text = Path(node.file).read_text(encoding="utf-8", errors="replace")
    else:
        sources = getattr(graph, "sources", None) or {}
        if node.file and node.file in sources:
            text = sources[node.file]
        elif node.file:
            norm = node.file.replace("\\", "/")
            best: Optional[Tuple[int, str]] = None
            for key, val in sources.items():
                folded = str(key).replace("\\", "/")
                if norm == folded or norm.endswith("/" + folded) or folded.endswith("/" + norm):
                    if best is None or len(folded) > best[0]:
                        best = (len(folded), val)
            if best is not None:
                text = best[1]
    if text is None:
        raise FileNotFoundError(node.file or node.id)
    return text


def _load_text(node: Node, graph: Graph, *, parse_ast: bool = True) -> Tuple[Optional[ast.AST], List[str]]:
    """File bytes from disk, or from the snapshot copy.

    A missing path with no stored copy raises ``FileNotFoundError``
    so the MCP layer can explain bridge mode. A non-Python file
    (or a syntax error) still returns its lines; the tree is
    ``None`` and the caller skips signature extraction.
    """
    text = _load_raw_text(node, graph)
    lines = text.splitlines()
    if not parse_ast or (node.file and not node.file.endswith(".py")):
        return None, lines
    digest = hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()
    tree = _parse_python_cached(digest, text)
    return tree, lines


@functools.lru_cache(maxsize=256)
def _parse_file(path: str) -> Tuple[ast.Module, List[str]]:
    text = Path(path).read_text(encoding="utf-8")
    return ast.parse(text, filename=path), text.splitlines()


def _find_def(tree: ast.Module, qname: str, module_qname: str) -> Optional[ast.AST]:
    """Walk the AST looking for the FunctionDef / ClassDef whose fully-qualified
    name (relative to the file's module) matches ``qname``."""
    wanted = qname
    if not wanted.startswith(module_qname + "."):
        return None
    rel = wanted[len(module_qname) + 1:].split(".")

    def walk(body: List[ast.AST], prefix: List[str]) -> Optional[ast.AST]:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                here = prefix + [node.name]
                if here == rel:
                    return node
                # Only recurse into classes — nested functions get flattened
                # in the static graph using their enclosing-scope chain, and
                # handling them here would complicate matching.
                if isinstance(node, ast.ClassDef):
                    found = walk(node.body, here)
                    if found is not None:
                        return found
        return None

    return walk(tree.body, [])


# --------------------------------------------------------------------------- #
# Public: source & signature                                                  #
# --------------------------------------------------------------------------- #


def get_source(
    node_id: str,
    *,
    graph: Graph = GRAPH,
    include_inspector: bool = True,
) -> Dict[str, Any]:
    """Return source text + signature + (optionally) inspector issues/variables.

    When ``include_inspector=False`` (used by MCP ``excerpt``), skips
    expensive ``_issues``/``_variables`` AST walks and skips Python AST
    parsing completely for non-Python files while preserving byte-span
    metadata and cached DI/Pydantic signatures.
    """
    node = graph.nodes.get(node_id)
    if node is None or node.file is None or node.line is None:
        raise KeyError(node_id)

    is_python = bool(node.file and node.file.endswith(".py"))
    start = node.line
    end = node.end_line or start

    if not include_inspector and not is_python:
        raw_text = _load_raw_text(node, graph)
        if (
            node.start_byte is not None
            and node.end_byte is not None
            and 0 <= node.start_byte < node.end_byte
        ):
            raw_bytes = raw_text.encode("utf-8", errors="replace")
            if node.end_byte <= len(raw_bytes):
                # Align to full start line so line numbering stays exact.
                line_start = raw_bytes.rfind(b"\n", 0, node.start_byte) + 1
                code = raw_bytes[line_start:node.end_byte].decode("utf-8", errors="replace")
            else:
                lines = raw_text.splitlines()
                code = "\n".join(lines[start - 1:end])
        else:
            lines = raw_text.splitlines()
            code = "\n".join(lines[start - 1:end])
        tree = None
        lines = []
    else:
        tree, lines = _load_text(node, graph, parse_ast=is_python)
        code = "\n".join(lines[start - 1:end])

    # Module qname = node id without the trailing symbols that belong to
    # Class/function scopes. We derive it from the Node chain we built
    # during the scan: walk up through ``parent`` until we hit a module.
    module_qname = _module_of(graph, node)
    def_node = None
    if isinstance(tree, ast.Module) and module_qname:
        def_node = _find_def(tree, node_id, module_qname)

    payload: Dict[str, Any] = {
        "id": node.id,
        "kind": node.kind,
        "file": node.file,
        "start_line": start,
        "end_line": end,
        "code": code,
        "signature": None,
        "docstring": None,
        "issues": [],
    }
    if node.ast_kind:
        payload["ast_kind"] = node.ast_kind
    if node.ast_path:
        payload["ast_path"] = node.ast_path
    if node.start_byte is not None and node.end_byte is not None:
        payload["start_byte"] = node.start_byte
        payload["end_byte"] = node.end_byte

    if isinstance(def_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        sig = _signature(def_node)
        _resolve_di_chain(sig, graph)
        _attach_pydantic_fields(sig, graph)
        payload["signature"] = sig
        if include_inspector:
            payload["docstring"] = ast.get_docstring(def_node)
            payload["issues"]    = _issues(def_node, lines, start, end)
            payload["variables"] = _variables(def_node)
    elif isinstance(def_node, ast.ClassDef):
        if node.fields:
            payload["fields"] = node.fields
    elif node.kind == "class" and node.fields:
        payload["fields"] = node.fields

    return payload


def _module_of(graph: Graph, node: Node) -> Optional[str]:
    """Walk up the ``parent`` chain to find the enclosing module id."""
    cur: Optional[Node] = node
    while cur is not None:
        if cur.kind == "module":
            return cur.id
        cur = graph.nodes.get(cur.parent) if cur.parent else None
    return None


# --------------------------------------------------------------------------- #
# Signature extraction                                                        #
# --------------------------------------------------------------------------- #


def _signature(fn: ast.AST) -> Dict[str, Any]:
    """Build a JSON-friendly view of a function's parameters & return type.

    For each parameter we surface:
      - name, type annotation (as text), default (as text)
      - ``injected``: True iff the default is a call expression whose
        function name is ``Depends``, ``Provide``, or ``Inject`` — i.e.
        FastAPI / dependency-injector / similar patterns. Useful to
        highlight "this value is wired in, not passed by the caller".
    """
    args = fn.args   # type: ignore[attr-defined]
    # args.defaults applies to the *trailing* positional params. Pad with
    # None on the left so indices line up with ``args.args``.
    pos = list(args.args)
    defaults = [None] * (len(pos) - len(args.defaults)) + list(args.defaults)

    params: List[dict] = []
    for p, d in zip(pos, defaults):
        params.append(_param_dict(p, d))
    for p, d in zip(args.kwonlyargs, args.kw_defaults or []):
        params.append(_param_dict(p, d, keyword_only=True))
    if args.vararg:
        params.append({"name": f"*{args.vararg.arg}",
                       "annotation": unparse_safe(args.vararg.annotation),
                       "default": None, "injected": False, "varargs": True})
    if args.kwarg:
        params.append({"name": f"**{args.kwarg.arg}",
                       "annotation": unparse_safe(args.kwarg.annotation),
                       "default": None, "injected": False, "kwargs": True})

    return {
        "name": fn.name,                          # type: ignore[attr-defined]
        "is_async": isinstance(fn, ast.AsyncFunctionDef),
        "params": params,
        "returns": unparse_safe(getattr(fn, "returns", None)),
    }


def _param_dict(arg: ast.arg, default: Optional[ast.AST], *,
                keyword_only: bool = False) -> dict:
    """Describe one parameter for the inspector.

    Beyond name/type/default, we also surface dependency-injection
    metadata when the default is a call to ``Depends`` / ``Provide``
    / ``Inject``:

      - ``injected``    : True if the param is wired by a DI framework.
      - ``injector``    : The bare DI marker name (``Depends``, etc.).
      - ``provider``    : The function the DI marker resolves to —
                          e.g. ``Depends(get_db)`` -> ``"get_db"``.
                          Lets the UI link straight to the provider's
                          source instead of just saying "injected".
    """
    injected = False
    injector: Optional[str] = None
    provider: Optional[str] = None
    default_src = unparse_safe(default)
    if isinstance(default, ast.Call):
        fname = _callable_name(default.func)
        if fname in {"Depends", "Provide", "Inject"}:
            injected = True
            injector = fname
            if default.args:
                # First positional arg of Depends(...) is the provider.
                provider = unparse_safe(default.args[0])
    return {
        "name": arg.arg,
        "annotation": unparse_safe(arg.annotation),
        "default": default_src,
        "injected": injected,
        "injector": injector,
        "provider": provider,
        "keyword_only": keyword_only,
    }


def _callable_name(func: ast.AST) -> Optional[str]:
    if isinstance(func, ast.Name):      return func.id
    if isinstance(func, ast.Attribute): return func.attr
    return None


# --------------------------------------------------------------------------- #
# Dependency-injection chain resolution                                       #
# --------------------------------------------------------------------------- #


def _resolve_di_chain(sig: Dict[str, Any], graph: Graph,
                      *, max_depth: int = 5) -> None:
    """Walk every injected param's provider transitively, in-place.

    For each ``Depends(X)`` param, we look up ``X`` in the static
    graph, parse *its* signature, and repeat on any of its own DI
    params. Result is attached as ``param["di_chain"]`` — a list of
    ``{name, injector, provider, qname}`` dicts, inner providers first.

    Safety rails:
      * ``seen`` short-circuits cycles (``Depends(A)`` that eventually
        loops back to A — rare but cheap to guard against).
      * ``max_depth`` puts a hard cap so a pathological chain can't
        eat the web handler. 5 levels is already deeper than any
        realistic DI graph I've seen.
    """
    for param in sig.get("params", []):
        if not param.get("injected"):
            continue
        chain: List[Dict[str, Any]] = []
        seen: set = set()
        _walk_provider(param.get("provider"), graph, chain, seen,
                       depth=0, max_depth=max_depth)
        if chain:
            param["di_chain"] = chain


def _walk_provider(provider: Optional[str], graph: Graph,
                   out: List[Dict[str, Any]], seen: set,
                   *, depth: int, max_depth: int) -> None:
    """Resolve ``provider`` (a bare name like ``get_db``) to a graph
    node, append a chain link, and recurse into its DI params."""
    if provider is None or depth >= max_depth:
        return
    # The ``provider`` text is what ``ast.unparse`` emitted for the
    # first arg of ``Depends(...)``. It may be a qualified name
    # (``deps.get_db``) or a bare one; match on the trailing segment
    # against ``Node.label``, same heuristic the frontend uses for its
    # DI chip clicks.
    tail = provider.split(".")[-1]
    hit = next((n for n in graph.nodes.values() if n.label == tail), None)
    if hit is None or hit.id in seen:
        # Unknown provider → emit a stub link so the UI can still show
        # "Depends(get_settings)" even if the provider isn't in the
        # scan. Keeps the chain honest about what the code says.
        out.append({"provider": provider, "qname": None, "injected_params": []})
        return
    seen.add(hit.id)

    # Parse the provider's own signature to detect nested Depends(...).
    nested_injected: List[Dict[str, Any]] = []
    if hit.file and hit.line is not None:
        try:
            tree, _lines = _parse_file(hit.file)
            module_qname = _module_of(graph, hit)
            def_node = (_find_def(tree, hit.id, module_qname)
                        if module_qname else None)
            if isinstance(def_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                provider_sig = _signature(def_node)
                for p in provider_sig["params"]:
                    if p.get("injected"):
                        nested_injected.append({
                            "name":     p["name"],
                            "injector": p["injector"],
                            "provider": p["provider"],
                        })
        except (FileNotFoundError, SyntaxError):
            pass

    out.append({
        "provider":         provider,
        "qname":            hit.id,
        "injected_params":  nested_injected,
    })
    for np in nested_injected:
        _walk_provider(np["provider"], graph, out, seen,
                       depth=depth + 1, max_depth=max_depth)


# --------------------------------------------------------------------------- #
# Pydantic model attachment                                                   #
# --------------------------------------------------------------------------- #


def _attach_pydantic_fields(sig: Dict[str, Any], graph: Graph) -> None:
    """For each param, if its annotation names a known Pydantic class in
    the graph, attach that class's ``fields`` list in-place.

    The match is by *label* on the annotation's head token. We unwrap
    ``Optional[X]`` / ``List[X]`` / ``Annotated[X, ...]`` to their
    innermost type name so ``user: Optional[User]`` still surfaces the
    ``User`` fields. This is a purely textual heuristic — same design
    as the DI chain resolver — but it's honest about the limit: if the
    class isn't in the scan (external lib, dynamically generated),
    nothing is attached and the UI falls back to the bare annotation.
    """
    from evariste.scanner.openapi import _inherited_fields
    classes: Dict[str, Any] = {}
    for n in graph.nodes.values():
        if n.kind == "class":
            classes.setdefault(n.label, n)

    def model(ann: Optional[str]) -> Optional[Tuple[Any, List[Dict[str, Any]]]]:
        head = _annotation_head(ann) if ann else None
        cls = classes.get(head) if head else None
        fields = _inherited_fields(cls, classes) if cls is not None else []
        return (cls, fields) if fields else None

    for param in sig.get("params", []):
        hit = model(param.get("annotation"))
        if hit is not None:
            param["pydantic_fields"] = hit[1]
            param["model_qname"]     = hit[0].id
    hit = model(sig.get("returns"))
    if hit is not None:
        sig["returns_fields"]      = hit[1]
        sig["returns_model_qname"] = hit[0].id


# Simple type-annotation head extractor. Walks through common wrappers
# (``Optional``, ``List``, ``Annotated``, ``Union`` with None, …) to
# find the innermost plain name. Falls back to the full string if the
# parser trips — good enough for a UI heuristic.
_WRAPPER_HEADS = {"Optional", "List", "Sequence", "Iterable",
                  "Tuple", "Set", "FrozenSet", "Annotated"}


def _annotation_head(ann: str) -> Optional[str]:
    try:
        tree = ast.parse(ann, mode="eval").body
    except SyntaxError:
        return None
    # Walk through subscripts / Unions to the inner plain name.
    while True:
        if isinstance(tree, ast.Subscript):
            head = _name_of(tree.value)
            if head in _WRAPPER_HEADS:
                slc = tree.slice
                if isinstance(slc, ast.Tuple) and slc.elts:
                    tree = slc.elts[0]        # Annotated[X, ...] / Union[X, None]
                    continue
                tree = slc
                continue
            return head
        if isinstance(tree, ast.Name):
            return tree.id
        if isinstance(tree, ast.Attribute):
            return tree.attr                  # ``models.User`` → ``User``
        return None


def _name_of(n: ast.AST) -> Optional[str]:
    if isinstance(n, ast.Name):      return n.id
    if isinstance(n, ast.Attribute): return n.attr
    return None


# --------------------------------------------------------------------------- #
# Variable usage                                                              #
# --------------------------------------------------------------------------- #


def _variables(fn: ast.AST) -> Dict[str, Any]:
    """Return which names a function **reads** vs **writes** vs
    **treats as external**.

    This is the "what variables does this function actually touch?"
    answer. Three buckets the UI can render:

    * ``assigned``  — names written via ``x = ...``, ``for x in ...``,
                      ``with ... as x``, augmented assignments, etc.
    * ``read``      — names read in ``Load`` context (deduped).
    * ``external``  — ``read`` minus (params ∪ ``assigned``). These
                      are the module-level / closure / builtin names
                      the function depends on — the "globals it uses",
                      which are often the root cause of surprising
                      behavior in long-running services.

    Call targets (``foo()``) are excluded from all three sets because
    they're already surfaced as the graph's callee edges. We only care
    about *data* names here, not control flow.

    Implementation note: we use a single ``ast.NodeVisitor`` pass,
    tracking depth so we don't accidentally inspect variables of
    nested ``def``/``class`` bodies — those are separate scopes and
    would inflate the parent's "external" list with the child's
    locals. ``ast.walk`` doesn't give us that scope control, hence
    the explicit visitor.
    """
    params: set = set()
    args = fn.args   # type: ignore[attr-defined]
    for a in list(args.args) + list(args.kwonlyargs) + list(args.posonlyargs):
        params.add(a.arg)
    if args.vararg:
        params.add(args.vararg.arg)
    if args.kwarg:
        params.add(args.kwarg.arg)

    assigned: List[str] = []
    read: List[str] = []

    # Call targets — if we see ``foo(...)``, the Name node for ``foo``
    # is a Load, but we don't want to list it as a "variable". We
    # collect Call targets first to filter them out below.
    call_target_nodes: set = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            call_target_nodes.add(id(node.func))

    class _Scanner(ast.NodeVisitor):
        def __init__(self) -> None:
            self.depth = 0

        # Nested def/class are separate scopes — skip their bodies so
        # their locals don't leak into our analysis.
        def visit_FunctionDef(self, node):       # noqa: N802
            if self.depth > 0:
                return
            self.depth += 1
            self.generic_visit(node)
            self.depth -= 1
        visit_AsyncFunctionDef = visit_FunctionDef
        visit_ClassDef = visit_FunctionDef

        def visit_Name(self, node: ast.Name) -> None:   # noqa: N802
            if isinstance(node.ctx, ast.Store):
                if node.id not in assigned:
                    assigned.append(node.id)
            elif isinstance(node.ctx, ast.Load):
                if id(node) in call_target_nodes:
                    return
                if node.id not in read:
                    read.append(node.id)

    _Scanner().visit(fn)

    # "external" = names read from *outside* the function's own
    # vocabulary (params + things it assigned locally). These are the
    # globals / closures / builtins the function is coupled to.
    local_names = params | set(assigned)
    external = [n for n in read if n not in local_names]

    return {"assigned": assigned, "read": read, "external": external}


# --------------------------------------------------------------------------- #
# Code smells                                                                 #
# --------------------------------------------------------------------------- #

# Keep this list *small* on purpose. Pylint/Ruff exist; our job is the
# 20% of checks that give 80% of the "oh, that looks off" feeling.
_MAX_PARAMS  = 5
_MAX_LINES   = 50
_MAX_NESTING = 4


def _issues(fn: ast.AST, lines: List[str], start: int, end: int) -> List[dict]:
    out: List[dict] = []
    body_len = end - start + 1

    # 1) too many parameters
    args = fn.args        # type: ignore[attr-defined]
    n_params = len(args.args) + len(args.kwonlyargs)
    if n_params > _MAX_PARAMS:
        out.append(_issue("too-many-params", "warning",
            f"{n_params} parameters (>{_MAX_PARAMS})", start))

    # 2) long function
    if body_len > _MAX_LINES:
        out.append(_issue("long-function", "warning",
            f"{body_len} lines (>{_MAX_LINES})", start))

    # 3) mutable default argument — a classic Python footgun.
    #    ``args.defaults`` aligns with the *trailing* positional args,
    #    so we left-pad with ``None`` to make the indices match.
    pos_defaults = [None] * (len(args.args) - len(args.defaults)) + list(args.defaults)
    for param_node, default in list(zip(args.args, pos_defaults)) + \
                               list(zip(args.kwonlyargs, args.kw_defaults or [])):
        if isinstance(default, (ast.List, ast.Dict, ast.Set)):
            out.append(_issue("mutable-default", "error",
                f"parameter '{param_node.arg}' has a mutable default",
                getattr(default, "lineno", start)))

    # Walk the body once to catch everything else in a single pass.
    max_depth = 0

    class _Walker(ast.NodeVisitor):
        def __init__(self) -> None:
            self.depth = 0

        def _deeper(self, node: ast.AST) -> None:
            nonlocal max_depth
            self.depth += 1
            max_depth = max(max_depth, self.depth)
            self.generic_visit(node)
            self.depth -= 1

        # Statements that introduce new blocks → bump depth.
        visit_If    = _deeper
        visit_For   = _deeper
        visit_While = _deeper
        visit_With  = _deeper
        visit_Try   = _deeper

        def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:  # noqa: N802
            if node.type is None:
                out.append(_issue("bare-except", "warning",
                    "`except:` without an exception type", node.lineno))
            elif isinstance(node.type, ast.Name) and node.type.id == "Exception":
                # "except Exception: pass" — swallows everything silently.
                if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    out.append(_issue("broad-except", "warning",
                        "`except Exception: pass` hides all errors",
                        node.lineno))
            self.generic_visit(node)

        def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
            name = _callable_name(node.func)
            if name == "print":
                out.append(_issue("print-statement", "info",
                    "`print(...)` call (debug leftover?)", node.lineno))
            elif name in {"eval", "exec"}:
                out.append(_issue("dangerous-call", "error",
                    f"`{name}(...)` — arbitrary code execution",
                    node.lineno))
            self.generic_visit(node)

    _Walker().visit(fn)
    if max_depth > _MAX_NESTING:
        out.append(_issue("deep-nesting", "warning",
            f"nesting depth {max_depth} (>{_MAX_NESTING})", start))

    # TODO/FIXME in comments — plain-text regex on the body lines.
    todo_re = re.compile(r"#\s*(TODO|FIXME|HACK|XXX)\b[: ]?(.*)", re.IGNORECASE)
    for idx, line_text in enumerate(lines[start - 1:end], start=start):
        m = todo_re.search(line_text)
        if m:
            out.append(_issue(m.group(1).lower(), "info",
                (m.group(2) or "").strip() or m.group(1), idx))

    # Sort by line number so the UI renders them in file order.
    out.sort(key=lambda i: i["line"])
    return out


def _issue(kind: str, severity: str, message: str, line: int) -> dict:
    return {"kind": kind, "severity": severity, "message": message, "line": line}


# --------------------------------------------------------------------------- #
# Edge / call-site inspection                                                 #
# --------------------------------------------------------------------------- #


def call_sites(source_id: str, target_id: str, *,
               graph: Graph = GRAPH) -> Dict[str, Any]:
    """Return the lines in ``source_id``'s file where ``target_id`` is called."""
    source_node = graph.nodes.get(source_id)
    edge = graph.find_edge(source_id, target_id)
    if source_node is None or edge is None or source_node.file is None:
        raise KeyError((source_id, target_id))

    try:
        _tree, lines = _parse_file(source_node.file)
    except (FileNotFoundError, SyntaxError):
        lines = []

    sites = []
    for ln in edge.call_lines:
        snippet = lines[ln - 1] if 0 < ln <= len(lines) else ""
        sites.append({"line": ln, "snippet": snippet.rstrip()})

    return {
        "source": source_id,
        "target": target_id,
        "kind": edge.kind,                # "call" | "reads" | "writes"
        "file": source_node.file,
        "sites": sites,
    }
