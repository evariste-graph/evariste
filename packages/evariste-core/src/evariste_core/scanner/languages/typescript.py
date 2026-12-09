"""Tree-sitter–based JavaScript / TypeScript / JSX / TSX scanner."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Local import so a Python-only install of evariste doesn't pay the tree-sitter import cost.
try:                                                                   # pragma: no cover - import path
    from tree_sitter import Language, Node as TSNode, Parser
    import tree_sitter_javascript
    import tree_sitter_typescript
    _IMPORT_ERROR: Optional[str] = None
except Exception as e:                                                 # pragma: no cover
    Language = Parser = TSNode = object  # type: ignore[misc,assignment]
    tree_sitter_javascript = tree_sitter_typescript = None  # type: ignore[assignment]
    _IMPORT_ERROR = f"{type(e).__name__}: {e}"

from evariste_core.graph.model import Edge, Graph, Node
from evariste_core.scanner.languages._common import TypedScopeVisitor, resolve_typed_pending


# Parser cache

_PARSER_CACHE: dict[str, Parser] = {}

# File extensions we claim. Each maps to the grammar key in ``_languages()``.
EXTS_JS = {".js", ".jsx", ".mjs", ".cjs"}
EXTS_TS = {".ts", ".tsx", ".cts", ".mts"}
SUPPORTED_EXTS = EXTS_JS | EXTS_TS


def _languages() -> dict[str, Any]:
    """Return the language → grammar PyCapsule map."""
    if tree_sitter_javascript is None:                                 # pragma: no cover
        return {}
    return {
        "js":  tree_sitter_javascript.language(),
        "ts":  tree_sitter_typescript.language_typescript(),
        "tsx": tree_sitter_typescript.language_tsx(),
    }


def _parser_for(file: Path) -> Parser:
    """Pick the right grammar for a given path's extension."""
    ext = file.suffix.lower()
    if ext in EXTS_JS:
        key = "js"
    elif ext == ".tsx":
        key = "tsx"
    elif ext in {".ts", ".cts", ".mts"}:
        key = "ts"
    else:
        raise ValueError(f"unsupported extension {ext!r} for {file}")
    if key in _PARSER_CACHE:
        return _PARSER_CACHE[key]
    if _IMPORT_ERROR:
        raise RuntimeError(
            f"tree-sitter not importable: {_IMPORT_ERROR}. "
            "Install with: pip install tree-sitter tree-sitter-javascript "
            "tree-sitter-typescript"
        )
    lang = Language(_languages()[key])
    p = Parser(lang)
    _PARSER_CACHE[key] = p
    return p


# Module qname derivation


# tsconfig.json path alias resolution


def _strip_jsonc(text: str) -> str:
    """Strip ``//`` and ``/* ... */`` comments + trailing commas from a JSONC document so :func:`json.loads` can parse it."""
    # Block comments first (greedy strip; handles multi-line).
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    # Line comments (``//``).
    out: List[str] = []
    in_string = False
    for line in text.splitlines():
        cleaned = []
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == '"' and (i == 0 or line[i - 1] != "\\"):
                in_string = not in_string
                cleaned.append(ch)
            elif not in_string and ch == "/" and i + 1 < len(line) and line[i + 1] == "/":
                break  # rest of line is comment
            else:
                cleaned.append(ch)
            i += 1
        out.append("".join(cleaned))
    text = "\n".join(out)
    # Trailing commas before } or ].
    text = re.sub(r",(\s*[}\]])", r"\1", text)
    return text


def _load_tsconfig(directory: Path) -> Optional[Dict[str, Any]]:
    """Return the parsed contents of ``directory/tsconfig.json``, or ``None`` if it doesn't exist or fails to parse."""
    p = directory / "tsconfig.json"
    if not p.is_file():
        return None
    try:
        import json
        text = p.read_text(encoding="utf-8", errors="replace")
        return json.loads(_strip_jsonc(text))
    except Exception:
        return None


def _find_tsconfig_dir(file: Path, root: Path) -> Optional[Path]:
    """Walk from ``file``'s directory up to ``root`` looking for a ``tsconfig.json``."""
    cur = file.parent.resolve()
    root = root.resolve()
    while True:
        if (cur / "tsconfig.json").is_file():
            return cur
        if cur == root:
            return None
        if cur.parent == cur:  # filesystem root
            return None
        cur = cur.parent


def _resolve_with_tsconfig(
    importer: Path, root: Path, source: str, graph: Graph
) -> Optional[str]:
    """Map ``source`` (a non-relative import specifier) through the nearest tsconfig's ``compilerOptions.paths``."""
    cache: Dict[Path, Optional[Tuple[Path, Dict[str, Any]]]] = getattr(
        graph, "_ts_tsconfig_cache", None
    )
    if cache is None:
        cache = {}
        graph._ts_tsconfig_cache = cache  # type: ignore[attr-defined]

    importer_dir = importer.parent.resolve()
    if importer_dir in cache:
        entry = cache[importer_dir]
    else:
        ts_dir = _find_tsconfig_dir(importer, root)
        if ts_dir is None:
            cache[importer_dir] = None
            return None
        cfg = _load_tsconfig(ts_dir)
        if cfg is None:
            cache[importer_dir] = None
            return None
        entry = (ts_dir, cfg)
        cache[importer_dir] = entry
    if entry is None:
        return None
    ts_dir, cfg = entry

    co = cfg.get("compilerOptions") or {}
    paths = co.get("paths") or {}
    base_url = co.get("baseUrl") or "."

    base_dir = (ts_dir / base_url).resolve()

    for pattern, replacements in paths.items():
        if not isinstance(replacements, list) or not replacements:
            continue
        replacement = replacements[0]
        # Two pattern shapes — exact string and ``prefix/*``.
        if pattern.endswith("/*"):
            prefix = pattern[:-1]  # keep trailing slash → ``@/``
            if source.startswith(prefix):
                rest = source[len(prefix):]
                if replacement.endswith("/*"):
                    repl = replacement[:-1] + rest
                else:
                    repl = replacement + "/" + rest
                target = (base_dir / repl).resolve()
                try:
                    return str(target.relative_to(root.resolve()))
                except ValueError:
                    return None
        elif pattern == source:
            target = (base_dir / replacement).resolve()
            try:
                return str(target.relative_to(root.resolve()))
            except ValueError:
                return None
    return None


def _module_qname(file: Path, root: Path) -> str:
    """Map ``src/components/Button.tsx`` (relative to ``root``) to ``src.components.Button``."""
    try:
        rel = file.relative_to(root).with_suffix("")
    except ValueError:
        rel = file.with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] in {"index"}:
        parts.pop()
    return ".".join(parts) if parts else file.stem


# Endpoint pattern (Express / Koa / Hapi / Fastify)

_ROUTE_VERBS = frozenset({
    "get", "post", "put", "patch", "delete", "options", "head",
    "all", "use",  # Express middleware
})

# Generic wrappers we unwrap when extracting variable types.
_TS_GENERIC_WRAPPERS = {
    "Promise", "Awaited", "Maybe", "Option", "Optional",
    "Observable", "Subject", "BehaviorSubject", "ReplaySubject",
    "Ref",   # React useRef<T> wraps T behind .current; intentionally
             # not unwrapping that (it's .current.method, depth-2).
}

# NestJS controller/method decorators.
_NESTJS_VERBS: dict[str, str] = {
    "Get": "GET", "Post": "POST", "Put": "PUT", "Patch": "PATCH",
    "Delete": "DELETE", "Options": "OPTIONS", "Head": "HEAD",
    "All": "*",
}

# Top-of-file pragma directives we surface. Modern Next.js / React
# Server Components use ``"use client"`` and ``"use server"`` to
# split the runtime — the agent question "is this a client
# component?" needs them visible without the user opening the file.
_FILE_DIRECTIVES = frozenset({"use client", "use server", "use strict"})

# React hooks whose second argument is a dependency array.
_REACT_HOOKS_WITH_DEPS = frozenset({
    "useEffect", "useLayoutEffect", "useMemo", "useCallback",
    "useImperativeHandle", "useInsertionEffect",
})


def _extract_url_literal(node: "TSNode", source: bytes) -> Optional[str]:
    """Best-effort URL extraction from the first arg of an HTTP call."""
    if node.type == "string":
        # In tree-sitter-typescript ``string`` nodes look like
        # ``'"…"'`` — the surrounding quotes are part of ``.text``.
        raw = source[node.start_byte:node.end_byte].decode("utf-8", "replace")
        if len(raw) >= 2 and raw[0] in ("'", '"') and raw[-1] == raw[0]:
            return raw[1:-1]
        return raw
    if node.type == "template_string":
        # Concatenate literal chunks; substitute template holes.
        pieces: List[str] = []
        cursor = node.start_byte + 1  # skip opening backtick
        for child in node.children:
            if child.type == "template_substitution":
                # Emit text up to the ``${``.
                if child.start_byte > cursor:
                    pieces.append(
                        source[cursor:child.start_byte].decode("utf-8", "replace"),
                    )
                pieces.append("{}")
                cursor = child.end_byte
        # Trailing text run before the closing backtick.
        end = node.end_byte - 1  # skip closing backtick
        if cursor < end:
            pieces.append(source[cursor:end].decode("utf-8", "replace"))
        return "".join(pieces) or None
    return None


def _http_receiver_matches(obj_name: str) -> bool:
    """True if ``axios`` / ``this.http`` / ``$http`` looks like an HTTP client."""
    if not obj_name:
        return False
    if obj_name in _HTTP_METHOD_RECEIVERS:
        return True
    return obj_name.rsplit(".", 1)[-1] in _HTTP_METHOD_RECEIVERS


def _object_pairs(v: "_TsVisitor", obj: "TSNode") -> Dict[str, "TSNode"]:
    """``{ url: x, item }`` → ``{"url": value_node, "item": node}``."""
    out: Dict[str, TSNode] = {}
    for child in obj.named_children:
        if child.type == "pair":
            key = child.child_by_field_name("key")
            val = child.child_by_field_name("value")
            if key is None or val is None:
                continue
            name = v._text(key)
            if len(name) >= 2 and name[0] in ("'", '"', "`") and name[-1] == name[0]:
                name = name[1:-1]
            out[name] = val
        elif child.type == "shorthand_property_identifier":
            out[v._text(child)] = child
    return out


# Generic URL evaluation + HTTP-wrapper inference

# Object keys that carry the URL in an options-object call.
_URL_KEYS = ("url", "uri", "path", "endpoint", "route", "href")
# Object keys whose presence means the request sends a body.
_BODY_KEYS = frozenset({"body", "data", "item", "payload", "json", "form"})
# Constant names / owners that look like they hold a URL.
_URLISH_RE = re.compile(r"url|uri|path|endpoint|route|api|href", re.I)
_FUNCTION_NODE_TYPES = frozenset({
    "function_declaration", "function_expression", "function",
    "arrow_function", "method_definition", "generator_function",
    "generator_function_declaration",
})

UrlPart = Tuple[str, ...]


def _collect_pattern_names(v: "_TsVisitor", node: "TSNode", out: set) -> None:
    t = node.type
    if t in ("identifier", "shorthand_property_identifier_pattern"):
        out.add(v._text(node))
    elif t in ("required_parameter", "optional_parameter"):
        pat = node.child_by_field_name("pattern")
        if pat is not None:
            _collect_pattern_names(v, pat, out)
    elif t == "pair_pattern":
        val = node.child_by_field_name("value")
        if val is not None:
            _collect_pattern_names(v, val, out)
    elif t == "assignment_pattern":
        left = node.child_by_field_name("left")
        if left is not None:
            _collect_pattern_names(v, left, out)
    elif t in ("object_pattern", "array_pattern", "rest_pattern"):
        for c in node.named_children:
            _collect_pattern_names(v, c, out)


def _enclosing_params(v: "_TsVisitor", node: "TSNode") -> set:
    """Parameter names of the innermost function around ``node``."""
    cur = node.parent
    while cur is not None and cur.type not in _FUNCTION_NODE_TYPES:
        cur = cur.parent
    if cur is None:
        return set()
    params = cur.child_by_field_name("parameters") or \
        cur.child_by_field_name("parameter")
    out: set = set()
    if params is None:
        return out
    if params.type == "identifier":
        out.add(v._text(params))
        return out
    for c in params.named_children:
        _collect_pattern_names(v, c, out)
    return out


def _url_parts(v: "_TsVisitor", node: Optional["TSNode"], params: set) -> List[UrlPart]:
    """Evaluate a URL expression into parts (see block comment above)."""
    if node is None:
        return [("dyn",)]
    t = node.type
    if t == "string":
        return [("lit", _extract_url_literal(node, v.source) or "")]
    if t == "template_string":
        parts: List[UrlPart] = []
        cursor = node.start_byte + 1
        for child in node.children:
            if child.type == "template_substitution":
                if child.start_byte > cursor:
                    parts.append(("lit", v.source[cursor:child.start_byte]
                                  .decode("utf-8", "replace")))
                inner = child.named_children[0] if child.named_children else None
                parts.extend(_url_parts(v, inner, params))
                cursor = child.end_byte
        end = node.end_byte - 1
        if cursor < end:
            parts.append(("lit", v.source[cursor:end].decode("utf-8", "replace")))
        return parts
    if t in ("parenthesized_expression", "non_null_expression",
             "as_expression", "satisfies_expression"):
        inner = node.named_children[0] if node.named_children else None
        return _url_parts(v, inner, params)
    if t == "binary_expression":
        op = node.child_by_field_name("operator")
        if op is None or v._text(op) != "+":
            return [("dyn",)]
        return (_url_parts(v, node.child_by_field_name("left"), params)
                + _url_parts(v, node.child_by_field_name("right"), params))
    if t in ("identifier", "shorthand_property_identifier"):
        name = v._text(node)
        if name in params:
            return [("param", name)]
        return [("key", name, "")]
    if t == "member_expression":
        prop = node.child_by_field_name("property")
        obj = node.child_by_field_name("object")
        root = obj
        while root is not None and root.type == "member_expression":
            root = root.child_by_field_name("object")
        if root is not None and root.type == "identifier" and v._text(root) in params:
            return [("param", v._text(root))]
        owner = ""
        if obj is not None:
            if obj.type == "member_expression":
                oprop = obj.child_by_field_name("property")
                owner = v._text(oprop) if oprop is not None else ""
            elif obj.type == "identifier":
                owner = v._text(obj)
        return [("key", v._text(prop) if prop is not None else "", owner)]
    return [("dyn",)]


def _only_base_plus_param(parts: List[UrlPart]) -> bool:
    """``BASE + path`` / ``'$base/$path'``: a parameter supplies the path and the call itself writes no path text, so the."""
    has_param = any(p[0] == "param" for p in parts)
    wrote_path = any(p[0] == "lit" and re.search(r"[A-Za-z]", p[1]) for p in parts)
    return has_param and not wrote_path


def _is_forward(parts: Optional[List[UrlPart]]) -> bool:
    """True when the URL is only the enclosing function's own parameter."""
    return bool(parts) and all(p[0] in ("param", "dyn") for p in parts) \
        and any(p[0] == "param" for p in parts)


def _worth_recording(parts: List[UrlPart]) -> bool:
    """Keep args that could still be a URL once constants are known: a forwarded parameter, a path-like literal, or a name."""
    for p in parts:
        if p[0] in ("param", "key"):
            return True
        if p[0] == "lit" and "/" in p[1]:
            return True
    return False


def _arg_summary(v: "_TsVisitor", arg: "TSNode", params: set) -> Optional[dict]:
    """What a call argument tells us about the URL and verb it carries."""
    if arg.type == "object":
        pairs = _object_pairs(v, arg)
        url_node = next((pairs[k] for k in _URL_KEYS if k in pairs), None)
        if url_node is None:
            return None
        method = None
        mnode = pairs.get("method")
        if mnode is not None:
            raw = _extract_url_literal(mnode, v.source)
            if raw and raw.upper() in ("GET", "POST", "PUT", "PATCH",
                                       "DELETE", "HEAD", "OPTIONS"):
                method = raw.upper()
        return {"kind": "obj", "url": _url_parts(v, url_node, params),
                "keys": sorted(pairs), "method": method}
    parts = _url_parts(v, arg, params)
    if not _worth_recording(parts):
        return None
    return {"kind": "val", "url": parts}


def _record_string_constants(v: "_TsVisitor", name: str, owner: str,
                             value: "TSNode", depth: int = 0) -> None:
    """``X = '/a'`` and ``API = { users: '/u', nested: { … } }``."""
    while value.type in ("as_expression", "satisfies_expression",
                         "parenthesized_expression") and value.named_children:
        value = value.named_children[0]
    if value.type in ("string", "template_string"):
        lit = _extract_url_literal(value, v.source)
        if lit and "{}" not in lit:
            v._url_constants.append((name, owner, lit))
    elif value.type == "object" and depth < 2:
        for key, child in _object_pairs(v, value).items():
            if child.type != "shorthand_property_identifier":
                _record_string_constants(v, key, name, child, depth + 1)


class _UrlConstants:
    """Lookup over every string constant in the scan."""

    def __init__(self, triples: List[Tuple[str, str, str]]) -> None:
        self.by_qual: Dict[Tuple[str, str], set] = {}
        self.by_leaf: Dict[str, set] = {}
        for leaf, owner, val in triples:
            self.by_qual.setdefault((owner, leaf), set()).add(val)
            self.by_leaf.setdefault(leaf, set()).add(val)

    def get(self, leaf: str, owner: str) -> Optional[str]:
        # Exact owner first, then a module-level constant of that name.
        for key in ((owner, leaf), ("", leaf)):
            vals = self.by_qual.get(key)
            if vals and len(vals) == 1:
                return next(iter(vals))
        if not (_URLISH_RE.search(leaf) or _URLISH_RE.search(owner)):
            return None
        vals = self.by_leaf.get(leaf)
        if vals and len(vals) == 1:
            return next(iter(vals))
        return None


def _resolve_url(parts: Optional[List[UrlPart]], consts: _UrlConstants) -> Optional[str]:
    """Parts → ``/a/{}/b``. Leading unknowns (a base URL we can't see) drop."""
    if not parts:
        return None
    pieces: List[Optional[str]] = []
    for p in parts:
        if p[0] == "lit":
            pieces.append(p[1])
        elif p[0] == "key":
            pieces.append(consts.get(p[1], p[2]))
        else:
            pieces.append(None)
    while pieces and not pieces[0]:
        pieces.pop(0)
    if not pieces:
        return None
    url = re.sub(r"(?:\{\})+", "{}", "".join("{}" if x is None else x for x in pieces))
    if not re.search(r"[A-Za-z]", url.replace("{}", "")):
        return None
    return _coerce_http_path(url)


def _http_member_call(v: "_TsVisitor", fn: Optional["TSNode"]) -> Optional[Tuple[str, str]]:
    """``this.http.get`` → ``("http", "get")``; None if not an HTTP client verb."""
    if fn is None or fn.type != "member_expression":
        return None
    obj = v._named_child(fn, "object")
    prop = v._named_child(fn, "property")
    if obj is None or prop is None:
        return None
    verb_lc = v._text(prop).lower()
    obj_name = v._text(obj)
    if verb_lc not in _HTTP_VERBS or not _http_receiver_matches(obj_name):
        return None
    return obj_name.rsplit(".", 1)[-1], verb_lc


def _defer_http_prim(v: "_TsVisitor", call: "TSNode", url_node: "TSNode",
                     method: str, client: str, has_body: Optional[bool]) -> None:
    """Queue a primitive HTTP call whose URL is not a plain literal."""
    params = _enclosing_params(v, call)
    v._http_prims.append({
        "caller": v._scope[-1], "line": v._line(call),
        "url": _url_parts(v, url_node, params), "method": method,
        "client": client, "has_body": has_body, "has_params": bool(params),
    })


def _coerce_http_path(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        return raw
    if "://" not in raw and not raw.startswith("/"):
        return "/" + raw
    return raw


# HTTP client-call capture (for cross-repo front↔back linking)
_HTTP_METHOD_RECEIVERS = frozenset({
    "axios", "http", "$http", "https",  # $http = AngularJS
    "HttpClient",                       # Angular (this.http / this.httpClient)
    "client", "api",                    # very common local aliases
})
_HTTP_VERBS = {
    "get": "GET", "post": "POST", "put": "PUT", "patch": "PATCH",
    "delete": "DELETE", "head": "HEAD", "options": "OPTIONS",
    "request": "*",   # generic dispatcher — method comes from the arg
}
_FETCH_LIKE = frozenset({"fetch"})  # bare-function HTTP clients

# Regex that recognises the ``method`` key inside a fetch options object literal.
_FETCH_METHOD_RE = re.compile(
    r"""method\s*:\s*['"]([A-Za-z]+)['"]""",
    re.VERBOSE,
)


# Visitor


class _TsVisitor(TypedScopeVisitor):
    """Recursive-descent walker over a tree-sitter parse tree."""

    def __init__(self, module: str, file: str, root: Path, graph: Graph,
                 source: bytes) -> None:
        self.module = module
        self.file = file
        self.root = root
        self.graph = graph
        self.source = source
        # Scope stack: [module, class?, function?, ...].
        self._scope: List[str] = [module]
        # Import map: local-name → fully-qualified target qname.
        self._imports: Dict[str, str] = {}
        # Variable-type stack.
        self._var_types: List[Dict[str, str]] = [{}]
        # Pending Express-style route registrations seen in this file.
        self._pending_routes: List[Tuple[str, str, str]] = []  # (verb, path, target_qname)
        # Pending call edges.
        self._pending_calls: List[Tuple[str, List[str], int, Optional[str], List[str]]] = []
        # Per-class field-type registry: ``class_qname → {field: type_local}``.
        self._field_types_by_class: Dict[str, Dict[str, str]] = {}
        # File-level directives (``"use client"``, ``"use server"``).
        self._directives: List[str] = []
        # NestJS @Controller prefix stack (one entry per nested class).
        self._nestjs_prefix: List[str] = []
        # Hook-call collection for the React-rules-of-hooks linter.
        self._hook_calls: List[Tuple[str, List[str], int, TSNode, Optional[TSNode]]] = []
        # HTTP call sites collected in this file.
        self._http_calls: List[Dict[str, Any]] = []
        # (leaf, owner, value) for every string class field / module const / object-literal entry.
        self._url_constants: List[Tuple[str, str, str]] = []
        # Primitive HTTP calls whose URL is not a literal, and calls that pass something URL-shaped to a function.
        self._http_prims: List[Dict[str, Any]] = []
        self._call_sites: List[Dict[str, Any]] = []
        graph.add_node(Node(id=module, label=module.rsplit(".", 1)[-1],
                            kind="module", file=file, line=1))

    # ----- top-level entry -------------------------------------------------- #

    def visit(self, root: TSNode) -> None:
        self._walk(root)
        self._apply_pending_routes()

    def _walk(self, node: TSNode) -> None:
        h = _DISPATCH.get(node.type)
        if h is not None:
            h(self, node)
        else:
            for c in node.children:
                self._walk(c)

    def _named_child(self, node: TSNode, field: str) -> Optional[TSNode]:
        return node.child_by_field_name(field)

    def _resolve_import_path(self, source: str) -> Optional[str]:
        """Convert an import source string into a project module qname."""
        if source.startswith("."):
            target = (Path(self.file).parent / source).resolve()
        else:
            aliased = _resolve_with_tsconfig(Path(self.file), self.root, source, self.graph)
            if aliased is None:
                return None
            target = (self.root / aliased).resolve()
        if target.suffix.lower() in SUPPORTED_EXTS:
            target = target.with_suffix("")
        try:
            parts = list(target.relative_to(self.root).parts)
        except ValueError:
            return None
        if parts and parts[-1] == "index":
            parts.pop()
        return ".".join(parts) if parts else None

    def _add_function(self, qname: str, name: str, node: TSNode, *,
                      kind: str = "function",
                      signature: Optional[str] = None,
                      decorators: Optional[List[str]] = None,
                      route: Optional[str] = None) -> None:
        self._emit_symbol(qname, name, kind, node, signature=signature, decorators=decorators, route=route)

    def _add_class(self, qname: str, name: str, node: TSNode, *,
                   bases: Optional[str] = None,
                   decorators: Optional[List[str]] = None) -> None:
        self._emit_symbol(qname, name, "class", node, signature=bases, decorators=decorators)

    def _add_call_edge(self, target_name: str, line: int,
                       receiver: Optional[str] = None,
                       chain: Optional[List[str]] = None) -> None:
        """Queue a call edge for end-of-file resolution."""
        if not target_name:
            return
        if self._current == self.module:
            return
        type_local = (
            self._resolve_var_type(receiver)
            if receiver and receiver != "this" else None
        )
        self._pending_calls.append(
            (target_name, list(self._scope), line, type_local, chain or [])
        )

    def hand_off_pending(self, sink: List["_PendingCall"],
                         field_types_sink: Dict[str, Dict[str, str]]) -> None:
        """Push every queued call into a graph-level sink list."""
        prefix = self.module + "."
        imports_snapshot = dict(self._imports)
        for target_name, scope, line, type_local, chain in self._pending_calls:
            sink.append((
                prefix, target_name, scope, line, type_local,
                imports_snapshot, self.module, list(chain),
            ))
        for class_qname, fmap in self._field_types_by_class.items():
            existing = field_types_sink.setdefault(class_qname, {})
            existing.update(fmap)

    # ----- pending Express routes ------------------------------------------ #

    def _apply_pending_routes(self) -> None:
        """Re-tag any handler we saw registered as a route."""
        for verb, path, target in self._pending_routes:
            same_mod_id = f"{self.module}.{target}"
            cand_id = same_mod_id if same_mod_id in self.graph.nodes else target
            existing = self.graph.nodes.get(cand_id)
            if existing is None:
                # Synthesize a stub endpoint if we never saw the handler
                # body — still useful for "list endpoints" answers.
                self.graph.add_node(Node(
                    id=cand_id, label=target, kind="endpoint",
                    file=self.file, parent=self.module,
                    route=f"{verb.upper()} {path}",
                ))
                continue
            # Upgrade in place: kind=endpoint, attach route.
            existing.kind = "endpoint"
            existing.route = f"{verb.upper()} {path}"


# Per-node handlers


def _h_function_declaration(v: _TsVisitor, node: TSNode) -> None:
    """``function foo(...) { ... }`` — top-level or nested."""
    name_node = v._named_child(node, "name")
    if name_node is None:
        # Anonymous default-export function — name it after the file.
        name = "<anonymous>"
    else:
        name = v._text(name_node)
    qname = v._qname(name)
    sig = _signature_text(v, node)
    v._add_function(qname, name, node, signature=sig)
    v._push(qname)
    body = v._named_child(node, "body")
    if body is not None:
        v._walk(body)
    v._pop()


def _h_method_definition(v: _TsVisitor, node: TSNode) -> None:
    """Class method: ``method() { ... }`` inside a class body."""
    name_node = v._named_child(node, "name")
    if name_node is None:
        return
    name = v._text(name_node)
    qname = v._qname(name)
    sig = _signature_text(v, node)

    decorators_text, decorators_with_args = _collect_decorators(v, node)

    route: Optional[str] = None
    for d_name, d_arg in decorators_with_args:
        if d_name in _NESTJS_VERBS:
            verb = _NESTJS_VERBS[d_name]
            path_lit = d_arg or ""
            prefix = v._nestjs_prefix[-1] if v._nestjs_prefix else ""
            route = _compose_route_ts(verb, path_lit, prefix)
            break

    kind = "endpoint" if route else "function"
    v._add_function(qname, name, node, kind=kind,
                    signature=sig, decorators=decorators_text, route=route)
    v._push(qname)
    body = v._named_child(node, "body")
    if body is not None:
        v._walk(body)
    v._pop()


def _h_class_declaration(v: _TsVisitor, node: TSNode) -> None:
    """``class Foo extends Bar { ... }``."""
    name_node = v._named_child(node, "name")
    if name_node is None:
        return
    name = v._text(name_node)
    qname = v._qname(name)
    heritage = v._named_child(node, "heritage") or v._named_child(node, "class_heritage")
    bases = v._text(heritage) if heritage is not None else None

    decorators_text, decorators_with_args = _collect_decorators(v, node)

    # NestJS @Controller('/api') prefix — single-positional string arg is the route base.
    nest_prefix = ""
    for d_name, d_arg in decorators_with_args:
        if d_name == "Controller" and d_arg is not None:
            nest_prefix = d_arg
            break

    v._add_class(qname, name, node, bases=bases, decorators=decorators_text)

    v._push(qname)
    v._nestjs_prefix.append(nest_prefix)
    body = v._named_child(node, "body")
    if body is not None:
        v._walk(body)
    v._nestjs_prefix.pop()
    v._pop()


def _collect_decorators(
    v: _TsVisitor, node: TSNode
) -> Tuple[List[str], List[Tuple[str, Optional[str]]]]:
    """Find decorators on a class declaration or a method definition."""
    text: List[str] = []
    with_args: List[Tuple[str, Optional[str]]] = []
    for c in node.children:
        if c.type == "decorator":
            name, arg = _decorator_name_and_arg(v, c)
            if name:
                text.append("@" + name)
                with_args.append((name, arg))
    if text:
        return text, with_args
    return _collect_decorators_around(v, node)


def _collect_decorators_around(
    v: _TsVisitor, node: TSNode
) -> Tuple[List[str], List[Tuple[str, Optional[str]]]]:
    """Walk siblings and children of the parent looking for ``decorator`` nodes that *precede* ``node``."""
    text: List[str] = []
    with_args: List[Tuple[str, Optional[str]]] = []
    parent = node.parent
    if parent is None:
        return text, with_args
    target_id = node.id if hasattr(node, "id") else None
    found_target = False
    decorators_buffer: List[TSNode] = []
    for c in parent.children:
        if (target_id is not None and getattr(c, "id", None) == target_id) or c is node:
            found_target = True
            break
        if c.type == "decorator":
            decorators_buffer.append(c)
        else:
            decorators_buffer = []
    if not found_target:
        return text, with_args
    for d in decorators_buffer:
        name, arg = _decorator_name_and_arg(v, d)
        if name:
            text.append("@" + name)
            with_args.append((name, arg))
    return text, with_args


def _decorator_name_and_arg(v: _TsVisitor, dec: TSNode) -> Tuple[Optional[str], Optional[str]]:
    """Pull ``(name, first_string_arg)`` out of a tree-sitter ``decorator`` node."""
    inner = dec.named_children[0] if dec.named_children else None
    if inner is None:
        return None, None
    if inner.type == "identifier":
        return v._text(inner), None
    if inner.type == "member_expression":
        prop = inner.child_by_field_name("property")
        return (v._text(prop) if prop is not None else None), None
    if inner.type == "call_expression":
        fn = inner.child_by_field_name("function")
        if fn is None:
            return None, None
        if fn.type == "identifier":
            name = v._text(fn)
        elif fn.type == "member_expression":
            prop = fn.child_by_field_name("property")
            name = v._text(prop) if prop is not None else None
        else:
            name = None
        if name is None:
            return None, None
        # First positional string literal → the path.
        args = inner.child_by_field_name("arguments")
        arg_str: Optional[str] = None
        if args is not None:
            for a in args.named_children:
                if a.type == "string":
                    arg_str = _strip_string_quotes(v._text(a))
                    break
                # Non-string arg blocks the path; bail to avoid
                # accidentally classifying a NestJS Body() as a route.
                break
        return name, arg_str
    return None, None


def _strip_string_quotes(s: str) -> str:
    if len(s) >= 2 and s[0] == s[-1] and s[0] in {'"', "'", "`"}:
        return s[1:-1]
    return s


def _compose_route_ts(verb: str, path: str, prefix: str) -> str:
    """Compose a NestJS-style route from verb + class prefix + method path."""
    if path and not path.startswith("/"):
        path = "/" + path
    if prefix and not prefix.startswith("/"):
        prefix = "/" + prefix
    full = (prefix.rstrip("/") + path) if prefix else path
    if not full:
        full = "/"
    return f"{verb} {full}"


def _h_property_signature(v: _TsVisitor, node: TSNode) -> None:
    """``svc: Service;`` / ``private svc: Service;`` / ``public svc = new Service();`` in a class body."""
    name_node = node.child_by_field_name("name")
    type_node = node.child_by_field_name("type")
    if name_node is None:
        return
    field_name = v._text(name_node)
    type_local = _type_from_annotation(v, type_node)
    if type_local is None:
        # Initializer-driven type — same logic as variable_declarator
        # for the ``= new Foo()`` shape.
        value = node.child_by_field_name("value")
        if value is not None and value.type == "new_expression":
            cons = value.child_by_field_name("constructor")
            if cons is not None and cons.type == "identifier":
                type_local = v._text(cons)
    if type_local:
        v._record_var_type(field_name, type_local)
        owning_class = v._current
        if owning_class is not None:
            fmap = v._field_types_by_class.setdefault(owning_class, {})
            fmap[field_name] = type_local
    value = node.child_by_field_name("value")
    if value is not None:
        owning = v._current or ""
        _record_string_constants(v, field_name, owning.rsplit(".", 1)[-1], value)
    # Walk children — the value might contain calls (a default
    # initializer expression that calls factories etc.).
    for c in node.children:
        v._walk(c)


def _h_namespace_or_module(v: _TsVisitor, node: TSNode) -> None:
    """``namespace Foo { ... }`` / ``module Foo { ... }`` (legacy)."""
    name_node = node.child_by_field_name("name")
    if name_node is None:
        for c in node.children:
            v._walk(c)
        return
    name = v._text(name_node)
    qname = v._qname(name)
    v._add_class(qname, name, node, bases=None)
    v._push(qname)
    body = node.child_by_field_name("body")
    if body is not None:
        v._walk(body)
    v._pop()


def _h_enum_declaration(v: _TsVisitor, node: TSNode) -> None:
    """``enum Color { Red, Green = 'g', Blue }``."""
    name_node = node.child_by_field_name("name")
    if name_node is None:
        return
    name = v._text(name_node)
    qname = v._qname(name)
    v._add_class(qname, name, node, bases=None)
    v._push(qname)
    body = node.child_by_field_name("body")
    if body is not None:
        for c in body.named_children:
            # Enum members are ``property_identifier`` for bare names (``Red``) or ``enum_assignment`` for explicit.
            if c.type == "property_identifier":
                m_name = v._text(c)
                m_qname = f"{qname}.{m_name}"
                v.graph.add_node(Node(
                    id=m_qname, label=m_name, kind="function",
                    file=v.file, line=v._line(c), parent=qname,
                    signature="<enum_member>",
                ))
                v.graph.add_edge(Edge(
                    source=qname, target=m_qname, kind="contains",
                ))
            elif c.type == "enum_assignment":
                ident = c.child_by_field_name("name")
                if ident is not None:
                    m_name = v._text(ident)
                    m_qname = f"{qname}.{m_name}"
                    v.graph.add_node(Node(
                        id=m_qname, label=m_name, kind="function",
                        file=v.file, line=v._line(c), parent=qname,
                        signature="<enum_member>",
                    ))
                    v.graph.add_edge(Edge(
                        source=qname, target=m_qname, kind="contains",
                    ))
    v._pop()


def _h_program(v: _TsVisitor, node: TSNode) -> None:
    """Top-level program node — looks for leading ``"use client"`` / ``"use server"`` directives before walking children."""
    for c in node.children:
        if c.type == "expression_statement":
            inner = c.named_children[0] if c.named_children else None
            if inner is not None and inner.type == "string":
                lit = _strip_string_quotes(v._text(inner))
                if lit in _FILE_DIRECTIVES:
                    v._directives.append(lit)
                    continue
            # The first non-directive expression ends the directive prologue.
            break
        if c.type not in {"comment", "hash_bang_line"}:
            break
    if v._directives:
        # Stamp the module node's decorators with the directives so they show up in inspect / seek (mirrors how Java.
        mod_node = v.graph.nodes.get(v.module)
        if mod_node is not None:
            mod_node.decorators = list(v._directives)
    for c in node.children:
        v._walk(c)


def _h_variable_declarator(v: _TsVisitor, node: TSNode) -> None:
    """``const foo = () => ...`` / ``const foo = function() {...}`` / ``const u = new Util()`` / ``const u: Util = makeIt()``."""
    name_node = v._named_child(node, "name")
    value_node = v._named_child(node, "value")
    type_node = v._named_child(node, "type")  # TS type_annotation
    if name_node is None:
        for c in node.children:
            v._walk(c)
        return
    name = v._text(name_node)

    # Type tracking — extract a local class identifier from either the TS annotation or the ``new ...`` initializer.
    type_local = _type_from_annotation(v, type_node)
    if type_local is None and value_node is not None and \
            value_node.type == "new_expression":
        cons = v._named_child(value_node, "constructor")
        if cons is not None:
            if cons.type == "identifier":
                type_local = v._text(cons)
            elif cons.type == "generic_type":
                # ``new Map<K, V>()`` — head is the actual class.
                # Unwrap if it's a known wrapper, otherwise use head.
                head = cons.child_by_field_name("name")
                if head is None and cons.named_children:
                    head = cons.named_children[0]
                if head is not None and head.type == "identifier":
                    head_name = v._text(head)
                    if head_name in _TS_GENERIC_WRAPPERS:
                        # Pull inner type from type_arguments.
                        for c in cons.named_children:
                            if c.type == "type_arguments":
                                for tc in c.named_children:
                                    inner = _extract_ts_type_local(v, tc)
                                    if inner is not None:
                                        type_local = inner
                                        break
                                break
                        if type_local is None:
                            type_local = head_name
                    else:
                        type_local = head_name
    if type_local is None and value_node is not None and name_node.type == "identifier":
        # ``const api = useApi()`` — methods of the object a factory or hook returns are nested under it.
        call = value_node
        if call.type == "await_expression" and call.named_children:
            call = call.named_children[0]
        callee = v._named_child(call, "function") if call.type == "call_expression" else None
        if callee is not None and callee.type == "identifier":
            type_local = v._text(callee)
    if type_local:
        v._record_var_type(name, type_local)

    if value_node is None:
        return
    if len(v._scope) == 1:
        # Module scope only: a local ``const path = …`` inside some
        # function must not resolve URLs in another function.
        _record_string_constants(v, name, "", value_node)
    if value_node.type in {"arrow_function", "function_expression",
                           "function", "generator_function"}:
        # JS/TS lexical: a function expression assigned to a binding.
        qname = v._qname(name)
        sig = _signature_text(v, value_node)
        v._add_function(qname, name, node, signature=sig)
        v._push(qname)
        body = v._named_child(value_node, "body")
        if body is not None:
            v._walk(body)
        v._pop()
        return
    if value_node.type in {"class", "class_expression"}:
        qname = v._qname(name)
        v._add_class(qname, name, node)
        v._push(qname)
        body = v._named_child(value_node, "body")
        if body is not None:
            v._walk(body)
        v._pop()
        return
    # Otherwise just walk into the value (it might contain nested calls).
    v._walk(value_node)


def _h_import_statement(v: _TsVisitor, node: TSNode) -> None:
    """Parse a single ``import`` declaration into the visitor's :attr:`_imports` map."""
    src_str: Optional[str] = None
    clause: Optional[TSNode] = None
    for c in node.children:
        if c.type == "string":
            # Source string. Drill into ``string_fragment`` for the
            # raw value (avoids the surrounding quotes).
            for sc in c.named_children:
                if sc.type == "string_fragment":
                    src_str = v._text(sc)
                    break
        elif c.type == "import_clause":
            clause = c
    if src_str is None or clause is None:
        return  # side-effect-only import (no clause) — nothing to bind
    target_module = v._resolve_import_path(src_str)
    if target_module is None:
        return  # bare specifier
    for c in clause.named_children:
        t = c.type
        if t == "identifier":
            # Default import: ``import Name from './m'`` → bind ``Name`` to ``m.Name``.
            local = v._text(c)
            v._imports[local] = f"{target_module}.{local}"
        elif t == "named_imports":
            for spec in c.named_children:
                if spec.type != "import_specifier":
                    continue
                idents = [n for n in spec.named_children
                          if n.type == "identifier"]
                if not idents:
                    continue
                src_name = v._text(idents[0])
                local = v._text(idents[1]) if len(idents) > 1 else src_name
                v._imports[local] = f"{target_module}.{src_name}"
        elif t == "namespace_import":
            # ``import * as ns from './m'`` → ``ns`` *is* the module.
            for nc in c.named_children:
                if nc.type == "identifier":
                    v._imports[v._text(nc)] = target_module


def _type_from_annotation(v: _TsVisitor, type_node: Optional[TSNode]) -> Optional[str]:
    """Extract a local class name from a TS type annotation."""
    if type_node is None or type_node.type != "type_annotation":
        return None
    for c in type_node.named_children:
        return _extract_ts_type_local(v, c)
    return None


def _extract_ts_type_local(v: _TsVisitor, type_node: TSNode) -> Optional[str]:
    """Recursive helper: pull a local class identifier from a TS type AST node, unwrapping generics in."""
    t = type_node.type
    if t == "type_identifier":
        return v._text(type_node)
    if t == "generic_type":
        head = type_node.child_by_field_name("name")
        if head is None and type_node.named_children:
            head = type_node.named_children[0]
        if head is None or head.type != "type_identifier":
            return None
        head_name = v._text(head)
        if head_name not in _TS_GENERIC_WRAPPERS:
            return head_name
        # Unwrap: pull the type-arguments list and recurse.
        for c in type_node.named_children:
            if c.type == "type_arguments":
                for tc in c.named_children:
                    inner = _extract_ts_type_local(v, tc)
                    if inner is not None:
                        return inner
                break
        return head_name
    return None


# Constructors that open a long-lived channel to a route.
_CHANNEL_CTORS = frozenset({"WebSocket", "EventSource"})


def _channel_path(url: Optional[str]) -> Optional[str]:
    """``{}//{}/user/x?t={}`` or ``wss://host/user/x`` → ``/user/x?t={}``."""
    if not url:
        return None
    if "//" in url:
        rest = url.split("//", 1)[1]
        url = rest[rest.find("/"):] if "/" in rest else ""
    while url.startswith("{}"):
        url = url[2:]
    return url if url.startswith("/") and url != "/" else None


def _h_new_expression(v: _TsVisitor, node: TSNode) -> None:
    """``new WebSocket(`${proto}//${host}/user/…`)`` → an ``http_calls`` entry, so the socket's route has the hook that."""
    ctor = v._named_child(node, "constructor")
    args = v._named_child(node, "arguments")
    if ctor is not None and args is not None and v._text(ctor) in _CHANNEL_CTORS:
        kids = list(args.named_children)
        path = _channel_path(_extract_url_literal(kids[0], v.source)) if kids else None
        if path:
            v._http_calls.append({
                "method": "GET", "url": path,
                "line": v._line(node), "client": v._text(ctor),
                "caller": v._scope[-1],
            })
    for c in node.children:
        v._walk(c)


def _h_call_expression(v: _TsVisitor, node: TSNode) -> None:
    """``foo()`` / ``obj.method()`` / ``app.get('/x', handler)``."""
    fn = v._named_child(node, "function")
    args = v._named_child(node, "arguments")
    target_name: Optional[str] = None
    receiver: Optional[str] = None
    chain: List[str] = []
    if fn is not None:
        target_name, receiver, chain = _extract_callee(v, fn)
    if target_name:
        v._add_call_edge(target_name, v._line(node),
                         receiver=receiver, chain=chain)

    # React hook-call capture for the rules-of-hooks linter.
    if target_name in _REACT_HOOKS_WITH_DEPS and args is not None:
        kids = list(args.named_children)
        cb = kids[0] if len(kids) >= 1 else None
        deps = kids[1] if len(kids) >= 2 else None
        if cb is not None and cb.type in {"arrow_function",
                                          "function_expression",
                                          "function"}:
            v._hook_calls.append(
                (target_name, list(v._scope), v._line(node), cb, deps)
            )

    # HTTP-client call capture — the front→back linking primitive.
    if target_name in _FETCH_LIKE and args is not None:
        kids = list(args.named_children)
        if kids:
            url = _extract_url_literal(kids[0], v.source)
            method = "GET"  # fetch default
            has_body: Optional[bool] = None
            if len(kids) >= 2 and kids[1].type == "object":
                # Best-effort textual scan of the options-object slice for a ``method: '…'`` pair.
                opts_txt = v.source[kids[1].start_byte:kids[1].end_byte].decode(
                    "utf-8", "replace")
                m = _FETCH_METHOD_RE.search(opts_txt)
                if m:
                    method = m.group(1).upper()
                has_body = "body" in _object_pairs(v, kids[1])
            elif len(kids) >= 2:
                method = "*"  # options built elsewhere — verb unknown
            if url is not None and not url.startswith("{}"):
                v._http_calls.append({
                    "method": method, "url": url,
                    "line": v._line(node), "client": "fetch",
                    "caller": v._scope[-1],
                })
            else:
                _defer_http_prim(v, node, kids[0], method, "fetch", has_body)
        is_http_prim = True
    elif _http_member_call(v, fn) is not None:
        # ``axios.get(...)`` / ``this.http.post(...)`` / ``api.delete``.
        client, verb_lc = _http_member_call(v, fn)
        kids = list(args.named_children) if args is not None else []
        url = _extract_url_literal(kids[0], v.source) if kids else None
        if url is not None and not url.startswith("{}"):
            v._http_calls.append({
                "method": _HTTP_VERBS[verb_lc], "url": url,
                "line": v._line(node), "client": client,
                "caller": v._scope[-1],
            })
        elif kids:
            has_body = len(kids) >= 2 if verb_lc in ("post", "put", "patch") else None
            _defer_http_prim(v, node, kids[0], _HTTP_VERBS[verb_lc], client, has_body)
        is_http_prim = True
    else:
        is_http_prim = False

    if not is_http_prim and target_name and args is not None and args.named_children:
        # Any other call that passes something URL-shaped.
        params = _enclosing_params(v, node)
        summaries = []
        for i, arg in enumerate(args.named_children):
            summ = _arg_summary(v, arg, params)
            if summ is not None:
                summ["index"] = i
                summaries.append(summ)
        if summaries:
            v._call_sites.append({
                "target": target_name, "caller": v._scope[-1],
                "line": v._line(node), "args": summaries,
            })

    # Express-style route registration: app.get('/x', handlerName) We recognise *this* shape only — the dotted.
    if fn is not None and fn.type == "member_expression":
        prop = v._named_child(fn, "property")
        verb = v._text(prop) if prop is not None else ""
        if verb in _ROUTE_VERBS and args is not None:
            arg_kids = [c for c in args.named_children]
            if len(arg_kids) >= 2 and arg_kids[0].type in {"string"}:
                # Strip the surrounding quotes.
                path = v._text(arg_kids[0])
                if (path.startswith("'") and path.endswith("'")) or \
                   (path.startswith('"') and path.endswith('"')):
                    path = path[1:-1]
                handler = arg_kids[1]
                if handler.type == "identifier":
                    handler_name = v._text(handler)
                    v._pending_routes.append((verb, path, handler_name))

    # Recurse into both function and args so nested calls / JSX get
    # picked up too (``foo(<Bar/>)`` should record both).
    if fn is not None:
        v._walk(fn)
    if args is not None:
        v._walk(args)


def _h_jsx_opening_or_self_closing(v: _TsVisitor, node: TSNode) -> None:
    """``<Foo .../>`` or ``<Foo>...</Foo>`` — record render as a call."""
    name_node = v._named_child(node, "name")
    if name_node is None:
        return
    target = v._text(name_node)
    # Skip lowercase HTML elements (``<div>``, ``<span>`` etc.).
    head = target.split(".", 1)[0]
    if head and head[0].islower():
        # Still walk children so attributes' expressions get visited.
        for c in node.children:
            v._walk(c)
        return
    v._add_call_edge(target, v._line(node))
    for c in node.children:
        v._walk(c)


# Dispatch table: node.type → handler.

_DISPATCH = {
    # Top-of-file directive detection.
    "program":                        _h_program,
    # Functions / classes / methods
    "function_declaration":           _h_function_declaration,
    "function":                       _h_function_declaration,
    "generator_function_declaration": _h_function_declaration,
    "method_definition":              _h_method_definition,
    "class_declaration":              _h_class_declaration,
    "abstract_class_declaration":     _h_class_declaration,  # TS
    "variable_declarator":            _h_variable_declarator,
    # TS-specific declarations
    "interface_declaration":          _h_class_declaration,
    "internal_module":                _h_namespace_or_module,  # ``namespace Foo``
    "ambient_declaration":            _h_namespace_or_module,
    "module":                         _h_namespace_or_module,  # ``module Foo``
    "enum_declaration":               _h_enum_declaration,
    # Class-body field declarations (carry types for chain resolution).
    "public_field_definition":        _h_property_signature,
    "property_signature":             _h_property_signature,
    # Imports — populate the file-local cross-file resolution map.
    "import_statement":               _h_import_statement,
    # Calls / JSX
    "call_expression":                _h_call_expression,
    "new_expression":                 _h_new_expression,
    "jsx_self_closing_element":       _h_jsx_opening_or_self_closing,
    "jsx_opening_element":            _h_jsx_opening_or_self_closing,
}


# Type alias for the post-scan pending-call entries.
_PendingCall = Tuple[str, str, List[str], int, Optional[str],
                     Dict[str, str], str, List[str]]


# Helpers used inside handlers


def _signature_text(v: _TsVisitor, node: TSNode) -> Optional[str]:
    """Best-effort textual signature for a function-like node."""
    params = v._named_child(node, "parameters")
    if params is None:
        return None
    return v._text(params)


def _extract_callee(v: _TsVisitor, fn: TSNode) -> Tuple[Optional[str], Optional[str], List[str]]:
    """Return ``(target_name, receiver_name, chain)`` for a call's function expr."""
    t = fn.type
    if t == "identifier":
        return v._text(fn), None, []
    if t == "member_expression":
        prop = v._named_child(fn, "property")
        obj = v._named_child(fn, "object")
        target = v._text(prop) if prop is not None else None
        receiver: Optional[str] = None
        chain: List[str] = []
        if obj is None:
            return target, None, []
        if obj.type in {"identifier", "this"}:
            receiver = v._text(obj)
        elif obj.type == "member_expression":
            # Multi-hop chain — flatten the inner expression.
            chain = _flatten_member_chain(v, obj)
            if chain:
                receiver = chain[0]
        return target, receiver, chain
    if t in {"this", "super"}:
        return None, None, []
    if t == "new_expression":
        callee = v._named_child(fn, "constructor")
        if callee is not None:
            tgt, recv, chain = _extract_callee(v, callee)
            return tgt, recv, chain
    return None, None, []


def _flatten_member_chain(v: _TsVisitor, node: TSNode) -> List[str]:
    """Flatten a JS/TS ``member_expression`` chain into a left-to-right identifier list."""
    parts: List[str] = []
    cur: TSNode = node
    while cur.type == "member_expression":
        prop = cur.child_by_field_name("property")
        obj = cur.child_by_field_name("object")
        if prop is None or obj is None or prop.type != "property_identifier":
            return []
        parts.append(v._text(prop))
        cur = obj
    if cur.type in {"identifier", "this"}:
        parts.append(v._text(cur))
    else:
        return []
    parts.reverse()
    return parts


# Public entry points


def scan_file(path: Path, root: Path, graph: Graph) -> None:
    """Parse a single ``.js/.jsx/.ts/.tsx`` file and merge into ``graph``."""
    if path.suffix.lower() not in SUPPORTED_EXTS:
        raise ValueError(f"unsupported extension: {path}")
    if _IMPORT_ERROR:
        raise RuntimeError(
            f"tree-sitter not importable: {_IMPORT_ERROR}. "
            "Install with: pip install tree-sitter tree-sitter-javascript "
            "tree-sitter-typescript"
        )
    try:
        source = path.read_bytes()
    except OSError:
        return
    try:
        parser = _parser_for(path)
    except RuntimeError:
        return
    try:
        tree = parser.parse(source)
    except Exception:
        # Don't let a malformed source file break a multi-file scan — tree-sitter is error-tolerant but the wrappers.
        return
    qname = _module_qname(path, root)
    visitor = _TsVisitor(module=qname, file=str(path), root=root,
                         graph=graph, source=source)
    visitor.visit(tree.root_node)

    # Stash this file's pending call edges for the post-scan resolver.
    sink = getattr(graph, "_ts_pending_calls", None)
    if sink is None:
        sink = []
        graph._ts_pending_calls = sink  # type: ignore[attr-defined]
    field_types_sink = getattr(graph, "_ts_field_types", None)
    if field_types_sink is None:
        field_types_sink = {}
        graph._ts_field_types = field_types_sink  # type: ignore[attr-defined]
    imports_by_class = getattr(graph, "_ts_imports_by_class", None)
    if imports_by_class is None:
        imports_by_class = {}
        graph._ts_imports_by_class = imports_by_class  # type: ignore[attr-defined]
    file_imports = dict(visitor._imports)
    file_module = visitor.module
    for class_qname in visitor._field_types_by_class.keys():
        imports_by_class[class_qname] = (file_imports, file_module)
    visitor.hand_off_pending(sink, field_types_sink)
    for attr, items in (("_ts_url_constants", visitor._url_constants),
                        ("_ts_http_prims", visitor._http_prims),
                        ("_ts_call_sites", visitor._call_sites)):
        sink = getattr(graph, attr, None)
        if sink is None:
            sink = []
            setattr(graph, attr, sink)
        sink.extend(items)
    # Hook-call collection for the React rules-of-hooks linter (consumed
    # by :func:`find_hook_issues` on demand).
    hooks_sink = getattr(graph, "_ts_hook_calls", None)
    if hooks_sink is None:
        hooks_sink = []
        graph._ts_hook_calls = hooks_sink  # type: ignore[attr-defined]
    for hook_name, scope, line, cb_node, deps_node in visitor._hook_calls:
        # Snapshot text now while we still have the source bytes; the tree-sitter node references would dangle once.
        cb_text = source[cb_node.start_byte:cb_node.end_byte].decode(
            "utf-8", errors="replace"
        )
        deps_list: Optional[List[str]] = None
        if deps_node is not None and deps_node.type == "array":
            deps_list = []
            for d in deps_node.named_children:
                if d.type == "identifier":
                    deps_list.append(
                        source[d.start_byte:d.end_byte].decode(
                            "utf-8", errors="replace"
                        )
                    )
                # Member-access deps (``state.value``) we record as the full text so the linter can compare; these still.
                elif d.type == "member_expression":
                    deps_list.append(
                        source[d.start_byte:d.end_byte].decode(
                            "utf-8", errors="replace"
                        )
                    )
        hooks_sink.append((hook_name, str(path), line, list(scope),
                           cb_text, deps_list, _hook_names(cb_node, source)))

    # Attribute captured HTTP client calls onto their enclosing scope node.
    for hc in visitor._http_calls:
        caller = hc.pop("caller", None)
        if caller is None or caller not in graph.nodes:
            continue
        node = graph.nodes[caller]
        if node.http_calls is None:
            node.http_calls = []
        node.http_calls.append(hc)


def _attach_http(graph: Graph, caller: Optional[str], rec: Dict[str, Any]) -> None:
    node = graph.nodes.get(caller) if caller else None
    if node is None:
        return
    if node.http_calls is None:
        node.http_calls = []
    if rec not in node.http_calls:
        node.http_calls.append(rec)


def _resolve_http_wrappers(graph: Graph) -> None:
    """Turn deferred HTTP primitives and URL-carrying call sites into ``http_calls`` once every file has contributed constants."""
    consts = _UrlConstants(getattr(graph, "_ts_url_constants", []))
    prims: List[Dict[str, Any]] = getattr(graph, "_ts_http_prims", [])
    sites: List[Dict[str, Any]] = getattr(graph, "_ts_call_sites", [])
    graph._ts_http_prims = []  # type: ignore[attr-defined]
    graph._ts_call_sites = []  # type: ignore[attr-defined]

    wrapper_verbs: Dict[str, set] = {}  # scope qname → verbs
    for p in prims:
        url = _resolve_url(p["url"], consts)
        if url and _only_base_plus_param(p["url"]):
            url = None
        if url:
            rec = {"method": p["method"], "url": url, "line": p["line"],
                   "client": p["client"]}
            if p["method"] == "*" and p.get("has_body") is not None:
                rec["has_body"] = p["has_body"]
            _attach_http(graph, p["caller"], rec)
        elif p["has_params"]:
            wrapper_verbs.setdefault(p["caller"], set()).add(p["method"])

    def by_label() -> Dict[str, set]:
        out: Dict[str, set] = {}
        for scope, verbs in wrapper_verbs.items():
            out.setdefault(scope.rsplit(".", 1)[-1], set()).update(verbs)
        return out

    for _ in range(8):
        labels = by_label()
        changed = False
        for s in sites:
            verbs = labels.get(s["target"])
            if not verbs or not any(_is_forward(a["url"]) for a in s["args"]):
                continue
            mine = wrapper_verbs.setdefault(s["caller"], set())
            if not verbs <= mine:
                mine.update(verbs)
                changed = True
        if not changed:
            break

    labels = by_label()
    for s in sites:
        verbs = labels.get(s["target"])
        if not verbs:
            continue
        for a in s["args"]:
            if _is_forward(a["url"]):
                break
            url = _resolve_url(a["url"], consts)
            if not url:
                continue
            method = a.get("method")
            if method is None and len(verbs) == 1 and "*" not in verbs:
                method = next(iter(verbs))
            if method is None:
                method = _HTTP_VERBS.get(s["target"].lower(), "*")
            rec: Dict[str, Any] = {"method": method, "url": url,
                                   "line": s["line"], "client": s["target"]}
            if method == "*" and a["kind"] == "obj":
                rec["has_body"] = bool(_BODY_KEYS & set(a["keys"]))
            _attach_http(graph, s["caller"], rec)
            break


def resolve_pending(graph: Graph) -> None:
    """Materialize every pending JS/TS call edge against the now-complete graph."""
    _resolve_http_wrappers(graph)
    resolve_typed_pending(
        graph,
        getattr(graph, "_ts_pending_calls", []),
        getattr(graph, "_ts_field_types", {}),
        getattr(graph, "_ts_imports_by_class", {}),
        has_wildcards=False,
    )
    graph._ts_pending_calls = []  # type: ignore[attr-defined]


# React rules-of-hooks: missing-deps detector


_JS_KEYWORDS = frozenset({
    "var", "let", "const", "function", "return", "if", "else", "for",
    "while", "do", "switch", "case", "break", "continue", "default",
    "true", "false", "null", "undefined", "new", "this", "super",
    "typeof", "instanceof", "in", "of", "delete", "void", "yield",
    "async", "await", "throw", "try", "catch", "finally", "class",
    "extends", "import", "export", "from", "as", "static", "public",
    "private", "protected", "readonly", "interface", "type", "enum",
    "namespace", "declare", "abstract",
})

_JS_BUILTINS = frozenset({
    "console", "window", "document", "globalThis", "self", "navigator",
    "Math", "JSON", "Object", "Array", "String", "Number", "Boolean",
    "Date", "RegExp", "Map", "Set", "WeakMap", "WeakSet", "Promise",
    "Symbol", "Error", "TypeError", "RangeError", "Infinity", "NaN",
    "isNaN", "isFinite", "parseInt", "parseFloat", "encodeURIComponent",
    "decodeURIComponent", "encodeURI", "decodeURI",
    "setTimeout", "setInterval", "clearTimeout", "clearInterval",
    "requestAnimationFrame", "cancelAnimationFrame",
    "fetch", "URL", "URLSearchParams", "FormData", "Blob", "File",
    "Headers", "Request", "Response", "WebSocket", "AbortController",
    "localStorage", "sessionStorage",
    # React itself + common React identifiers we should treat as stable.
    "React", "Fragment", "createPortal",
})


# Heuristic identifier-reference extractor.

_STRING_RE = re.compile(
    r'(?:"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|`(?:[^`\\]|\\.)*`)',
    re.DOTALL,
)
_LINE_COMMENT_RE = re.compile(r"//.*")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_IDENT_RE = re.compile(r"\b([A-Za-z_$][A-Za-z0-9_$]*)\b")
_DECL_KEYWORDS_RE = re.compile(
    r"\b(?:const|let|var|function|class)\s+([A-Za-z_$][A-Za-z0-9_$]*)"
)
_PARAM_RE = re.compile(r"\(([^)]*)\)")  # very crude — first paren-group


def _module_qname_from_id(qname: str) -> str:
    """Return the module-qname prefix of an arbitrary qname."""
    parts = qname.split(".")
    return ".".join(parts[:-1]) if len(parts) > 1 else qname


def _strip_js_strings_and_comments(src: str) -> str:
    src = _BLOCK_COMMENT_RE.sub(" ", src)
    src = _LINE_COMMENT_RE.sub(" ", src)
    src = _STRING_RE.sub('""', src)
    return src


def _free_idents_in_body(body: str) -> List[Tuple[str, int]]:
    """Return ``(name, char_offset)`` pairs of free identifier references in a function-expression source body."""
    cleaned = _strip_js_strings_and_comments(body)
    out: List[Tuple[str, int]] = []
    for m in _IDENT_RE.finditer(cleaned):
        name = m.group(1)
        if name in _JS_KEYWORDS:
            continue
        # Look back: is this a member access right-hand side?
        i = m.start()
        j = i - 1
        while j >= 0 and cleaned[j] == " ":
            j -= 1
        if j >= 0 and cleaned[j] == ".":
            continue
        if j >= 1 and cleaned[j] == "." and cleaned[j - 1] == "?":
            continue
        out.append((name, i))
    return out


def _decls_in_body(body: str) -> set:
    """Return the set of identifier names *declared* inside a callback body."""
    cleaned = _strip_js_strings_and_comments(body)
    decls = set()
    for m in _DECL_KEYWORDS_RE.finditer(cleaned):
        decls.add(m.group(1))
    # Function/arrow parameters — pull the first parenthesised group as a rough approximation.
    head_match = _PARAM_RE.search(cleaned)
    if head_match is not None:
        for raw in head_match.group(1).split(","):
            ident_match = _IDENT_RE.search(raw)
            if ident_match is not None:
                decls.add(ident_match.group(1))
    return decls


_FUNCTION_NODES = frozenset({
    "arrow_function", "function_declaration", "function_expression", "function",
    "method_definition", "generator_function_declaration",
})
_STABLE_HOOKS = frozenset({"useState", "useReducer", "useRef", "useTransition"})


def _pattern_names(node: Optional[TSNode]) -> List[TSNode]:
    """The identifiers a binding pattern declares, not its defaults or keys."""
    if node is None:
        return []
    kind = node.type
    if kind in ("identifier", "shorthand_property_identifier_pattern"):
        return [node]
    if kind in ("assignment_pattern", "object_assignment_pattern"):
        return _pattern_names(node.child_by_field_name("left"))
    if kind == "pair_pattern":
        return _pattern_names(node.child_by_field_name("value"))
    if kind in ("object_pattern", "array_pattern", "rest_pattern"):
        return [n for child in node.named_children for n in _pattern_names(child)]
    if kind in ("required_parameter", "optional_parameter"):
        return _pattern_names(node.child_by_field_name("pattern"))
    return []


def _param_names(fn: TSNode) -> List[TSNode]:
    single = fn.child_by_field_name("parameter")
    if single is not None:
        return _pattern_names(single)
    params = fn.child_by_field_name("parameters")
    return [n for p in (params.named_children if params else []) for n in _pattern_names(p)]


def _hook_names(cb: TSNode, source: bytes) -> Dict[str, List[str]]:
    """What the rules-of-hooks check needs, read off the syntax tree."""
    def text(n: TSNode) -> str:
        return source[n.start_byte:n.end_byte].decode("utf-8", errors="replace")

    comp = cb.parent
    while comp is not None and comp.type not in _FUNCTION_NODES:
        comp = comp.parent
    candidates: List[str] = []
    stable: List[str] = []
    if comp is not None:
        candidates += [text(n) for n in _param_names(comp)]
        body = comp.child_by_field_name("body")
        for stmt in (body.named_children if body is not None and body.type == "statement_block" else []):
            if stmt.type == "function_declaration" and stmt.child_by_field_name("name") is not None:
                candidates.append(text(stmt.child_by_field_name("name")))
            if stmt.type not in ("lexical_declaration", "variable_declaration"):
                continue
            for decl in stmt.named_children:
                if decl.type != "variable_declarator":
                    continue
                pattern = decl.child_by_field_name("name")
                names = [text(n) for n in _pattern_names(pattern)]
                candidates += names
                value = decl.child_by_field_name("value")
                callee = value.child_by_field_name("function") if value is not None and value.type == "call_expression" else None
                hook = text(callee).rsplit(".", 1)[-1] if callee is not None else ""
                if hook == "useRef":
                    stable += names
                elif hook in _STABLE_HOOKS and pattern is not None and pattern.type == "array_pattern":
                    stable += names[1:]

    refs: List[str] = []
    local: List[str] = []
    stack = [cb]
    while stack:
        node = stack.pop()
        if node.type in ("identifier", "shorthand_property_identifier"):
            refs.append(text(node))
        if node.type in _FUNCTION_NODES:
            local += [text(n) for n in _param_names(node)]
        elif node.type == "variable_declarator":
            local += [text(n) for n in _pattern_names(node.child_by_field_name("name"))]
        stack.extend(reversed(node.named_children))
    return {"candidates": candidates, "stable": stable, "refs": refs, "local": local}


_DEP_ROOT_RE = re.compile(r"\s*([A-Za-z_$][A-Za-z0-9_$]*)")


def _dep_root(dep: str) -> str:
    """``state?.repos`` / ``a.b[0]`` / ``user!.id`` → the identifier it reads."""
    m = _DEP_ROOT_RE.match(dep)
    return m.group(1) if m else dep.strip()


def _hook_finding_from_tree(hook: str, deps: List[str], names: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Missing deps: component values the callback reads and the array omits."""
    excluded = set(names["stable"]) | set(names["local"])
    candidates = set(names["candidates"]) - excluded
    covered = {_dep_root(d) for d in deps}
    missing = list(dict.fromkeys(r for r in names["refs"] if r in candidates and r not in covered))
    refs = set(names["refs"])
    unused = ([d for d in deps if _dep_root(d) not in refs]
              if hook in ("useMemo", "useCallback") else [])
    return {"missing": missing, "unused": unused}


def find_hook_issues(graph: Graph) -> List[Dict[str, Any]]:
    """Return a list of rules-of-hooks findings for every captured hook call on the graph."""
    findings: List[Dict[str, Any]] = []
    hook_calls: List[Tuple[str, str, int, List[str], str, Optional[List[str]]]] = (
        getattr(graph, "_ts_hook_calls", [])
    )
    # Build a per-module map of top-level identifier names → True.
    # Used below to filter out stable refs from the missing-deps set.
    stable_by_module: Dict[str, set] = {}
    for nid, node in graph.nodes.items():
        if node.kind not in {"function", "class", "endpoint"}:
            continue
        # Top-level: parent is the module itself.
        if node.parent is None:
            continue
        if node.parent != _module_qname_from_id(node.parent):
            # Only direct children of a module qualify (no nested
            # functions / methods — those aren't stable across calls).
            pass
        # The check above is too strict; instead determine "top level"
        # by checking that the *parent* node is a module.
        parent = graph.nodes.get(node.parent)
        if parent is None or parent.kind != "module":
            continue
        stable_by_module.setdefault(node.parent, set()).add(node.label)

    for hook_name, file, line, scope, cb_text, deps, *tree in hook_calls:
        if tree and tree[0] and deps is not None:
            found = _hook_finding_from_tree(hook_name, deps, tree[0])
            if found["missing"] or found["unused"]:
                findings.append({"hook": hook_name, "file": file, "line": line,
                                 "scope": scope[-1] if scope else "",
                                 "kind": "deps-mismatch", **found})
            continue
        # The hook's enclosing module is the bottom of the scope stack.
        module_qname = scope[0] if scope else ""
        stable = stable_by_module.get(module_qname, set())
        free = _free_idents_in_body(cb_text)
        decls = _decls_in_body(cb_text)
        free_unique: List[str] = []
        seen = set()
        for name, _ in free:
            if (name in decls or name in _JS_BUILTINS or name in seen
                    or name in stable):
                continue
            seen.add(name)
            free_unique.append(name)
        if deps is None:
            # Hooks whose deps array is omitted *always* re-run; that is sometimes intentional, but more often a.
            findings.append({
                "hook": hook_name, "file": file, "line": line,
                "scope": scope[-1] if scope else "",
                "kind": "missing-deps-array",
                "free_idents": free_unique,
                "missing": [], "unused": [],
            })
            continue
        # Deps may include member-access expressions (``state.value``) — match those as a *prefix*: any free ident.
        deps_root_names = {_dep_root(d) for d in deps}
        missing = [n for n in free_unique if n not in deps_root_names]
        unused = [d for d in deps
                  if _dep_root(d) not in {n for n, _ in free}
                  and d not in {n for n, _ in free}]
        if missing or unused:
            findings.append({
                "hook": hook_name, "file": file, "line": line,
                "scope": scope[-1] if scope else "",
                "kind": "deps-mismatch",
                "missing": missing,
                "unused": unused,
            })
    return findings
