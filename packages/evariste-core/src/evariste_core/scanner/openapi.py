"""Emit an OpenAPI 3.1 spec directly from the static graph."""
from __future__ import annotations

import ast
import os
import re
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from evariste_core.graph.model import Graph, Node, base_names


# A method we recognise.  Anything else (``HEAD``, ``OPTIONS``,
# ``WEBSOCKET``, …) is passed through verbatim as long as it parses.
_KNOWN_METHODS: frozenset = frozenset(
    {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS", "TRACE"}
)

# Express/Spring style ``:id`` → OpenAPI style ``{id}``.
_COLON_PARAM_RE = re.compile(r":([A-Za-z_][A-Za-z0-9_]*)")
_BRACE_PARAM_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")

# Return-annotation extraction from a ``signature`` string like ``(x: int, body: UserCreate) -> User``.
_RETURN_ANNOT_RE = re.compile(r"->\s*([^:]+?)\s*$")

# Simple annotation → OpenAPI primitive map.  Keys are stripped of
# whitespace and ``typing.`` / module prefixes before lookup.
_PRIMITIVE_MAP: Dict[str, Dict[str, Any]] = {
    "str": {"type": "string"},
    "int": {"type": "integer"},
    "float": {"type": "number"},
    "bool": {"type": "boolean"},
    "bytes": {"type": "string", "format": "byte"},
    "datetime": {"type": "string", "format": "date-time"},
    "date": {"type": "string", "format": "date"},
    "UUID": {"type": "string", "format": "uuid"},
    "uuid.UUID": {"type": "string", "format": "uuid"},
    "Any": {},
    "None": {"type": "null"},
}


def _parse_route(route: str) -> Optional[Tuple[str, str]]:
    """Split ``'POST /users/{id}'`` into ``('post', '/users/{id}')``."""
    if not route:
        return None
    parts = route.strip().split(None, 1)
    if len(parts) != 2:
        return None
    method, path = parts[0].upper(), parts[1]
    if method not in _KNOWN_METHODS:
        return None
    # Normalise ``:id`` → ``{id}`` so one spec compares cleanly across
    # Python and TS backends.
    path = _COLON_PARAM_RE.sub(r"{\1}", path)
    return method.lower(), path


def _path_params(path: str) -> List[str]:
    """Return path-parameter names in order, deduplicated."""
    seen: List[str] = []
    for m in _BRACE_PARAM_RE.finditer(path):
        name = m.group(1)
        if name not in seen:
            seen.append(name)
    return seen


def _strip_annotation(raw: Optional[str]) -> str:
    """Strip ``Optional[...]`` and whitespace from a type-hint string."""
    if raw is None:
        return ""
    text = raw.strip()
    for wrapper in ("Optional[", "typing.Optional["):
        if text.startswith(wrapper) and text.endswith("]"):
            return text[len(wrapper):-1].strip()
    return text


def _is_optional(raw: Optional[str]) -> bool:
    """``True`` when the annotation is ``Optional[...]`` or ``... | None``."""
    if raw is None:
        return False
    text = raw.strip()
    if text.startswith(("Optional[", "typing.Optional[")):
        return True
    # ``X | None`` or ``None | X`` — PEP 604 union.
    if "|" in text and "None" in {p.strip() for p in text.split("|")}:
        return True
    return False


def _is_list_annotation(raw: str) -> Optional[str]:
    """Return the inner type when ``raw`` is a ``List[X]`` / ``list[X]``."""
    for wrapper in ("List[", "list[", "typing.List[", "Sequence[", "typing.Sequence["):
        if raw.startswith(wrapper) and raw.endswith("]"):
            return raw[len(wrapper):-1].strip()
    return None


def _index_schema_classes(graph: Graph, scope_prefix: Optional[str]) -> Dict[str, Node]:
    """Build ``{short_name: class_node}`` for every Pydantic class in scope."""
    repo = None
    if scope_prefix:
        repo = (scope_prefix.split("::", 1)[0] + "::" if "::" in scope_prefix
                else scope_prefix.split(".", 1)[0] + ".")
    out: Dict[str, Node] = {}
    for node in graph.nodes.values():
        if node.kind != "class":
            continue
        if repo and not node.id.startswith(repo):
            continue
        prev = out.get(node.label)
        if prev is not None and scope_prefix and (
                len(os.path.commonprefix([prev.id, scope_prefix]))
                >= len(os.path.commonprefix([node.id, scope_prefix]))):
            continue
        out[node.label] = node
    # Any class with ``fields`` (its own or a scanned base's) is a schema source — ``pydantic_model`` is the.
    merged = {label: _inherited_fields(node, out) for label, node in out.items()}
    return {label: (node if merged[label] == (node.fields or []) else replace(node, fields=merged[label]))
            for label, node in out.items() if merged[label]}


def _inherited_fields(cls: Node, classes: Dict[str, Node]) -> List[Dict[str, Any]]:
    """``cls``'s fields after its bases': a subclass field overrides a base field of the same name and keeps the base's."""
    fields: Dict[str, Dict[str, Any]] = {}
    seen: set = set()

    def walk(c: Node) -> None:
        if c.id in seen or len(seen) > 12:
            return
        seen.add(c.id)
        for base in reversed(base_names(c.signature)):
            parent = classes.get(base.rsplit(".", 1)[-1])
            if parent is not None:
                walk(parent)
        for f in c.fields or ():
            if f.get("name"):
                fields[f["name"]] = f

    walk(cls)
    return list(fields.values())


def _schema_from_annotation(
    annotation: str,
    schemas: Dict[str, Node],
    emitted: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Translate a Python type string into an OpenAPI schema fragment."""
    text = _strip_annotation(annotation)
    nullable = _is_optional(annotation)

    # Lists first — their inner type still has to be resolved below.
    inner = _is_list_annotation(text)
    if inner is not None:
        return {
            "type": "array",
            "items": _schema_from_annotation(inner, schemas, emitted),
        }

    # Primitive map.
    primitive = _PRIMITIVE_MAP.get(text)
    if primitive is not None:
        out: Dict[str, Any] = dict(primitive)
        if nullable and "type" in out:
            out["nullable"] = True
        return out

    # Known class in the current scope → $ref and emit its schema once.
    cls = schemas.get(text)
    if cls is not None:
        if text not in emitted:
            emitted[text] = _class_to_schema(cls, schemas, emitted)
        ref: Dict[str, Any] = {"$ref": f"#/components/schemas/{text}"}
        return ref

    # Unknown — pass the annotation string through so the diff can
    # still see when it *changes*, even if we can't type-check it.
    return {"type": "object", "x-annotation": text}


def _class_to_schema(
    cls: Node,
    schemas: Dict[str, Node],
    emitted: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """One Pydantic class → one OpenAPI ``object`` schema."""
    properties: Dict[str, Any] = {}
    required: List[str] = []
    for field in cls.fields or ():
        name = field.get("name")
        if not name:
            continue
        annotation = field.get("annotation") or ""
        properties[name] = _schema_from_annotation(annotation, schemas, emitted)
        # Pydantic treats "no default, no Optional" as required.  A
        # default of ``None`` is a value, so still not required.
        if not _has_default(field.get("default")) and not _is_optional(annotation):
            required.append(name)
    schema: Dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


def _body_param(
    endpoint: Node,
    schemas: Dict[str, Node],
    path_param_names: Sequence[str],
) -> Optional[Tuple[str, str]]:
    """Pick the parameter that carries the request body."""
    for pname, pmeta in (endpoint.params or {}).items():
        if pname in path_param_names:
            continue
        annotation = _strip_annotation((pmeta or {}).get("annotation"))
        if annotation in schemas:
            return pname, annotation
    return None


def _return_annotation(signature: Optional[str]) -> Optional[str]:
    """Pull the raw return type from a ``signature`` string."""
    if not signature:
        return None
    m = _RETURN_ANNOT_RE.search(signature)
    if not m:
        return None
    return m.group(1).strip()


def _has_default(text: Optional[str]) -> bool:
    """``= 3`` and ``Field(default=…)`` give a default; ``Field(...)`` and ``Field(min_length=1)`` do not, so the field."""
    if not text:
        return False
    try:
        call = ast.parse(text, mode="eval").body
    except SyntaxError:
        return True
    func = getattr(call, "func", None)
    if not isinstance(call, ast.Call) or getattr(func, "id", getattr(func, "attr", "")) != "Field":
        return True
    if call.args:
        return not (isinstance(call.args[0], ast.Constant) and call.args[0].value is Ellipsis)
    return any(k.arg in ("default", "default_factory") for k in call.keywords)


def _route_keyword(endpoint: Node, name: str) -> Optional[str]:
    """Source text of ``name=`` on the route decorator (``status_code=201``)."""
    for deco in endpoint.decorators or ():
        try:
            call = ast.parse(deco, mode="eval").body
        except SyntaxError:
            continue
        if isinstance(call, ast.Call):
            for k in call.keywords:
                if k.arg == name:
                    return ast.unparse(k.value)
    return None


def _status(endpoint: Node) -> str:
    """``status_code=`` (``201`` or ``status.HTTP_201_CREATED``), else FastAPI's 200."""
    m = re.search(r"\d{3}", _route_keyword(endpoint, "status_code") or "")
    return m.group(0) if m else "200"


def _endpoints_in_scope(
    graph: Graph,
    scope_prefix: Optional[str],
) -> List[Node]:
    """Deterministic list of endpoint nodes under ``scope_prefix``."""
    out = [
        node
        for node in graph.nodes.values()
        if node.kind == "endpoint" and node.route
        and (not scope_prefix or node.id.startswith(scope_prefix))
    ]
    # Sort by (method, path) so two scans of the same codebase diff
    # cleanly even if the walker visited files in different orders.
    out.sort(key=lambda n: (n.route or "", n.id))
    return out


def emit_openapi(
    graph: Graph,
    *,
    scope: Optional[str] = None,
    title: str = "Évariste-emitted spec",
    version: str = "0.0.0",
) -> Dict[str, Any]:
    """Build an OpenAPI 3.1 document from ``graph``."""
    schemas = _index_schema_classes(graph, scope)
    emitted_schemas: Dict[str, Dict[str, Any]] = {}
    paths: Dict[str, Dict[str, Any]] = {}

    for endpoint in _endpoints_in_scope(graph, scope):
        parsed = _parse_route(endpoint.route or "")
        if parsed is None:
            continue
        method, path = parsed
        path_params = _path_params(path)
        operation: Dict[str, Any] = {"operationId": endpoint.id, "summary": endpoint.label}
        if endpoint.docstring:
            operation["description"] = endpoint.docstring
        if path_params:
            operation["parameters"] = [
                {"name": name, "in": "path", "required": True, "schema": {"type": "string"}}
                for name in path_params
            ]
        if (body := _body_param(endpoint, schemas, path_params)) is not None:
            _, body_class = body
            _schema_from_annotation(body_class, schemas, emitted_schemas)
            operation["requestBody"] = {
                "required": True,
                "content": {"application/json": {"schema": {"$ref": f"#/components/schemas/{body_class}"}}},
            }
        return_anno = _route_keyword(endpoint, "response_model") or _return_annotation(endpoint.signature)
        response_schema = _schema_from_annotation(return_anno, schemas, emitted_schemas) if return_anno else {}
        operation["responses"] = {
            _status(endpoint): {"description": "ok", "content": {"application/json": {"schema": response_schema}}}
        }
        paths.setdefault(path, {})[method] = operation

    from evariste_core.watermark import watermark_token

    doc: Dict[str, Any] = {
        "openapi": "3.1.0",
        "info": {
            "title": title,
            "version": version,
            "x-schema-rev": watermark_token(f"{title}:{version}:{len(paths)}"),
        },
        "paths": paths,
    }
    if emitted_schemas:
        doc["components"] = {"schemas": dict(sorted(emitted_schemas.items()))}
    return doc


__all__ = ["emit_openapi"]
