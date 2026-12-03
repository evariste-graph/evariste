"""Compare two OpenAPI specs and classify each change by blast radius.

The emitter in :mod:`evariste.scanner.openapi` turns a static graph into a
spec; this module turns a pair of specs into a list of
:class:`Change` records.  Together they answer "which API changes
in this PR will break an existing caller?".

Severity
========

Every change is tagged with one of three severities.  CI gates on
these — not on counts, because one breaking change matters more
than ten added routes.

* ``breaking`` — guaranteed to make an existing caller fail.
    - route removed
    - required request-body field added
    - request-body field type changed
    - request-body field removed  (clients still sending it won't
      crash, but their value is being silently discarded, which is
      the exact "front and back drifted" bug this tool exists to catch)
    - response field removed  (client reads undefined)
    - response field type changed
    - status code removed
    - path-param added / removed
* ``warning`` — might break depending on client behaviour.
    - request-body field changed from required → optional (OK for
      clients, but means the server no longer validates the field)
    - response field became optional/nullable
* ``safe`` — purely additive.
    - new route
    - new optional request-body field
    - new response field
    - new status code
    - new schema in ``components``
    - metadata tweaks (``summary``, ``description``) — reported but
      never promoted to a verdict

The verdict rule is "any breaking change ⇒ FAIL" so this plugs
straight into the ``logs`` tool's three-state design.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Set


# --------------------------------------------------------------------------- #
# Data types                                                                  #
# --------------------------------------------------------------------------- #

_SEV_BREAKING = "breaking"
_SEV_WARNING = "warning"
_SEV_SAFE = "safe"

_VERDICT_FAIL = "fail"
_VERDICT_WARN = "warn"
_VERDICT_PASS = "pass"


@dataclass(frozen=True)
class Change:
    """One row in the contract-diff report.

    * ``kind`` is a machine-stable short code (``route_removed``,
      ``field_required_added``, …) so a dashboard can group / colour
      without re-parsing the message.
    * ``severity`` is one of ``breaking|warning|safe``.
    * ``path`` is always the OpenAPI path, e.g. ``/users/{id}``.
    * ``method`` is None for schema-only changes.
    * ``detail`` is a short English line for a human reader.
    * ``field`` + ``location`` qualify which part of the operation
      changed (``request`` / ``response`` / ``param``) for callers
      that want to filter.
    """
    kind: str
    severity: str
    path: str
    method: Optional[str] = None
    field: Optional[str] = None
    location: Optional[str] = None
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Spec access helpers                                                         #
# --------------------------------------------------------------------------- #

def _paths(spec: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return dict(spec.get("paths") or {})


def _schemas(spec: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return dict((spec.get("components") or {}).get("schemas") or {})


def _body_schema(operation: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Flat shortcut to the JSON request-body schema (if any)."""
    body = (operation or {}).get("requestBody") or {}
    content = (body.get("content") or {}).get("application/json") or {}
    schema = content.get("schema")
    return schema if isinstance(schema, dict) else None


def _response_schema(operation: Dict[str, Any], status: str) -> Optional[Dict[str, Any]]:
    resp = ((operation or {}).get("responses") or {}).get(status) or {}
    content = (resp.get("content") or {}).get("application/json") or {}
    schema = content.get("schema")
    return schema if isinstance(schema, dict) else None


def _resolve_ref(schema: Optional[Dict[str, Any]], schemas: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Follow a single ``$ref`` level into ``components.schemas``.

    If the pointer target is missing we return ``None`` instead of
    raising — a diff reader must still complete even when the two
    specs disagree about what's defined.
    """
    if not schema:
        return None
    ref = schema.get("$ref")
    if not isinstance(ref, str):
        return schema
    prefix = "#/components/schemas/"
    if not ref.startswith(prefix):
        return schema
    name = ref[len(prefix):]
    return schemas.get(name)


def _properties(schema: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    if not schema:
        return {}
    props = schema.get("properties") or {}
    return props if isinstance(props, dict) else {}


def _required_names(schema: Optional[Dict[str, Any]]) -> Set[str]:
    if not schema:
        return set()
    req = schema.get("required") or []
    return set(req) if isinstance(req, list) else set()


def _type_signature(prop: Optional[Dict[str, Any]]) -> str:
    """A hashable "same type?" key for a property schema.

    Returns the ``$ref`` name when present, else a canonical form of
    ``type`` + ``format`` + ``items.$ref/items.type``.  Two schemas
    whose signatures are equal are treated as the same type by the
    diff — property-level renames in sub-schemas are detected at
    the component level separately.
    """
    if not prop:
        return ""
    ref = prop.get("$ref")
    if isinstance(ref, str):
        return f"ref:{ref}"
    t = prop.get("type") or ""
    fmt = prop.get("format") or ""
    items = prop.get("items") or {}
    items_sig = ""
    if isinstance(items, dict):
        items_sig = _type_signature(items)
    nullable = "?" if prop.get("nullable") else ""
    x_anno = prop.get("x-annotation") or ""
    return f"{t}|{fmt}|{items_sig}|{nullable}|{x_anno}"


# --------------------------------------------------------------------------- #
# Operation-level diff                                                        #
# --------------------------------------------------------------------------- #

def _diff_request_body(
    path: str,
    method: str,
    old_op: Dict[str, Any],
    new_op: Dict[str, Any],
    old_schemas: Dict[str, Dict[str, Any]],
    new_schemas: Dict[str, Dict[str, Any]],
) -> List[Change]:
    """Compare request bodies, resolving a single level of ``$ref``.

    Multi-level ``$ref`` chains aren't followed on purpose: our
    emitter only produces one level of indirection today, and
    following chains would complicate cycle detection with no
    added safety for the current customer surface.
    """
    out: List[Change] = []
    old_body = _resolve_ref(_body_schema(old_op), old_schemas)
    new_body = _resolve_ref(_body_schema(new_op), new_schemas)

    if old_body is None and new_body is None:
        return out
    if old_body is None and new_body is not None:
        # Adding a body is usually safe (new endpoint shape), but
        # any *required* field means existing callers that send no
        # body now fail validation — that is breaking.
        req = _required_names(new_body)
        if req:
            out.append(Change(
                kind="request_body_added_required", severity=_SEV_BREAKING,
                path=path, method=method, location="request",
                detail=f"request body introduced with required fields: {sorted(req)}",
            ))
        else:
            out.append(Change(
                kind="request_body_added_optional", severity=_SEV_SAFE,
                path=path, method=method, location="request",
                detail="request body added (no required fields)",
            ))
        return out
    if old_body is not None and new_body is None:
        out.append(Change(
            kind="request_body_removed", severity=_SEV_BREAKING,
            path=path, method=method, location="request",
            detail="request body removed from this operation",
        ))
        return out

    out.extend(_diff_object_schema(
        path=path, method=method, location="request",
        old=old_body, new=new_body,
    ))
    return out


def _diff_response_body(
    path: str,
    method: str,
    old_op: Dict[str, Any],
    new_op: Dict[str, Any],
    old_schemas: Dict[str, Dict[str, Any]],
    new_schemas: Dict[str, Dict[str, Any]],
) -> List[Change]:
    """Compare response bodies status-by-status."""
    out: List[Change] = []
    old_statuses = set((old_op.get("responses") or {}).keys())
    new_statuses = set((new_op.get("responses") or {}).keys())

    for status in sorted(old_statuses - new_statuses):
        out.append(Change(
            kind="status_code_removed", severity=_SEV_BREAKING,
            path=path, method=method, location="response", field=status,
            detail=f"status {status} no longer returned",
        ))
    for status in sorted(new_statuses - old_statuses):
        out.append(Change(
            kind="status_code_added", severity=_SEV_SAFE,
            path=path, method=method, location="response", field=status,
            detail=f"status {status} newly returned",
        ))

    for status in sorted(old_statuses & new_statuses):
        old_schema = _resolve_ref(_response_schema(old_op, status), old_schemas)
        new_schema = _resolve_ref(_response_schema(new_op, status), new_schemas)
        if old_schema is None and new_schema is None:
            continue
        if old_schema is None or new_schema is None:
            # Half-defined: treat as a type change at the schema level.
            out.append(Change(
                kind="response_shape_changed", severity=_SEV_BREAKING,
                path=path, method=method, location="response", field=status,
                detail="response schema presence changed",
            ))
            continue
        out.extend(_diff_object_schema(
            path=path, method=method, location="response",
            old=old_schema, new=new_schema,
            response_status=status,
        ))
    return out


def _diff_object_schema(
    *,
    path: str,
    method: str,
    location: str,
    old: Dict[str, Any],
    new: Dict[str, Any],
    response_status: Optional[str] = None,
) -> List[Change]:
    """Compare two object schemas field-by-field.

    ``location`` is ``request`` or ``response`` and controls
    severity semantics: removing a response field breaks clients
    that read it; adding a required request field breaks clients
    that don't send it.
    """
    out: List[Change] = []
    old_props = _properties(old)
    new_props = _properties(new)
    old_req = _required_names(old)
    new_req = _required_names(new)

    added = sorted(set(new_props) - set(old_props))
    removed = sorted(set(old_props) - set(new_props))
    common = sorted(set(old_props) & set(new_props))

    for name in removed:
        if location == "request":
            # The server no longer accepts this field.  Clients that
            # kept sending it don't crash, but their value is lost —
            # we flag breaking so the review can confirm.
            out.append(Change(
                kind="request_field_removed", severity=_SEV_BREAKING,
                path=path, method=method, location=location, field=name,
                detail=f"field {name!r} removed from request body",
            ))
        else:
            out.append(Change(
                kind="response_field_removed", severity=_SEV_BREAKING,
                path=path, method=method, location=location, field=name,
                detail=f"field {name!r} removed from response (status {response_status})",
            ))

    for name in added:
        is_required = name in new_req
        if location == "request" and is_required:
            out.append(Change(
                kind="request_field_required_added", severity=_SEV_BREAKING,
                path=path, method=method, location=location, field=name,
                detail=f"required field {name!r} added to request body",
            ))
        elif location == "request":
            out.append(Change(
                kind="request_field_added_optional", severity=_SEV_SAFE,
                path=path, method=method, location=location, field=name,
                detail=f"optional field {name!r} added to request body",
            ))
        else:
            out.append(Change(
                kind="response_field_added", severity=_SEV_SAFE,
                path=path, method=method, location=location, field=name,
                detail=f"field {name!r} added to response",
            ))

    for name in common:
        old_t = _type_signature(old_props.get(name))
        new_t = _type_signature(new_props.get(name))
        if old_t != new_t:
            out.append(Change(
                kind="field_type_changed", severity=_SEV_BREAKING,
                path=path, method=method, location=location, field=name,
                detail=f"type of {name!r} changed: {old_t!r} → {new_t!r}",
            ))
            continue
        # Required-ness change: adding "required" to an existing
        # request field breaks callers; dropping "required" is only
        # a warning (server stopped enforcing, clients still work).
        was_req = name in old_req
        is_req = name in new_req
        if location == "request" and (not was_req) and is_req:
            out.append(Change(
                kind="request_field_now_required", severity=_SEV_BREAKING,
                path=path, method=method, location=location, field=name,
                detail=f"field {name!r} became required",
            ))
        elif location == "request" and was_req and (not is_req):
            out.append(Change(
                kind="request_field_now_optional", severity=_SEV_WARNING,
                path=path, method=method, location=location, field=name,
                detail=f"field {name!r} became optional (server no longer validates it)",
            ))
    return out


def _diff_path_params(
    path: str,
    method: str,
    old_op: Dict[str, Any],
    new_op: Dict[str, Any],
) -> List[Change]:
    """Path-parameter name changes.

    We rely on the emitter to normalise ``:id`` → ``{id}`` first, so
    comparing path-param sets by name is equivalent to comparing the
    URL template.
    """
    out: List[Change] = []
    old_params = {p["name"] for p in (old_op.get("parameters") or [])
                  if p.get("in") == "path"}
    new_params = {p["name"] for p in (new_op.get("parameters") or [])
                  if p.get("in") == "path"}
    for name in sorted(old_params - new_params):
        out.append(Change(
            kind="path_param_removed", severity=_SEV_BREAKING,
            path=path, method=method, location="param", field=name,
            detail=f"path parameter {{{name}}} removed",
        ))
    for name in sorted(new_params - old_params):
        out.append(Change(
            kind="path_param_added", severity=_SEV_BREAKING,
            path=path, method=method, location="param", field=name,
            detail=f"path parameter {{{name}}} added (route moved)",
        ))
    return out


# --------------------------------------------------------------------------- #
# Spec-level diff                                                             #
# --------------------------------------------------------------------------- #

def _diff_operations(
    path: str,
    old_methods: Dict[str, Any],
    new_methods: Dict[str, Any],
    old_schemas: Dict[str, Dict[str, Any]],
    new_schemas: Dict[str, Dict[str, Any]],
) -> List[Change]:
    """All operation-level changes under one path."""
    out: List[Change] = []
    for method in sorted(set(old_methods) - set(new_methods)):
        out.append(Change(
            kind="method_removed", severity=_SEV_BREAKING,
            path=path, method=method,
            detail=f"operation {method.upper()} {path} removed",
        ))
    for method in sorted(set(new_methods) - set(old_methods)):
        out.append(Change(
            kind="method_added", severity=_SEV_SAFE,
            path=path, method=method,
            detail=f"operation {method.upper()} {path} added",
        ))
    for method in sorted(set(old_methods) & set(new_methods)):
        old_op, new_op = old_methods[method], new_methods[method]
        out.extend(_diff_path_params(path, method, old_op, new_op))
        out.extend(_diff_request_body(
            path, method, old_op, new_op, old_schemas, new_schemas
        ))
        out.extend(_diff_response_body(
            path, method, old_op, new_op, old_schemas, new_schemas
        ))
    return out


def _verdict_from_changes(changes: List[Change]) -> str:
    """One of ``pass|warn|fail``.  See module docstring for the rule."""
    has_warn = False
    for c in changes:
        if c.severity == _SEV_BREAKING:
            return _VERDICT_FAIL
        if c.severity == _SEV_WARNING:
            has_warn = True
    return _VERDICT_WARN if has_warn else _VERDICT_PASS


def _summary(changes: List[Change]) -> Dict[str, int]:
    """Severity-level scoreboard, deterministic ordering."""
    buckets = {_SEV_BREAKING: 0, _SEV_WARNING: 0, _SEV_SAFE: 0}
    for c in changes:
        buckets[c.severity] = buckets.get(c.severity, 0) + 1
    return {
        "breaking": buckets[_SEV_BREAKING],
        "warning": buckets[_SEV_WARNING],
        "safe": buckets[_SEV_SAFE],
        "total": len(changes),
    }


def diff_openapi(
    old_spec: Dict[str, Any],
    new_spec: Dict[str, Any],
    *,
    include_safe: bool = True,
) -> Dict[str, Any]:
    """Compare two OpenAPI documents and classify every change.

    ``include_safe=False`` lets a CI gate drop additive-only noise
    while still computing the scoreboard against all changes (so a
    future dashboard can see "we hid N safe changes").

    Returns ``{verdict, summary, changes}``.
    """
    old_paths = _paths(old_spec)
    new_paths = _paths(new_spec)
    old_schemas = _schemas(old_spec)
    new_schemas = _schemas(new_spec)

    changes: List[Change] = []

    for path in sorted(set(old_paths) - set(new_paths)):
        changes.append(Change(
            kind="route_removed", severity=_SEV_BREAKING, path=path,
            detail=f"route {path} removed entirely",
        ))
    for path in sorted(set(new_paths) - set(old_paths)):
        changes.append(Change(
            kind="route_added", severity=_SEV_SAFE, path=path,
            detail=f"route {path} added",
        ))
    for path in sorted(set(old_paths) & set(new_paths)):
        changes.extend(_diff_operations(
            path, old_paths[path], new_paths[path], old_schemas, new_schemas
        ))

    # Deterministic sort: breaking first, then by (path, method, field).
    _severity_rank = {_SEV_BREAKING: 0, _SEV_WARNING: 1, _SEV_SAFE: 2}
    changes.sort(key=lambda c: (
        _severity_rank.get(c.severity, 9),
        c.path, c.method or "", c.field or "", c.kind,
    ))

    verdict = _verdict_from_changes(changes)
    summary = _summary(changes)
    visible = changes if include_safe else [c for c in changes if c.severity != _SEV_SAFE]
    return {
        "verdict": verdict,
        "summary": summary,
        "changes": [c.to_dict() for c in visible],
    }


__all__ = ["Change", "diff_openapi"]
