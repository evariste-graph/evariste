"""Tests for :mod:`evariste.analysis.contracts`.

Groups:

* **route-level** — route added / removed, method added / removed.
* **request body** — required-field semantics, type changes,
  required↔optional transitions.
* **response body** — field removal and type changes are breaking,
  additions are safe.
* **integration** — emit two specs from two hand-built graphs and
  diff them end-to-end to prove the emitter and the diff agree.
"""
from __future__ import annotations

from typing import Any, Dict, List

from evariste.analysis.contracts import diff_openapi
from evariste.graph.model import Graph, Node
from evariste.scanner.openapi import emit_openapi
from evariste.mcp.context import Context
from evariste.mcp.tools.analysis import tool_contract_diff, tool_contracts


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #

def _op(**extra: Any) -> Dict[str, Any]:
    """Build a bare GET operation we can mutate per test."""
    base = {
        "operationId": "op",
        "summary": "op",
        "responses": {"200": {"description": "ok",
                              "content": {"application/json": {"schema": {}}}}},
    }
    base.update(extra)
    return base


def _spec(paths: Dict[str, Any], schemas: Dict[str, Any] = None) -> Dict[str, Any]:
    doc: Dict[str, Any] = {
        "openapi": "3.1.0",
        "info": {"title": "t", "version": "0.0.0"},
        "paths": paths,
    }
    if schemas:
        doc["components"] = {"schemas": schemas}
    return doc


def _kinds(result: Dict[str, Any]) -> List[str]:
    return [c["kind"] for c in result["changes"]]


# --------------------------------------------------------------------------- #
# Route-level                                                                 #
# --------------------------------------------------------------------------- #

def test_route_removed_is_breaking() -> None:
    old = _spec({"/a": {"get": _op()}})
    new = _spec({})
    out = diff_openapi(old, new)
    assert out["verdict"] == "fail"
    assert out["summary"] == {"breaking": 1, "warning": 0, "safe": 0, "total": 1}
    assert out["changes"][0]["kind"] == "route_removed"


def test_route_added_is_safe() -> None:
    old = _spec({})
    new = _spec({"/a": {"get": _op()}})
    out = diff_openapi(old, new)
    assert out["verdict"] == "pass"
    assert _kinds(out) == ["route_added"]


def test_method_added_on_existing_path_is_safe() -> None:
    old = _spec({"/a": {"get": _op()}})
    new = _spec({"/a": {"get": _op(), "post": _op()}})
    out = diff_openapi(old, new)
    assert out["verdict"] == "pass"
    assert _kinds(out) == ["method_added"]


def test_method_removed_is_breaking() -> None:
    old = _spec({"/a": {"get": _op(), "post": _op()}})
    new = _spec({"/a": {"get": _op()}})
    out = diff_openapi(old, new)
    assert out["verdict"] == "fail"
    assert _kinds(out) == ["method_removed"]


# --------------------------------------------------------------------------- #
# Request body                                                                #
# --------------------------------------------------------------------------- #

def test_adding_a_body_with_required_field_is_breaking() -> None:
    """A client that used to call POST /x with no body now 422s."""
    old = _spec({"/x": {"post": _op()}})
    new = _spec({"/x": {"post": _op(requestBody={
        "required": True,
        "content": {"application/json": {"schema": {
            "type": "object",
            "properties": {"email": {"type": "string"}},
            "required": ["email"],
        }}},
    })}})
    out = diff_openapi(old, new)
    assert out["verdict"] == "fail"
    assert _kinds(out) == ["request_body_added_required"]


def test_adding_a_body_without_required_fields_is_safe() -> None:
    old = _spec({"/x": {"post": _op()}})
    new = _spec({"/x": {"post": _op(requestBody={
        "required": True,
        "content": {"application/json": {"schema": {
            "type": "object",
            "properties": {"note": {"type": "string"}},
        }}},
    })}})
    out = diff_openapi(old, new)
    assert out["verdict"] == "pass"


def test_required_field_added_to_existing_body_is_breaking() -> None:
    body = lambda props, req: _op(requestBody={
        "required": True,
        "content": {"application/json": {"schema": {
            "type": "object", "properties": props, "required": req,
        }}},
    })
    old = _spec({"/u": {"post": body({"email": {"type": "string"}}, ["email"])}})
    new = _spec({"/u": {"post": body(
        {"email": {"type": "string"}, "age": {"type": "integer"}},
        ["email", "age"],
    )}})
    out = diff_openapi(old, new)
    assert out["verdict"] == "fail"
    assert _kinds(out) == ["request_field_required_added"]


def test_required_to_optional_is_warning_not_breaking() -> None:
    """Server stopped enforcing; existing callers still work."""
    body = lambda req: _op(requestBody={
        "required": True,
        "content": {"application/json": {"schema": {
            "type": "object", "properties": {"email": {"type": "string"}},
            "required": req,
        }}},
    })
    old = _spec({"/u": {"post": body(["email"])}})
    new = _spec({"/u": {"post": body([])}})
    out = diff_openapi(old, new)
    assert out["verdict"] == "warn"
    assert _kinds(out) == ["request_field_now_optional"]


def test_optional_to_required_on_existing_field_is_breaking() -> None:
    body = lambda req: _op(requestBody={
        "required": True,
        "content": {"application/json": {"schema": {
            "type": "object", "properties": {"email": {"type": "string"}},
            "required": req,
        }}},
    })
    old = _spec({"/u": {"post": body([])}})
    new = _spec({"/u": {"post": body(["email"])}})
    out = diff_openapi(old, new)
    assert out["verdict"] == "fail"
    assert _kinds(out) == ["request_field_now_required"]


def test_request_field_removed_is_breaking() -> None:
    """Clients still sending the field have their value silently dropped."""
    body = lambda props: _op(requestBody={
        "required": True,
        "content": {"application/json": {"schema": {
            "type": "object", "properties": props, "required": [],
        }}},
    })
    old = _spec({"/u": {"post": body({"email": {"type": "string"},
                                       "age": {"type": "integer"}})}})
    new = _spec({"/u": {"post": body({"email": {"type": "string"}})}})
    out = diff_openapi(old, new)
    assert out["verdict"] == "fail"
    assert _kinds(out) == ["request_field_removed"]


def test_request_field_type_change_is_breaking() -> None:
    body = lambda props: _op(requestBody={
        "required": True,
        "content": {"application/json": {"schema": {
            "type": "object", "properties": props, "required": ["age"],
        }}},
    })
    old = _spec({"/u": {"post": body({"age": {"type": "integer"}})}})
    new = _spec({"/u": {"post": body({"age": {"type": "string"}})}})
    out = diff_openapi(old, new)
    assert out["verdict"] == "fail"
    assert _kinds(out) == ["field_type_changed"]


# --------------------------------------------------------------------------- #
# Response body                                                               #
# --------------------------------------------------------------------------- #

def test_response_field_removed_is_breaking() -> None:
    """Clients that read ``user.name`` now get undefined."""
    resp = lambda props: _op(responses={"200": {
        "description": "ok",
        "content": {"application/json": {"schema": {
            "type": "object", "properties": props,
        }}},
    }})
    old = _spec({"/u": {"get": resp({"id": {"type": "integer"},
                                      "name": {"type": "string"}})}})
    new = _spec({"/u": {"get": resp({"id": {"type": "integer"}})}})
    out = diff_openapi(old, new)
    assert out["verdict"] == "fail"
    assert _kinds(out) == ["response_field_removed"]


def test_response_field_added_is_safe() -> None:
    resp = lambda props: _op(responses={"200": {
        "description": "ok",
        "content": {"application/json": {"schema": {
            "type": "object", "properties": props,
        }}},
    }})
    old = _spec({"/u": {"get": resp({"id": {"type": "integer"}})}})
    new = _spec({"/u": {"get": resp({"id": {"type": "integer"},
                                      "name": {"type": "string"}})}})
    out = diff_openapi(old, new)
    assert out["verdict"] == "pass"
    assert _kinds(out) == ["response_field_added"]


def test_response_type_change_is_breaking() -> None:
    resp = lambda t: _op(responses={"200": {
        "description": "ok",
        "content": {"application/json": {"schema": {
            "type": "object", "properties": {"id": {"type": t}},
        }}},
    }})
    old = _spec({"/u": {"get": resp("integer")}})
    new = _spec({"/u": {"get": resp("string")}})
    out = diff_openapi(old, new)
    assert out["verdict"] == "fail"
    assert _kinds(out) == ["field_type_changed"]


def test_status_code_removed_is_breaking() -> None:
    old_op = _op()
    old_op["responses"]["404"] = {"description": "not found",
                                   "content": {"application/json": {"schema": {}}}}
    out = diff_openapi(_spec({"/x": {"get": old_op}}),
                      _spec({"/x": {"get": _op()}}))
    assert out["verdict"] == "fail"
    assert "status_code_removed" in _kinds(out)


# --------------------------------------------------------------------------- #
# Path params                                                                 #
# --------------------------------------------------------------------------- #

def test_path_param_rename_shows_as_removed_plus_added() -> None:
    """Both legs are breaking: old clients hit nothing, new clients hit nothing."""
    param = lambda name: _op(parameters=[{
        "name": name, "in": "path", "required": True,
        "schema": {"type": "string"},
    }])
    old = _spec({"/u/{id}": {"get": param("id")}})
    new = _spec({"/u/{id}": {"get": param("uid")}})
    out = diff_openapi(old, new)
    assert out["verdict"] == "fail"
    assert sorted(_kinds(out)) == ["path_param_added", "path_param_removed"]


# --------------------------------------------------------------------------- #
# Verdict + ordering                                                          #
# --------------------------------------------------------------------------- #

def test_verdict_fail_wins_over_warn_and_safe() -> None:
    """Even with 10 safe additions, one breaking change forces fail."""
    old = _spec({"/a": {"get": _op()}})
    new = _spec({"/b": {"get": _op()}, "/c": {"get": _op()}, "/d": {"get": _op()}})
    out = diff_openapi(old, new)
    assert out["verdict"] == "fail"
    # Three safe adds + one breaking remove.
    assert out["summary"] == {"breaking": 1, "warning": 0, "safe": 3, "total": 4}


def test_changes_sorted_breaking_first() -> None:
    """Reviewers scan top-to-bottom, so breaking must sort first."""
    old = _spec({"/kept": {"get": _op()}, "/gone": {"get": _op()}})
    new = _spec({"/kept": {"get": _op()}, "/new": {"get": _op()}})
    out = diff_openapi(old, new)
    assert out["changes"][0]["severity"] == "breaking"
    assert out["changes"][-1]["severity"] == "safe"


def test_include_safe_false_drops_safe_but_summary_still_counts_them() -> None:
    """CI gates can hide safe adds without losing their count."""
    old = _spec({})
    new = _spec({"/a": {"get": _op()}, "/b": {"get": _op()}})
    out = diff_openapi(old, new, include_safe=False)
    assert out["summary"]["safe"] == 2
    assert out["changes"] == []
    assert out["verdict"] == "pass"


# --------------------------------------------------------------------------- #
# $ref resolution                                                             #
# --------------------------------------------------------------------------- #

def test_ref_resolution_follows_one_level() -> None:
    """A body $ref'd into components.schemas is diffed by resolving once."""
    old = _spec(
        paths={"/u": {"post": _op(requestBody={
            "required": True,
            "content": {"application/json": {"schema": {
                "$ref": "#/components/schemas/U"}}},
        })}},
        schemas={"U": {"type": "object",
                       "properties": {"email": {"type": "string"}},
                       "required": ["email"]}},
    )
    new = _spec(
        paths={"/u": {"post": _op(requestBody={
            "required": True,
            "content": {"application/json": {"schema": {
                "$ref": "#/components/schemas/U"}}},
        })}},
        schemas={"U": {"type": "object",
                       "properties": {"email": {"type": "string"},
                                      "name": {"type": "string"}},
                       "required": ["email", "name"]}},
    )
    out = diff_openapi(old, new)
    assert out["verdict"] == "fail"
    assert _kinds(out) == ["request_field_required_added"]


# --------------------------------------------------------------------------- #
# End-to-end: emitter + diff round-trip                                       #
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# MCP tool wiring                                                             #
# --------------------------------------------------------------------------- #

def test_contracts_tool_emits_from_current_graph(bind_graph) -> None:
    """`contracts` MCP tool returns the emit_openapi output over current_graph()."""
    g = Graph()
    g.add_node(Node(id="api.list_users", label="list_users", kind="endpoint",
                    route="GET /users"))
    bind_graph(g)
    out = tool_contracts({}, Context())
    assert out["openapi"] == "3.1.0"
    assert "/users" in out["paths"]


def test_contract_diff_tool_requires_baseline(bind_graph) -> None:
    """Omitting baseline returns a structured error (not an exception)."""
    g = Graph()
    bind_graph(g)
    out = tool_contract_diff({}, Context())
    assert "error" in out
    assert "baseline" in out["error"]


def test_contract_diff_tool_round_trips_through_contracts(bind_graph) -> None:
    """Save a baseline via `contracts`, mutate the graph, diff via `contract_diff`."""
    g = Graph()
    g.add_node(Node(
        id="api.UserCreate", label="UserCreate", kind="class",
        fields=[{"name": "email", "annotation": "str"}],
        pattern=["pydantic_model"],
    ))
    g.add_node(Node(
        id="api.create", label="create", kind="endpoint",
        route="POST /users",
        params={"body": {"annotation": "UserCreate"}},
    ))
    bind_graph(g)
    baseline = tool_contracts({}, Context())

    # Mutate: add a required field; this is a breaking request change.
    g.nodes["api.UserCreate"] = Node(
        id="api.UserCreate", label="UserCreate", kind="class",
        fields=[
            {"name": "email", "annotation": "str"},
            {"name": "name", "annotation": "str"},
        ],
        pattern=["pydantic_model"],
    )
    out = tool_contract_diff({"baseline": baseline}, Context())
    assert out["verdict"] == "fail"
    assert any(c["kind"] == "request_field_required_added" for c in out["changes"])


def test_emitter_plus_diff_round_trip_detects_field_rename() -> None:
    """Two graphs that differ by a renamed field produce the right diff."""
    def _mk(email_name: str) -> Graph:
        g = Graph()
        g.add_node(Node(
            id="api.UserCreate", label="UserCreate", kind="class",
            fields=[{"name": email_name, "annotation": "str"}],
            pattern=["pydantic_model"],
        ))
        g.add_node(Node(
            id="api.create_user", label="create_user", kind="endpoint",
            route="POST /users",
            params={"body": {"annotation": "UserCreate"}},
        ))
        return g

    old_spec = emit_openapi(_mk("email"))
    new_spec = emit_openapi(_mk("mail"))
    out = diff_openapi(old_spec, new_spec)
    assert out["verdict"] == "fail"
    assert sorted(_kinds(out)) == ["request_field_removed",
                                    "request_field_required_added"]
