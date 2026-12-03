"""Tests for :mod:`evariste.scanner.openapi`.

Three groups:

* **unit** — build :class:`Graph` by hand, assert the emitted dict
  has the right shape (routes, path params, body $refs, components).
  No disk, no AST.
* **scope** — multi-repo bucket filter cleanly leaves out foreign
  endpoints and foreign schemas.
* **end-to-end** — scan a real FastAPI fixture and run the emitter
  on the resulting graph.  Guards the full pipeline.
"""
from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any, Dict

from evariste.graph.model import Graph, Node, REPO_ID_SEP
from evariste.scanner.openapi import emit_openapi
from evariste.scanner.engine import scan


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #

def _mk_model(graph: Graph, qname: str, *fields_spec: Dict[str, Any]) -> None:
    """Insert a Pydantic class node with the given field table.

    ``fields_spec`` entries look like ``{"name": "email", "annotation": "str"}``.
    """
    graph.add_node(Node(
        id=qname,
        label=qname.split(".")[-1],
        kind="class",
        fields=list(fields_spec),
        pattern=["pydantic_model"],
    ))


def _mk_endpoint(
    graph: Graph,
    qname: str,
    *,
    route: str,
    params: Dict[str, Dict[str, Any]] = None,
    signature: str = "() -> None",
) -> None:
    """Insert an endpoint node."""
    graph.add_node(Node(
        id=qname,
        label=qname.split(".")[-1],
        kind="endpoint",
        route=route,
        signature=signature,
        params=params or {},
    ))


# --------------------------------------------------------------------------- #
# Unit: basic emit                                                            #
# --------------------------------------------------------------------------- #

def test_emit_openapi_minimal_get_endpoint_without_body() -> None:
    g = Graph()
    _mk_endpoint(g, "api.list_users", route="GET /users")
    spec = emit_openapi(g)
    assert spec["openapi"] == "3.1.0"
    assert list(spec["paths"].keys()) == ["/users"]
    op = spec["paths"]["/users"]["get"]
    assert op["operationId"] == "api.list_users"
    assert op["responses"]["200"]["description"] == "ok"
    assert "requestBody" not in op
    assert "components" not in spec  # no schemas referenced


def test_emit_openapi_status_from_decorator_else_200() -> None:
    """FastAPI answers 200 for every method unless ``status_code=`` says otherwise."""
    g = Graph()
    _mk_endpoint(g, "api.create_thing", route="POST /things")
    _mk_endpoint(g, "api.make_other", route="POST /others")
    g.nodes["api.make_other"].decorators = [
        "router.post('/others', status_code=status.HTTP_201_CREATED, response_model=Thing)"]
    _mk_model(g, "api.Thing", {"name": "name", "annotation": "str"})
    spec = emit_openapi(g)
    assert list(spec["paths"]["/things"]["post"]["responses"]) == ["200"]
    other = spec["paths"]["/others"]["post"]["responses"]["201"]
    assert other["content"]["application/json"]["schema"] == {"$ref": "#/components/schemas/Thing"}


def test_field_ellipsis_is_required() -> None:
    g = Graph()
    _mk_model(g, "api.Body",
              {"name": "a", "annotation": "str", "default": "Field(..., min_length=1)"},
              {"name": "b", "annotation": "str", "default": "Field(min_length=1)"},
              {"name": "c", "annotation": "str", "default": "Field(default='x')"},
              {"name": "d", "annotation": "list", "default": "Field(default_factory=list)"},
              {"name": "e", "annotation": "int", "default": "3"})
    _mk_endpoint(g, "api.post_body", route="POST /b", params={"body": {"annotation": "Body"}})
    spec = emit_openapi(g)
    assert spec["components"]["schemas"]["Body"]["required"] == ["a", "b"]


def test_emit_openapi_normalises_colon_params_to_braces() -> None:
    """Express-style ``:id`` must come out as OpenAPI ``{id}``.

    This is the whole point of having one spec compare across
    Python backends (brace style) and TS backends (colon style).
    """
    g = Graph()
    _mk_endpoint(g, "api.get_user", route="GET /users/:id")
    spec = emit_openapi(g)
    assert "/users/{id}" in spec["paths"]
    params = spec["paths"]["/users/{id}"]["get"]["parameters"]
    assert params[0] == {
        "name": "id", "in": "path", "required": True,
        "schema": {"type": "string"},
    }


def test_emit_openapi_dedupes_repeated_path_params() -> None:
    g = Graph()
    _mk_endpoint(g, "api.copy", route="POST /copy/{src}/to/{src}/at/{dst}")
    spec = emit_openapi(g)
    params = spec["paths"]["/copy/{src}/to/{src}/at/{dst}"]["post"]["parameters"]
    names = [p["name"] for p in params]
    assert names == ["src", "dst"]  # ``src`` only once


def test_emit_openapi_rejects_malformed_route() -> None:
    g = Graph()
    _mk_endpoint(g, "api.weird", route="not a real route")
    _mk_endpoint(g, "api.ws", route="WEBSOCKET /ws")  # method not in whitelist
    spec = emit_openapi(g)
    assert spec["paths"] == {}  # both silently dropped


# --------------------------------------------------------------------------- #
# Unit: Pydantic body + response                                              #
# --------------------------------------------------------------------------- #

def test_emit_openapi_body_param_resolves_to_schema_ref() -> None:
    g = Graph()
    _mk_model(g, "api.UserCreate",
              {"name": "email", "annotation": "str"},
              {"name": "age", "annotation": "int", "default": "0"})
    _mk_endpoint(
        g, "api.create_user",
        route="POST /users",
        params={"body": {"annotation": "UserCreate"}},
    )
    spec = emit_openapi(g)
    op = spec["paths"]["/users"]["post"]
    assert op["requestBody"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/UserCreate"
    }
    schema = spec["components"]["schemas"]["UserCreate"]
    assert schema["properties"]["email"] == {"type": "string"}
    assert schema["properties"]["age"] == {"type": "integer"}
    assert schema["required"] == ["email"]  # ``age`` has default


def test_emit_openapi_body_resolves_through_optional_wrapper() -> None:
    """``Optional[UserCreate]`` still points to the same schema."""
    g = Graph()
    _mk_model(g, "api.UserCreate", {"name": "email", "annotation": "str"})
    _mk_endpoint(
        g, "api.create",
        route="POST /users",
        params={"body": {"annotation": "Optional[UserCreate]"}},
    )
    spec = emit_openapi(g)
    assert spec["paths"]["/users"]["post"]["requestBody"]["content"][
        "application/json"]["schema"] == {"$ref": "#/components/schemas/UserCreate"}


def test_emit_openapi_response_from_return_annotation() -> None:
    g = Graph()
    _mk_model(g, "api.User", {"name": "id", "annotation": "int"})
    _mk_endpoint(
        g, "api.get_user",
        route="GET /users/{id}",
        signature="(id: int) -> User",
    )
    spec = emit_openapi(g)
    resp = spec["paths"]["/users/{id}"]["get"]["responses"]["200"]
    assert resp["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/User"
    }


def test_emit_openapi_list_response_wraps_items() -> None:
    g = Graph()
    _mk_model(g, "api.User", {"name": "id", "annotation": "int"})
    _mk_endpoint(
        g, "api.list_users",
        route="GET /users",
        signature="() -> List[User]",
    )
    spec = emit_openapi(g)
    schema = spec["paths"]["/users"]["get"]["responses"]["200"]["content"][
        "application/json"]["schema"]
    assert schema == {
        "type": "array",
        "items": {"$ref": "#/components/schemas/User"},
    }


def test_emit_openapi_optional_field_not_required_and_nullable() -> None:
    g = Graph()
    _mk_model(g, "api.Profile",
              {"name": "name", "annotation": "str"},
              {"name": "bio", "annotation": "Optional[str]"})
    _mk_endpoint(
        g, "api.set_profile",
        route="POST /profile",
        params={"body": {"annotation": "Profile"}},
    )
    spec = emit_openapi(g)
    schema = spec["components"]["schemas"]["Profile"]
    assert schema["required"] == ["name"]
    assert schema["properties"]["bio"] == {"type": "string", "nullable": True}


def test_emit_openapi_pipe_none_treated_as_optional() -> None:
    """PEP 604 union ``str | None`` should also mark the field optional."""
    g = Graph()
    _mk_model(g, "api.P",
              {"name": "x", "annotation": "str"},
              {"name": "y", "annotation": "str | None"})
    _mk_endpoint(g, "api.p", route="POST /p",
                 params={"body": {"annotation": "P"}})
    spec = emit_openapi(g)
    schema = spec["components"]["schemas"]["P"]
    assert schema["required"] == ["x"]


def test_emit_openapi_unknown_annotation_kept_as_object_x_annotation() -> None:
    """Unknown types still appear in the diff \u2014 we never silently erase them.

    If a request body references a class we don't know about, we
    emit a lossy fallback that still *carries* the type name.  Later
    diffs can compare ``x-annotation`` across versions.
    """
    g = Graph()
    _mk_endpoint(g, "api.foo", route="GET /foo",
                 signature="() -> UnknownThing")
    spec = emit_openapi(g)
    resp = spec["paths"]["/foo"]["get"]["responses"]["200"]
    assert resp["content"]["application/json"]["schema"] == {
        "type": "object", "x-annotation": "UnknownThing"
    }


# --------------------------------------------------------------------------- #
# Determinism                                                                 #
# --------------------------------------------------------------------------- #

def test_emit_openapi_is_deterministic_across_two_calls() -> None:
    """Same graph in, byte-identical dict out.  Required for diffing."""
    g = Graph()
    _mk_model(g, "api.A", {"name": "x", "annotation": "int"})
    _mk_model(g, "api.B", {"name": "y", "annotation": "str"})
    _mk_endpoint(g, "api.ep_b", route="GET /b",
                 signature="() -> B")
    _mk_endpoint(g, "api.ep_a", route="POST /a",
                 params={"body": {"annotation": "A"}})
    spec1 = emit_openapi(g)
    spec2 = emit_openapi(g)
    assert spec1 == spec2
    # Also: schemas should sort alphabetically regardless of
    # insertion order (A before B even though ep_a was added second).
    assert list(spec1["components"]["schemas"].keys()) == ["A", "B"]


# --------------------------------------------------------------------------- #
# Scope                                                                       #
# --------------------------------------------------------------------------- #

def test_emit_openapi_scope_isolates_each_service() -> None:
    """Multi-repo graph: the api scope must not see the web scope."""
    g = Graph()
    api_prefix = f"api{REPO_ID_SEP}"
    web_prefix = f"web{REPO_ID_SEP}"
    # api repo
    g.add_node(Node(id=f"{api_prefix}api.UserCreate", label="UserCreate",
                    kind="class", fields=[{"name": "email", "annotation": "str"}],
                    pattern=["pydantic_model"], repo="api"))
    g.add_node(Node(id=f"{api_prefix}api.create", label="create", kind="endpoint",
                    route="POST /users",
                    params={"body": {"annotation": "UserCreate"}},
                    repo="api"))
    # web repo (also has an endpoint, different route)
    g.add_node(Node(id=f"{web_prefix}web.proxy", label="proxy", kind="endpoint",
                    route="GET /health", repo="web"))

    api_spec = emit_openapi(g, scope=api_prefix)
    assert "/users" in api_spec["paths"]
    assert "/health" not in api_spec["paths"]
    assert "UserCreate" in api_spec["components"]["schemas"]

    web_spec = emit_openapi(g, scope=web_prefix)
    assert "/health" in web_spec["paths"]
    assert "/users" not in web_spec["paths"]
    assert "components" not in web_spec  # no schemas defined in web


# --------------------------------------------------------------------------- #
# End-to-end: real scan                                                        #
# --------------------------------------------------------------------------- #

def test_emit_openapi_end_to_end_on_real_fastapi_file(tmp_path: Path) -> None:
    src = tmp_path / "api.py"
    src.write_text(textwrap.dedent('''
        from fastapi import FastAPI
        from pydantic import BaseModel

        app = FastAPI()


        class UserCreate(BaseModel):
            email: str
            age: int = 0


        class User(BaseModel):
            id: int
            email: str


        @app.post("/users")
        def create_user(body: UserCreate) -> User:
            """Create a new user."""
            return User(id=1, email=body.email)


        @app.get("/users/{user_id}")
        def get_user(user_id: int) -> User:
            return User(id=user_id, email="x")
    ''').lstrip())

    graph = scan(tmp_path)
    spec = emit_openapi(graph)

    # Paths captured both ways.
    assert "/users" in spec["paths"]
    assert "/users/{user_id}" in spec["paths"]

    # POST /users carries the body ref.
    post = spec["paths"]["/users"]["post"]
    assert post["requestBody"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/UserCreate"
    }
    # Docstring made it through as description.
    assert post["description"].startswith("Create a new user")

    # Both schemas emitted.
    schemas = spec["components"]["schemas"]
    assert set(schemas.keys()) == {"UserCreate", "User"}
    assert schemas["UserCreate"]["required"] == ["email"]  # age has default


def test_scoped_spec_expands_models_from_other_modules(tmp_path: Path) -> None:
    (tmp_path / "app").mkdir()
    (tmp_path / "other").mkdir()
    (tmp_path / "app/models.py").write_text(
        "from pydantic import BaseModel\n"
        "class ImportRepoResponse(BaseModel):\n"
        "    repo_id: str\n"
        "    already_attached: bool = False\n")
    (tmp_path / "other/models.py").write_text(
        "from pydantic import BaseModel\n"
        "class ImportRepoResponse(BaseModel):\n"
        "    wrong: int\n")
    (tmp_path / "app/routes.py").write_text(
        "from fastapi import APIRouter\n"
        "from app.models import ImportRepoResponse\n"
        "router = APIRouter()\n"
        "@router.post('/import', response_model=ImportRepoResponse)\n"
        "def import_repo() -> ImportRepoResponse:\n"
        "    ...\n")
    g = Graph()
    scan(str(tmp_path), graph=g)
    spec = emit_openapi(g, scope="app.routes.")
    props = spec["components"]["schemas"]["ImportRepoResponse"]["properties"]
    assert set(props) == {"repo_id", "already_attached"}


def test_body_schema_carries_inherited_fields() -> None:
    g = Graph()
    _mk_model(g, "api.MemberRights",
              {"name": "role", "annotation": "str"},
              {"name": "branches", "annotation": "List[str]", "default": "[]"})
    _mk_model(g, "api.ProjectInvite", {"name": "email", "annotation": "str"})
    g.nodes["api.ProjectInvite"].signature = "(MemberRights)"
    g.add_node(Node(id="api.AccountInvite", label="AccountInvite", kind="class",
                    signature="(ProjectInvite)", fields=[]))
    _mk_endpoint(g, "api.invite", route="POST /people",
                 params={"body": {"annotation": "AccountInvite"}})
    schema = emit_openapi(g)["components"]["schemas"]["AccountInvite"]
    assert list(schema["properties"]) == ["role", "branches", "email"]
    assert schema["required"] == ["role", "email"]
