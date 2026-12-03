"""Tests for the per-symbol source inspector.

Focus of this file: the TWO enrichments added for the inspector —

* ``di_chain``  — transitive ``Depends(...)`` resolution.
* ``variables`` — static read/assigned/external name analysis.

Signature parsing, issues, and source fetching are covered incidentally
by ``test_api_explorer.py`` and the smoke path in ``test_static.py``;
here we assert the specific shape of the new payload fields.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

from evariste.scanner.source import get_source
from evariste.scanner.engine import Graph, scan


def _scan_module(tmp_path: Path, source: str, *, name: str = "mymod") -> Graph:
    """Helper: write ``source`` to a single file, scan it, return the graph."""
    file = tmp_path / f"{name}.py"
    file.write_text(textwrap.dedent(source).strip() + "\n")
    g = Graph()
    scan(str(file), module=name, graph=g)
    return g


# --------------------------------------------------------------------------- #
# di_chain                                                                    #
# --------------------------------------------------------------------------- #


def test_di_chain_resolves_transitive_depends(tmp_path: Path) -> None:
    """``my_endpoint(user=Depends(get_user))`` where ``get_user`` itself
    takes ``db=Depends(get_db)`` — we expect a full 3-link chain, each
    with its own ``qname`` pointing at the graph node."""
    g = _scan_module(tmp_path, """
        from fastapi import Depends

        def get_settings():
            return {}

        def get_db(settings = Depends(get_settings)):
            return settings

        def get_user(db = Depends(get_db)):
            return db

        def my_endpoint(user = Depends(get_user)):
            return user
    """)
    payload = get_source("mymod.my_endpoint", graph=g)
    sig = payload["signature"]
    [param] = sig["params"]
    assert param["injected"]
    chain = param["di_chain"]
    # Providers are emitted in walk order: the immediate provider first,
    # then its own deps, etc. Three levels down to ``get_settings``.
    assert [link["provider"] for link in chain] == [
        "get_user", "get_db", "get_settings",
    ]
    # Every resolved link has a qname pointing at the graph node.
    assert [link["qname"] for link in chain] == [
        "mymod.get_user", "mymod.get_db", "mymod.get_settings",
    ]
    # The middle link advertises its own injected param so the UI can
    # render ``get_db(Depends(get_settings))`` as a nested row.
    assert chain[1]["injected_params"] == [
        {"name": "settings", "injector": "Depends", "provider": "get_settings"},
    ]


def test_di_chain_stops_on_unknown_provider(tmp_path: Path) -> None:
    """When ``Depends(external_thing)`` names a function the scan
    didn't see (e.g. imported from a third-party package), we emit a
    stub link with ``qname=None`` so the UI still shows *something*
    instead of silently dropping the relationship."""
    g = _scan_module(tmp_path, """
        from fastapi import Depends
        from someother import magic

        def endpoint(x = Depends(magic)):
            return x
    """)
    payload = get_source("mymod.endpoint", graph=g)
    [param] = payload["signature"]["params"]
    chain = param["di_chain"]
    assert len(chain) == 1
    assert chain[0]["qname"] is None
    assert chain[0]["provider"] == "magic"


def test_di_chain_absent_for_non_di_params(tmp_path: Path) -> None:
    """Plain params shouldn't carry a ``di_chain`` key — it's reserved
    for params whose default is a DI marker call."""
    g = _scan_module(tmp_path, """
        def plain(a, b: int = 0):
            return a + b
    """)
    payload = get_source("mymod.plain", graph=g)
    for param in payload["signature"]["params"]:
        assert "di_chain" not in param


# --------------------------------------------------------------------------- #
# variables                                                                   #
# --------------------------------------------------------------------------- #


def test_variables_splits_read_assigned_external(tmp_path: Path) -> None:
    """A function that reads a module-level name, reassigns a local,
    and takes a parameter should produce three distinct buckets."""
    g = _scan_module(tmp_path, """
        LIMIT = 100

        def grow(x):
            total = x + LIMIT
            return total
    """)
    payload = get_source("mymod.grow", graph=g)
    vars_ = payload["variables"]
    # ``total`` is assigned locally, ``LIMIT`` and ``x`` are read, and
    # ``LIMIT`` alone is external (``x`` is a parameter, not external).
    assert "total" in vars_["assigned"]
    assert "LIMIT" in vars_["external"]
    assert "x" not in vars_["external"], \
        "parameters shouldn't leak into 'external'"
    # A name can be BOTH assigned and read (``total = ...; return total``)
    # — the two buckets aren't exclusive, which is the most useful shape
    # for the UI (it highlights "this local is used after assignment"
    # vs "this local is dead"). So ``total`` legitimately appears in
    # both ``read`` and ``assigned``.
    assert set(vars_["read"]) == {"x", "LIMIT", "total"}


def test_variables_ignores_call_targets(tmp_path: Path) -> None:
    """A function name used as a call target (``foo()``) shouldn't
    appear as a variable — it's control flow, covered by the call
    graph, not a data dependency."""
    g = _scan_module(tmp_path, """
        def helper():
            return 1

        def use():
            return helper()
    """)
    payload = get_source("mymod.use", graph=g)
    vars_ = payload["variables"]
    assert "helper" not in vars_["read"]
    assert "helper" not in vars_["external"]


def test_variables_ignores_nested_function_locals(tmp_path: Path) -> None:
    """Variables defined inside a nested ``def`` are a separate scope;
    they mustn't bleed into the parent's ``assigned`` list."""
    g = _scan_module(tmp_path, """
        def outer(x):
            def inner():
                secret = 42
                return secret
            return inner()
    """)
    payload = get_source("mymod.outer", graph=g)
    assert "secret" not in payload["variables"]["assigned"]


# --------------------------------------------------------------------------- #
# pydantic_fields                                                             #
# --------------------------------------------------------------------------- #


def test_pydantic_fields_attached_to_param(tmp_path: Path) -> None:
    """A param annotated with a known ``BaseModel`` subclass should
    receive that model's fields inline in the signature payload."""
    g = _scan_module(tmp_path, """
        from pydantic import BaseModel

        class OrderRequest(BaseModel):
            product_id: int
            quantity: int = 1

        def create(order: OrderRequest):
            return order.product_id
    """)
    payload = get_source("mymod.create", graph=g)
    order = next(p for p in payload["signature"]["params"] if p["name"] == "order")
    assert order.get("model_qname") == "mymod.OrderRequest"
    assert [f["name"] for f in order["pydantic_fields"]] == ["product_id", "quantity"]


def test_pydantic_fields_unwrap_optional(tmp_path: Path) -> None:
    """``user: Optional[User]`` should still surface the ``User`` fields."""
    g = _scan_module(tmp_path, """
        from typing import Optional
        from pydantic import BaseModel

        class User(BaseModel):
            id: int

        def echo(user: Optional[User]):
            return user
    """)
    payload = get_source("mymod.echo", graph=g)
    user = next(p for p in payload["signature"]["params"] if p["name"] == "user")
    assert user.get("model_qname") == "mymod.User"
    assert [f["name"] for f in user["pydantic_fields"]] == ["id"]


def test_pydantic_fields_absent_for_non_model_annotation(tmp_path: Path) -> None:
    """Builtins / unknown types shouldn't get fake ``pydantic_fields``."""
    g = _scan_module(tmp_path, """
        def greet(name: str):
            return name
    """)
    payload = get_source("mymod.greet", graph=g)
    name = payload["signature"]["params"][0]
    assert "pydantic_fields" not in name


def test_class_node_payload_includes_fields(tmp_path: Path) -> None:
    """``get_source`` on a BaseModel class returns its ``fields``
    straight from the static graph — the inspector can render the
    schema without another parse."""
    g = _scan_module(tmp_path, """
        from pydantic import BaseModel

        class User(BaseModel):
            id: int
            name: str
    """)
    payload = get_source("mymod.User", graph=g)
    assert payload["kind"] == "class"
    assert [f["name"] for f in payload["fields"]] == ["id", "name"]
