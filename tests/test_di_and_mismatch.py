"""FastAPI ``Depends`` wiring shows up as callers; ``mismatch`` counts
callers that rely on a default."""
from __future__ import annotations

import json
from pathlib import Path

from evariste.graph.model import reset_active_graph, set_active_graph
from evariste.mcp.context import Context
from evariste.mcp.dispatch import dispatch
from evariste.scanner.engine import Graph, scan


def _write(root: Path, files: dict) -> Path:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return root


def _repo(root: Path, pkg: str = "app") -> Path:
    return _write(root, {
        f"{pkg}/__init__.py": "",
        f"{pkg}/api/__init__.py": "",
        f"{pkg}/api/deps.py": (
            "from typing import Annotated\n"
            "from fastapi import Depends\n"
            "def get_current_user():\n    return 1\n"
            "CurrentUser = Annotated[int, Depends(get_current_user)]\n"
            "def require_trial(user: CurrentUser):\n    return user\n"
            "EditorUser = Annotated[int, Depends(require_trial)]\n"
            "def get_db():\n    yield None\n"),
        f"{pkg}/api/families.py": (
            "from fastapi import APIRouter, Depends\n"
            "from app.api.deps import EditorUser, CurrentUser, get_db\n"
            "from app.services import family as svc\n"
            "router = APIRouter(prefix='/api/families')\n"
            "@router.post('')\n"
            "def create(user: EditorUser, db=Depends(get_db)):\n"
            "    return svc.add_member(db, user, is_primary=True)\n"
            "@router.post('/join')\n"
            "def join(user: EditorUser):\n    return svc.add_member(None, user)\n"
            "@router.get('')\n"
            "def read(user: CurrentUser):\n    return user\n"),
        f"{pkg}/api/calendar.py": (
            "from fastapi import APIRouter, Depends\n"
            "from app.api import deps\n"
            "from app.services import family as svc\n"
            "router = APIRouter(dependencies=[Depends(deps.require_trial)])\n"
            "@router.post('/api/events')\n"
            "def add_event():\n"
            "    svc.add_member(None, 2)\n"
            "    svc.add_member(None, 3, False)\n"),
        f"{pkg}/services/__init__.py": "",
        f"{pkg}/services/family.py": (
            "def add_member(db, user, is_primary: bool = False):\n    return user\n"
            "def _button_email(to, label='Ouvrir'):\n    return to\n"
            "def invite(x):\n"
            "    _button_email(x, label='Voir')\n"
            "    _button_email(x, label='Voir')\n"
            "def remind(x, flag=False):\n    return x\n"
            "def once():\n    remind(1, flag=True)\n"),
    })


def _call(g: Graph, name: str, args: dict) -> dict:
    tok = set_active_graph(g)
    try:
        resp = dispatch({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                         "params": {"name": name, "arguments": args}}, Context())
    finally:
        reset_active_graph(tok)
    return resp["result"]["structuredContent"]


def _callers(g: Graph, target: str) -> set:
    return {e.source for e in g.edges if e.kind == "call" and e.target == target}


def test_depends_alias_inline_and_router_level_become_callers(tmp_path: Path) -> None:
    g = Graph()
    scan(str(_repo(tmp_path)), graph=g)
    assert _callers(g, "app.api.deps.require_trial") == {
        "app.api.families.create", "app.api.families.join", "app.api.calendar.add_event"}
    assert _callers(g, "app.api.deps.get_current_user") == {
        "app.api.deps.require_trial", "app.api.families.read"}
    assert _callers(g, "app.api.deps.get_db") == {"app.api.families.create"}
    edge = g.find_edge("app.api.families.join", "app.api.deps.require_trial", "call")
    assert edge is not None and edge.call_lines == [9]


def test_depends_alias_resolves_in_src_layout(tmp_path: Path) -> None:
    root = tmp_path / "backend"
    _repo(root / "src")
    g = Graph()
    scan(str(root), graph=g)
    gate = next(i for i in g.nodes if i.endswith("api.deps.require_trial"))
    assert {c.rsplit(".", 1)[-1] for c in _callers(g, gate)} == {"create", "join", "add_event"}


def test_mismatch_respects_callers_using_the_default(tmp_path: Path) -> None:
    g = Graph()
    scan(str(_repo(tmp_path)), graph=g)
    p = g.nodes["app.services.family.add_member"].params["is_primary"]
    assert (p["calls"], p["omitted"], p["observed"]) == (4, 2, ["False", "True"])

    found = {(f["id"].rsplit(".", 1)[-1], f["param"], f["kind"])
             for f in _call(g, "mismatch", {"scope": "app.services"})["findings"]}
    assert not any(name == "add_member" for name, _, _ in found)
    assert ("_button_email", "label", "unused_default") in found
    # One call site passing a literal is not evidence of anything.
    assert not any(name == "remind" for name, _, _ in found)


def test_mismatch_ignores_dynamic_arguments(tmp_path: Path) -> None:
    _write(tmp_path, {
        "m.py": ("def f(mode='a'):\n    return mode\n"
                 "def g(x):\n    f(mode='b')\n    f(mode=x)\n    f(**{'mode': 'c'})\n"),
    })
    g = Graph()
    scan(str(tmp_path), graph=g)
    p = g.nodes["m.f"].params["mode"]
    assert (p["calls"], p["omitted"], p["dynamic"]) == (3, 0, 2)
    assert _call(g, "mismatch", {})["findings"] == []


def test_typed_receiver_calls_reach_the_mixin_method(tmp_path: Path) -> None:
    root = tmp_path / "backend"
    _write(root, {
        "src/app/__init__.py": "",
        "src/app/store/__init__.py": (
            "from ._users import UsersMixin\n"
            "class Store(UsersMixin):\n"
            "    def close(self):\n        pass\n"
        ),
        "src/app/store/_users.py": (
            "class UsersMixin:\n"
            "    def create_repo(self, name):\n        return name\n"
        ),
        "src/app/routes.py": (
            "from typing import Optional\n"
            "from fastapi import Depends\n"
            "from app.store import Store\n"
            "def _get_store():\n    return Store()\n"
            "def create(store: Store = Depends(_get_store)):\n"
            "    return store.create_repo('a')\n"
            "def maybe(store: Optional[Store] = None):\n"
            "    store.close()\n"
            "def local():\n"
            "    s = Store()\n"
            "    s.create_repo('b')\n"
        ),
    })
    g = Graph()
    scan(str(root), graph=g)
    mixin = next(i for i in g.nodes if i.endswith("store._users.UsersMixin.create_repo"))
    close = next(i for i in g.nodes if i.endswith("store.Store.close"))
    assert {c.rsplit(".", 1)[-1] for c in _callers(g, mixin)} == {"create", "local"}
    assert {c.rsplit(".", 1)[-1] for c in _callers(g, close)} == {"maybe"}
    sites = _call(g, "trace", {"id": mixin})
    assert sites["count"] == 2
