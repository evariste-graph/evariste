"""Name resolution and the analyses that depend on it (audit_flow, dust)."""

from __future__ import annotations

import textwrap
from pathlib import Path

from evariste.analysis.dead_code import dead_functions
from evariste.analysis.stack_audit import orm_api_db_front
from evariste.graph.model import Graph
from evariste.scanner.engine import scan


def _write(root: Path, files: dict) -> None:
    for rel, src in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(src))


def _calls(g: Graph, source: str):
    return {e.target for e in g.edges if e.source == source and e.kind == "call"}


APP = {
    "pyproject.toml": '[project]\nname = "x"\n[project.scripts]\nx = "app.cli:main"\n',
    "app/__init__.py": "",
    "app/cli.py": "def main():\n    return 0\n",
    "app/models/__init__.py": "from app.models.user import User\n",
    "app/models/user.py": """
        class User:
            def save(self):
                return 1
    """,
    "app/services/__init__.py": "",
    "app/services/users.py": """
        from app.models import User

        def make():
            u = User()
            return u.save()
    """,
}


def test_scan_inside_package_resolves_imports_through_parent_name(tmp_path: Path) -> None:
    _write(tmp_path, {**APP, **{f"app/m{i}.py": "from app.services.users import make\n"
                                "def f():\n    return make()\n" for i in range(12)}})
    g = scan(tmp_path / "app", graph=Graph())
    assert "services.users.make" in _calls(g, "m0.f")
    assert g.warnings == []


def test_warns_when_imports_of_the_root_name_stay_unresolved(tmp_path: Path) -> None:
    files = {"pyproject.toml": "", "app/__init__.py": "", "app/a.py": "def f():\n    pass\n"}
    files.update({f"app/sub/m{i}.py": "import app.a.missing as x\n"
                  "def g():\n    return x.call()\n" for i in range(12)})
    _write(tmp_path, files)
    g = scan(tmp_path / "app" / "sub", graph=Graph())
    assert len(g.warnings) == 1 and "imports name 'app'" in g.warnings[0]
    assert scan(tmp_path, graph=Graph()).warnings == []


def test_local_variable_named_like_root_is_not_an_import(tmp_path: Path) -> None:
    files = {f"src/m{i}.py": "def f(src):\n    return src.count('x')\n" for i in range(12)}
    _write(tmp_path, files)
    assert scan(tmp_path / "src", graph=Graph()).warnings == []


def test_reexport_through_package_init(tmp_path: Path) -> None:
    _write(tmp_path, APP)
    g = scan(tmp_path, graph=Graph())
    assert "app.models.user.User.save" in _calls(g, "app.services.users.make")


def test_typed_field_chain_and_self_calls(tmp_path: Path) -> None:
    _write(tmp_path, {"store.py": """
        class UserRepo:
            def find(self):
                return self._load()

            def _load(self):
                return 1

        class Store:
            def __init__(self):
                self.users = UserRepo()

        BUS = Store()

        def handler(store: Store):
            return store.users.find()

        def via_global():
            return BUS.users.find()
    """})
    g = scan(tmp_path, graph=Graph())
    assert "store.UserRepo.find" in _calls(g, "store.handler")
    assert "store.UserRepo.find" in _calls(g, "store.via_global")
    assert "store.UserRepo._load" in _calls(g, "store.UserRepo.find")


def test_dust_ignores_refs_tests_overrides_and_entry_points(tmp_path: Path) -> None:
    _write(tmp_path, {**APP, "app/registry.py": """
        import ast

        def used_as_value():
            pass

        def unused():
            pass

        HANDLERS = {"x": used_as_value}

        class V(ast.NodeVisitor):
            def visit_Name(self, node):
                pass

        if __name__ == "__main__":
            unused_main = None
    """, "tests/test_x.py": "def test_it():\n    pass\n"})
    dead = {n.id for n in dead_functions(scan(tmp_path, graph=Graph()))}
    assert "app.registry.unused" in dead
    for live in ("app.registry.used_as_value", "app.registry.V.visit_Name",
                 "tests.test_x.test_it", "app.cli.main", "app.models.user.User.save"):
        assert live not in dead


def test_audit_reads_writes_from_code_not_text(tmp_path: Path) -> None:
    _write(tmp_path, {"app.py": '''
        from fastapi import FastAPI
        from sqlalchemy.orm import DeclarativeBase

        app = FastAPI()

        class Base(DeclarativeBase):
            pass

        class Project(Base):
            __tablename__ = "projects"

        def shape(db):
            """Never writes a Project."""
            kept = set()
            kept.add(1)
            return db.get(Project, 1)

        def save(db):
            db.add(Project())

        @app.get("/p")
        def read_p(db=None):
            return shape(db)

        @app.post("/p")
        def write_p(db=None):
            return save(db)
    '''})
    chains = {c["route"]: c for c in orm_api_db_front(scan(tmp_path, graph=Graph()))["chains"]}
    assert chains["GET /p"]["models"] == {"Project": "read"}
    assert "get_writes" not in chains["GET /p"]["breaks"]
    assert chains["POST /p"]["models"] == {"Project": "write"}


SHAPES = {
    "pyproject.toml": "",
    "svc/__init__.py": "",
    "svc/db.py": '''
        from typing import Protocol
        from sqlmodel import Field, SQLModel

        SCHEMA = "CREATE TABLE IF NOT EXISTS previews (token TEXT PRIMARY KEY)"

        class ItemBase(SQLModel):
            name: str

        class Item(ItemBase, table=True):
            id: int = Field(primary_key=True)

        class Backend(Protocol):
            def create_preview(self, token: str) -> None: ...
            def count(self) -> int: ...

        class PreviewsMixin:
            def create_preview(self, token):
                self.conn.execute("INSERT INTO previews (token) VALUES (?)", (token,))

        class Store(PreviewsMixin):
            def count(self):
                return self.conn.execute("SELECT count(*) FROM previews").fetchone()[0]
    ''',
    "svc/api.py": '''
        from fastapi import APIRouter
        from svc.db import Backend, Item

        router = APIRouter()

        def register(router: APIRouter, backend: Backend) -> None:
            @router.post("/previews")
            def create(token: str) -> dict:
                backend.create_preview(token)
                return {"ok": True}

        @router.get("/items")
        def items(session=None) -> list:
            return session.exec(select(Item)).all()
    ''',
}


def test_closure_param_and_protocol_reach_the_implementation(tmp_path: Path) -> None:
    _write(tmp_path, SHAPES)
    g = scan(tmp_path, graph=Graph())
    assert "svc.db.PreviewsMixin.create_preview" in _calls(g, "svc.api.register.create")


def test_audit_counts_sqlmodel_tables_and_raw_sql_tables(tmp_path: Path) -> None:
    _write(tmp_path, SHAPES)
    report = orm_api_db_front(scan(tmp_path, graph=Graph()))
    chains = {c["route"]: c for c in report["chains"]}
    assert chains["GET /items"]["models"] == {"Item": "read"}
    assert chains["POST /previews"]["models"] == {"previews": "write"}


def test_scan_warnings_survive_the_cache(tmp_path: Path, monkeypatch) -> None:
    from evariste.scanner.cache import scan_cached

    monkeypatch.setenv("EVARISTE_CACHE_DIR", str(tmp_path / "cache"))
    files = {"pyproject.toml": "", "app/__init__.py": "", "app/a.py": "def f():\n    pass\n"}
    files.update({f"app/sub/m{i}.py": "import app.a.missing as x\n" for i in range(6)})
    _write(tmp_path, files)
    first = scan_cached([tmp_path / "app" / "sub"])
    again = scan_cached([tmp_path / "app" / "sub"])
    assert first.warnings and again.warnings == first.warnings
