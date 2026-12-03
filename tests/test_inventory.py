"""Tests for :mod:`evariste.analysis.inventory`.

Three groups:

* **databases** — raw ``CREATE TABLE`` literals, SQLAlchemy
  ``__tablename__`` classes with both ``Column(...)`` and
  SQLModel ``Field(...)`` shapes, Alembic ``op.create_table``.
* **env vars** — ``.env`` / ``.env.example`` declarations,
  ``os.environ.get`` and friends, drift summary.
* **integrations** — ``pyproject.toml``, ``requirements.txt``,
  ``package.json``; known-package categorisation; unknown
  fallback.
* **MCP tool** — ``tool_inventory`` with and without a scanned
  path.
* **End-to-end** — one tmp project exercising every reader.
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

from evariste.analysis.inventory import scan_inventory
from evariste.mcp.context import Context
from evariste.mcp.tools.analysis import tool_inventory


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #

def _write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body).lstrip())


# --------------------------------------------------------------------------- #
# Databases                                                                   #
# --------------------------------------------------------------------------- #

def test_sql_literal_in_python_string_captured(tmp_path: Path) -> None:
    """A ``CREATE TABLE`` embedded in a Python string literal is picked up."""
    _write(tmp_path / "store.py", '''
        SQL = """
        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            email TEXT NOT NULL,
            created_at INTEGER NOT NULL
        )
        """
    ''')
    inv = scan_inventory(tmp_path)
    users = [t for t in inv["databases"] if t["name"] == "users"]
    assert len(users) == 1
    assert users[0]["source"] == "sql_literal"
    names = [c["name"] for c in users[0]["columns"]]
    assert names == ["id", "email", "created_at"]


def test_sql_literal_handles_nested_parens_in_column_type(tmp_path: Path) -> None:
    """``NUMERIC(10, 2)`` must not terminate the body early."""
    _write(tmp_path / "store.py", '''
        _SQL = """
        CREATE TABLE prices (
            amount NUMERIC(10, 2) NOT NULL,
            currency TEXT NOT NULL
        )
        """
    ''')
    inv = scan_inventory(tmp_path)
    table = next(t for t in inv["databases"] if t["name"] == "prices")
    names = [c["name"] for c in table["columns"]]
    assert names == ["amount", "currency"]


def test_sql_literal_filters_out_primary_and_foreign_key_clauses(tmp_path: Path) -> None:
    _write(tmp_path / "store.py", '''
        _SQL = """
        CREATE TABLE items (
            id INTEGER NOT NULL,
            name TEXT NOT NULL,
            PRIMARY KEY (id),
            FOREIGN KEY (name) REFERENCES other(name)
        )
        """
    ''')
    inv = scan_inventory(tmp_path)
    table = next(t for t in inv["databases"] if t["name"] == "items")
    names = [c["name"] for c in table["columns"]]
    assert names == ["id", "name"]  # PRIMARY / FOREIGN dropped


def test_sqlalchemy_classic_column_shape(tmp_path: Path) -> None:
    _write(tmp_path / "models.py", '''
        class Users:
            __tablename__ = "users"
            id = Column(Integer, primary_key=True)
            email = Column(String, index=True)
    ''')
    inv = scan_inventory(tmp_path)
    table = next(t for t in inv["databases"] if t["name"] == "users")
    assert table["source"] == "sqlalchemy"
    types = {c["name"]: c["type"] for c in table["columns"]}
    assert types == {"id": "INTEGER", "email": "STRING"}


def test_sqlalchemy_sqlmodel_field_shape_uses_annotation(tmp_path: Path) -> None:
    """SQLModel's ``name: Type = Field(...)`` extracts the annotation."""
    _write(tmp_path / "models.py", '''
        class Users:
            __tablename__ = "users"
            id: int = Field(primary_key=True)
            email: str = Field(index=True)
            bio: Optional[str] = None
    ''')
    inv = scan_inventory(tmp_path)
    table = next(t for t in inv["databases"] if t["name"] == "users")
    assert table["source"] == "sqlalchemy"
    types = {c["name"]: c["type"] for c in table["columns"]}
    assert types == {"id": "INT", "email": "STR", "bio": "OPTIONAL[STR]"}


def test_alembic_create_table_captured(tmp_path: Path) -> None:
    _write(tmp_path / "migrations" / "versions" / "0001.py", '''
        def upgrade():
            op.create_table(
                "users",
                Column("id", Integer, primary_key=True),
                Column("email", String),
            )
    ''')
    inv = scan_inventory(tmp_path)
    table = next(t for t in inv["databases"] if t["name"] == "users")
    assert table["source"] == "alembic"
    names = [c["name"] for c in table["columns"]]
    assert names == ["id", "email"]


def test_tables_deterministic_order(tmp_path: Path) -> None:
    _write(tmp_path / "a.py", 'S = """CREATE TABLE b (x INTEGER)"""')
    _write(tmp_path / "b.py", 'S = """CREATE TABLE a (x INTEGER)"""')
    inv1 = scan_inventory(tmp_path)
    inv2 = scan_inventory(tmp_path)
    assert inv1 == inv2
    names = [t["name"] for t in inv1["databases"]]
    assert names == sorted(names)


# --------------------------------------------------------------------------- #
# Env vars                                                                    #
# --------------------------------------------------------------------------- #

def test_env_declarations_only_return_keys_never_values(tmp_path: Path) -> None:
    """Security: ``.env`` *values* must never surface in output."""
    _write(tmp_path / ".env", '''
        PAYMENT_SECRET=sk_live_SECRETVALUE_DO_NOT_LEAK
        DATABASE_URL=postgres://user:pw@host/db
        # comment
        export API_KEY=abc
    ''')
    inv = scan_inventory(tmp_path)
    declared = inv["env_vars"]["declared"]
    assert set(declared) == {"PAYMENT_SECRET", "DATABASE_URL", "API_KEY"}
    # Serialize the whole dict and search for any secret substrings.
    blob = json.dumps(inv)
    assert "sk_live_SECRETVALUE_DO_NOT_LEAK" not in blob
    assert "postgres://user:pw" not in blob


def test_env_reads_capture_file_and_line(tmp_path: Path) -> None:
    _write(tmp_path / "app.py", '''
        import os
        A = os.environ.get("A")
        B = os.environ["B"]
        C = os.getenv("C", "default")
    ''')
    inv = scan_inventory(tmp_path)
    reads = {r["key"]: r for r in inv["env_vars"]["reads"]}
    assert set(reads) == {"A", "B", "C"}
    assert reads["A"]["file"] == "app.py"
    assert reads["A"]["line"] >= 2


def test_env_summary_shows_drift_both_directions(tmp_path: Path) -> None:
    """A declared-but-unread key and a read-but-undeclared key."""
    _write(tmp_path / ".env.example", 'OLD_KEY=\nSHARED=')
    _write(tmp_path / "app.py", '''
        import os
        os.environ.get("SHARED")
        os.environ.get("NEW_KEY")
    ''')
    inv = scan_inventory(tmp_path)
    summary = inv["env_vars"]["summary"]
    assert summary["declared_but_unread"] == ["OLD_KEY"]
    assert summary["read_but_undeclared"] == ["NEW_KEY"]


# --------------------------------------------------------------------------- #
# Integrations                                                                #
# --------------------------------------------------------------------------- #

def test_pyproject_dependencies_are_categorised(tmp_path: Path) -> None:
    _write(tmp_path / "pyproject.toml", '''
        [project]
        name = "demo"
        dependencies = [
          "fastapi>=0.100",
          "paddle==5.0.0",
          "openai~=1.0",
          "psycopg2-binary",
          "something-weird",
        ]
    ''')
    inv = scan_inventory(tmp_path)
    by_pkg = {i["package"]: i for i in inv["integrations"]}
    assert by_pkg["fastapi"]["category"] == "framework:web"
    assert by_pkg["paddle"]["category"] == "payments"
    assert by_pkg["openai"]["category"] == "llm"
    assert by_pkg["psycopg2-binary"]["category"] == "database"
    assert by_pkg["something-weird"]["category"] == "other"


def test_requirements_txt_lines_parsed(tmp_path: Path) -> None:
    _write(tmp_path / "requirements.txt", '''
        # comment
        redis==5.0
        httpx>=0.24
        -r other.txt
    ''')
    inv = scan_inventory(tmp_path)
    pkgs = {i["package"] for i in inv["integrations"]}
    assert "redis" in pkgs
    assert "httpx" in pkgs
    assert "-r" not in pkgs  # include line filtered out


def test_package_json_dependencies_parsed(tmp_path: Path) -> None:
    _write(tmp_path / "package.json", json.dumps({
        "dependencies": {"next": "14", "react": "18"},
        "devDependencies": {"@types/node": "20"},
    }))
    inv = scan_inventory(tmp_path)
    pkgs = {i["package"] for i in inv["integrations"]}
    assert pkgs >= {"next", "react", "@types/node"}


def test_broken_pyproject_does_not_crash_other_readers(tmp_path: Path) -> None:
    _write(tmp_path / "pyproject.toml", "this is not valid toml {{{")
    _write(tmp_path / ".env", "PADDLE_SECRET=x")
    inv = scan_inventory(tmp_path)
    assert inv["integrations"] == []  # broken file produced nothing
    assert "PADDLE_SECRET" in inv["env_vars"]["declared"]  # other reader still ran


# --------------------------------------------------------------------------- #
# MCP tool wiring                                                             #
# --------------------------------------------------------------------------- #

def test_inventory_tool_without_source_path_returns_structured_error() -> None:
    """Bridge-mode safety: no filesystem → structured error, no exception."""
    out = tool_inventory({}, Context())
    assert "error" in out
    assert "local" in out["error"].lower()


def test_inventory_tool_with_source_path_runs(tmp_path: Path) -> None:
    _write(tmp_path / "pyproject.toml", '[project]\nname = "x"\ndependencies = ["paddle"]')
    out = tool_inventory({}, Context(source_path=str(tmp_path)))
    assert out["summary"]["integrations"] == 1
    assert out["integrations"][0]["package"] == "paddle"
    assert out["integrations"][0]["category"] == "payments"


# --------------------------------------------------------------------------- #
# End-to-end                                                                  #
# --------------------------------------------------------------------------- #

def test_end_to_end_full_project(tmp_path: Path) -> None:
    """One project exercising every reader at once."""
    _write(tmp_path / "pyproject.toml", '''
        [project]
        name = "demo"
        dependencies = ["fastapi", "openai", "paddle"]
    ''')
    _write(tmp_path / ".env.example", 'PADDLE_SECRET=\nOPENAI_API_KEY=')
    _write(tmp_path / "app" / "main.py", '''
        import os
        PAY = os.environ.get("PADDLE_SECRET")
        KEY = os.getenv("OPENAI_API_KEY")
        EXTRA = os.environ.get("NEW_KEY")

        class User:
            __tablename__ = "users"
            id: int = Field(primary_key=True)
            email: str = Field()

        _SQL = """
        CREATE TABLE sessions (
            token TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL
        )
        """
    ''')
    inv = scan_inventory(tmp_path)

    # Databases
    names = {t["name"] for t in inv["databases"]}
    assert names == {"users", "sessions"}

    # Env drift surfaces NEW_KEY as read-but-undeclared.
    assert "NEW_KEY" in inv["env_vars"]["summary"]["read_but_undeclared"]
    assert "PADDLE_SECRET" in inv["env_vars"]["declared"]

    # Integrations categorised.
    by_cat: dict = {}
    for i in inv["integrations"]:
        by_cat.setdefault(i["category"], set()).add(i["package"])
    assert "fastapi" in by_cat["framework:web"]
    assert "openai" in by_cat["llm"]
    assert "paddle" in by_cat["payments"]
