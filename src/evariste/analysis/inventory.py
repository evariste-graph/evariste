"""Project-wide inventory: DB schemas, env/settings, integrations.

Everything the code graph doesn't carry.  Where :func:`evariste.scanner.engine.scan`
tells you *what the code is*, this module tells you *what the deployable
depends on*: which tables the service reads/writes, which env vars it
needs to boot, which third-party services it talks to.

Design notes
============

* **Local-mode only.**  Unlike :mod:`evariste.scanner.openapi` (pure graph
  query), this module reads the filesystem.  In cloud bridge-mode
  the gateway has no files to read — the local MCP server runs
  this and ships the result up.
* **Deterministic.**  All lists are sorted; two runs over the same
  tree produce byte-identical dicts.
* **Never emits secret VALUES.**  For ``.env`` files we return only
  the key names.  For ``os.environ.get("X")`` we return the key +
  file + line.  Never the resolved value, even if the var is
  present in our own process environment.
* **Fail soft per sub-reader.**  A broken ``pyproject.toml`` won't
  break the DB scan; a weird SQL string won't break the integrations
  scan.  Each sub-reader catches its own parse errors and reports
  what it could.
* **No external deps.**  stdlib only (``tomllib``, ``json``, ``ast``,
  ``re``, ``pathlib``).

Three sub-scanners
==================

* :func:`_scan_databases` — raw ``CREATE TABLE`` statements embedded
  as Python strings, Alembic ``op.create_table`` calls, SQLAlchemy
  ``__tablename__`` classes.  Returns one entry per table with
  columns + types + which file declared them.
* :func:`_scan_env_vars` — ``.env`` / ``.env.example`` key lists,
  plus every ``os.environ.get`` / ``os.getenv`` / ``os.environ[]``
  call site across ``.py`` files, cross-indexed by env-key name so
  you can see "``PAYMENT_SECRET`` is read in 3 places".
* :func:`_scan_integrations` — top-level ``pyproject.toml``
  dependencies, ``requirements*.txt`` lines, ``package.json``
  ``dependencies`` / ``devDependencies`` keys, each categorised
  through a known-package map (payments / llm / database / cache / …).
"""
from __future__ import annotations

import ast
import json
import re
try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

# --------------------------------------------------------------------------- #
# Walk rules                                                                  #
# --------------------------------------------------------------------------- #

# Directory names we never descend into.  Keeping this a plain tuple
# (not a set) because `in` on a small tuple is fast enough and the
# order is also used as "most-common first" documentation.
_SKIP_DIRS: Tuple[str, ...] = (
    ".git", ".venv", "venv", "node_modules", "__pycache__",
    "dist", "build", ".tox", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", ".next", ".nuxt", "target", "coverage",
    "htmlcov", "frontend-build", "site-packages",
)


def _iter_files(root: Path, *, suffixes: Iterable[str]) -> List[Path]:
    """Walk ``root`` yielding files matching ``suffixes`` outside skip dirs.

    Returns a sorted list so the output of every sub-scanner that
    uses it is deterministic without a second pass.
    """
    want = {s if s.startswith(".") else "." + s for s in suffixes}
    out: List[Path] = []
    skip = set(_SKIP_DIRS)
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if any(part in skip for part in p.parts):
            continue
        if p.suffix in want or p.name in want:
            out.append(p)
    out.sort()
    return out


def _rel(path: Path, root: Path) -> str:
    """Project-relative string so output doesn't depend on absolute paths."""
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


# --------------------------------------------------------------------------- #
# Database schemas (B1)                                                       #
# --------------------------------------------------------------------------- #

# Pulls ``CREATE TABLE [IF NOT EXISTS] <name> ( <cols> )``.  The
# column list capture is lazy so trailing SQL (``WITHOUT ROWID``, etc.)
# past the matching paren is excluded by the depth tracker below.
_CREATE_TABLE_RE = re.compile(
    r"""CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?
        (?P<name>[A-Za-z_][A-Za-z0-9_."]*)\s*\(""",
    re.VERBOSE | re.IGNORECASE,
)

# One column line inside a CREATE TABLE body.  Grabs ``name TYPE …``
# before any trailing comma; ``PRIMARY KEY (…)`` and ``FOREIGN KEY (…)``
# clauses are filtered out by name.
_COL_LINE_RE = re.compile(
    r"""^\s*
        (?P<name>[A-Za-z_][A-Za-z0-9_]*|"[^"]+")\s+
        (?P<type>[A-Za-z]+(?:\([^)]*\))?)
    """,
    re.VERBOSE,
)

_NON_COLUMN_KEYWORDS: frozenset = frozenset(
    {"PRIMARY", "FOREIGN", "UNIQUE", "CHECK", "CONSTRAINT", "INDEX"}
)


@dataclass(frozen=True)
class Column:
    name: str
    type: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Table:
    name: str
    columns: List[Column]
    source: str
    file: str
    line: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "columns": [c.to_dict() for c in self.columns],
            "source": self.source,
            "file": self.file,
            "line": self.line,
        }


def _extract_table_body(text: str, open_idx: int) -> Optional[Tuple[str, int]]:
    """Return the ``(body, length)`` of a ``CREATE TABLE`` body.

    ``open_idx`` points at the character just after the opening ``(``.
    We walk forward tracking paren depth so nested parens inside
    column type parameters (``NUMERIC(10, 2)``) don't terminate the
    body early.  Returns ``None`` when no matching close exists.
    """
    depth = 1
    i = open_idx
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[open_idx:i], i - open_idx
        i += 1
    return None


def _parse_columns(body: str) -> List[Column]:
    """Split a table body on top-level commas and parse each column line."""
    columns: List[Column] = []
    depth = 0
    current: List[str] = []
    for ch in body:
        if ch == "(":
            depth += 1
            current.append(ch)
        elif ch == ")":
            depth -= 1
            current.append(ch)
        elif ch == "," and depth == 0:
            columns.extend(_one_column("".join(current)))
            current = []
        else:
            current.append(ch)
    if current:
        columns.extend(_one_column("".join(current)))
    return columns


def _one_column(line: str) -> List[Column]:
    """Match a single column declaration, filtering out constraints."""
    stripped = line.strip()
    if not stripped:
        return []
    first_word = stripped.split(None, 1)[0].upper()
    if first_word in _NON_COLUMN_KEYWORDS:
        return []
    m = _COL_LINE_RE.match(stripped)
    if not m:
        return []
    name = m.group("name").strip('"')
    col_type = m.group("type").upper()
    return [Column(name=name, type=col_type)]


def _tables_from_sql(text: str, *, file: str, source: str) -> List[Table]:
    """Find every ``CREATE TABLE`` in ``text`` and return parsed tables.

    ``source`` is a short label ("sql_literal" or "sql_file") used by
    the inventory consumer to tell apart tables defined in Python
    strings vs. ``.sql`` files.
    """
    out: List[Table] = []
    for m in _CREATE_TABLE_RE.finditer(text):
        name = m.group("name").strip('"')
        body = _extract_table_body(text, m.end())
        if body is None:
            continue
        body_text, _length = body
        line = text.count("\n", 0, m.start()) + 1
        out.append(Table(
            name=name,
            columns=_parse_columns(body_text),
            source=source,
            file=file,
            line=line,
        ))
    return out


def _tables_from_sqlalchemy(tree: ast.AST, *, file: str) -> List[Table]:
    """Classes that declare ``__tablename__`` → one table entry each.

    Columns are read from ``name = Column(TYPE, ...)`` lines in the
    class body.  Nested classes and anything that isn't an
    :class:`ast.Assign` to a bare name is ignored, matching how
    SQLAlchemy itself consumes model bodies.
    """
    out: List[Table] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        tablename = _find_tablename(node)
        if tablename is None:
            continue
        columns = _sqlalchemy_columns(node)
        out.append(Table(
            name=tablename,
            columns=columns,
            source="sqlalchemy",
            file=file,
            line=node.lineno,
        ))
    return out


def _find_tablename(cls: ast.ClassDef) -> Optional[str]:
    """Scan a class body for ``__tablename__ = 'users'`` (string literal)."""
    for stmt in cls.body:
        if not isinstance(stmt, ast.Assign):
            continue
        for target in stmt.targets:
            if (
                isinstance(target, ast.Name)
                and target.id == "__tablename__"
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                return stmt.value.value
    return None


def _sqlalchemy_columns(cls: ast.ClassDef) -> List[Column]:
    """Pull column declarations from a class body.

    Supports two shapes:

    * **Classic SQLAlchemy** — ``name = Column(TYPE, ...)``.  Type
      name comes from the first argument.
    * **SQLModel / typed ORM** — ``name: TypeAnnotation = Field(...)``
      or ``name: TypeAnnotation = default``.  Type name comes from
      the annotation, so a field like ``created_at: int = Field(...)``
      is read as ``(created_at, INT)``.

    Non-column private attributes (``_sa_...``, ``model_config``,
    etc.) are filtered out so a Pydantic nested ``Config`` block
    on the same model doesn't produce fake columns.
    """
    out: List[Column] = []
    for stmt in cls.body:
        # Shape 1: name = Column(TYPE_NAME, ...)
        if isinstance(stmt, ast.Assign):
            if (
                len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.Call)
                and _call_name(stmt.value.func) == "Column"
            ):
                col_type = "UNKNOWN"
                if stmt.value.args:
                    col_type = _call_name(stmt.value.args[0]) or "UNKNOWN"
                out.append(Column(name=stmt.targets[0].id, type=col_type.upper()))
            continue
        # Shape 2: name: TypeAnnotation = Field(...)
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            name = stmt.target.id
            if name.startswith("_") or name in {"model_config", "__tablename__"}:
                continue
            col_type = _call_name(stmt.annotation) or _ann_text(stmt.annotation)
            out.append(Column(name=name, type=(col_type or "UNKNOWN").upper()))
    return out


def _ann_text(node: ast.AST) -> Optional[str]:
    """Best-effort string form of a type annotation.

    Falls back to ``ast.unparse`` so unions / generics still have
    *some* label even if we can't reduce them to a single name.
    """
    try:
        return ast.unparse(node)
    except Exception:
        return None


def _call_name(node: ast.AST) -> Optional[str]:
    """Short name of a call target: ``Column`` from ``sqlalchemy.Column``."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        return _call_name(node.func)
    return None


def _tables_from_alembic(tree: ast.AST, *, file: str) -> List[Table]:
    """Pull every ``op.create_table("name", Column(...))`` call."""
    out: List[Table] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if _call_name(node.func) != "create_table":
            continue
        if not node.args:
            continue
        first = node.args[0]
        if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
            continue
        tablename = first.value
        columns: List[Column] = []
        for arg in node.args[1:]:
            if not isinstance(arg, ast.Call):
                continue
            if _call_name(arg.func) != "Column":
                continue
            if not arg.args:
                continue
            col_name_node = arg.args[0]
            if not (isinstance(col_name_node, ast.Constant)
                    and isinstance(col_name_node.value, str)):
                continue
            col_type = "UNKNOWN"
            if len(arg.args) >= 2:
                col_type = _call_name(arg.args[1]) or "UNKNOWN"
            columns.append(Column(name=col_name_node.value, type=col_type.upper()))
        out.append(Table(
            name=tablename,
            columns=columns,
            source="alembic",
            file=file,
            line=node.lineno,
        ))
    return out


def _scan_databases(root: Path) -> List[Dict[str, Any]]:
    """Union of SQL-literal, SQLAlchemy, and Alembic table finders.

    De-duplicates by ``(name, file)`` so two readers that find the
    same declaration (e.g. a SQLAlchemy model whose ``__tablename__``
    is also mentioned in a comment literal) don't produce two rows.
    """
    seen: Set[Tuple[str, str]] = set()
    tables: List[Table] = []

    def _add(entries: List[Table]) -> None:
        for t in entries:
            key = (t.name, t.file)
            if key in seen:
                continue
            seen.add(key)
            tables.append(t)

    for py in _iter_files(root, suffixes=["py"]):
        try:
            text = py.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = _rel(py, root)
        _add(_tables_from_sql(text, file=rel, source="sql_literal"))
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        _add(_tables_from_sqlalchemy(tree, file=rel))
        _add(_tables_from_alembic(tree, file=rel))

    for sql in _iter_files(root, suffixes=["sql"]):
        try:
            text = sql.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        _add(_tables_from_sql(text, file=_rel(sql, root), source="sql_file"))

    tables.sort(key=lambda t: (t.name, t.file, t.line or 0))
    return [t.to_dict() for t in tables]


# --------------------------------------------------------------------------- #
# Env vars (B2)                                                               #
# --------------------------------------------------------------------------- #

# ``os.environ.get("X")``, ``os.environ.get('X', default)``,
# ``os.environ["X"]``, ``os.getenv("X")``, ``os.getenv("X", default)``.
# We match the key literal only; the default value (if any) is ignored
# on purpose — we return keys, not values.
_ENV_READ_RE = re.compile(
    r"""os\.
        (?:environ\.get|environ|getenv)
        \s*[\[\(]
        \s*["']
        (?P<key>[A-Za-z_][A-Za-z0-9_]*)
        ["']
    """,
    re.VERBOSE,
)

# ``.env`` lines of the form ``KEY=val`` or ``export KEY=val``.
# Comments and blank lines ignored.
_ENV_FILE_LINE_RE = re.compile(
    r"""^\s*
        (?:export\s+)?
        (?P<key>[A-Za-z_][A-Za-z0-9_]*)
        \s*=
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class EnvRead:
    key: str
    file: str
    line: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _scan_env_declarations(root: Path) -> List[str]:
    """Return every env-key name declared in ``.env*`` files, sorted + unique.

    Values are never read.  We just need the key names.
    """
    keys: Set[str] = set()
    env_files = [p for p in root.rglob(".env*") if p.is_file()
                 and not any(part in _SKIP_DIRS for part in p.parts)]
    for p in sorted(env_files):
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            if line.strip().startswith("#"):
                continue
            m = _ENV_FILE_LINE_RE.match(line)
            if m:
                keys.add(m.group("key"))
    return sorted(keys)


def _scan_env_reads(root: Path) -> List[Dict[str, Any]]:
    """Every ``os.environ.get`` / ``os.getenv`` site in Python code."""
    out: List[EnvRead] = []
    for py in _iter_files(root, suffixes=["py"]):
        try:
            text = py.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = _rel(py, root)
        for m in _ENV_READ_RE.finditer(text):
            key = m.group("key")
            line = text.count("\n", 0, m.start()) + 1
            out.append(EnvRead(key=key, file=rel, line=line))
    out.sort(key=lambda r: (r.key, r.file, r.line))
    return [r.to_dict() for r in out]


def _env_summary(declared: List[str], reads: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Which keys are declared but unread, and vice versa.

    Both lists tend to drift — new feature uses ``NEW_FLAG`` without
    updating ``.env.example``, or the ``.env`` keeps a decommissioned
    key around.  Surfacing both deltas is the whole point.
    """
    read_keys = {r["key"] for r in reads}
    declared_set = set(declared)
    return {
        "declared_but_unread": sorted(declared_set - read_keys),
        "read_but_undeclared": sorted(read_keys - declared_set),
        "declared_count": len(declared_set),
        "read_unique_count": len(read_keys),
    }


# --------------------------------------------------------------------------- #
# Integrations (B3)                                                           #
# --------------------------------------------------------------------------- #

# Known-package → category map.  Deliberately short — covers the
# categories a product manager actually asks about ("does this app
# touch payments?  does it call an LLM?").  Extended organically
# as customers hit gaps.
_PACKAGE_CATEGORY: Dict[str, str] = {
    # payments
    "paddle": "payments",
    "square": "payments",
    # LLM
    "openai": "llm",
    "anthropic": "llm",
    "langchain": "llm",
    "langchain-core": "llm",
    "llama-index": "llm",
    "cohere": "llm",
    "mistralai": "llm",
    # database
    "psycopg2": "database",
    "psycopg2-binary": "database",
    "psycopg": "database",
    "sqlalchemy": "database",
    "sqlmodel": "database",
    "pymongo": "database",
    "pymysql": "database",
    "asyncpg": "database",
    "redis": "cache",
    "aioredis": "cache",
    "memcached": "cache",
    # auth / identity
    "auth0-python": "auth",
    "firebase-admin": "auth",
    "pyjwt": "auth",
    "python-jose": "auth",
    "@auth0/auth0-react": "auth",
    # object storage
    "boto3": "cloud:aws",
    "google-cloud-storage": "cloud:gcp",
    "azure-storage-blob": "cloud:azure",
    # HTTP
    "requests": "http_client",
    "httpx": "http_client",
    "aiohttp": "http_client",
    # observability
    "ddtrace": "observability",
    "opentelemetry-api": "observability",
    "opentelemetry-sdk": "observability",
    # frameworks (noted but not usually asked about)
    "fastapi": "framework:web",
    "flask": "framework:web",
    "django": "framework:web",
    "starlette": "framework:web",
    "next": "framework:web",
    "react": "framework:web",
    "express": "framework:web",
}


@dataclass(frozen=True)
class Integration:
    package: str
    category: str
    manifest: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _categorise(package: str) -> Optional[str]:
    """Map a dependency name to a short category label.

    Returns ``None`` when the package isn't in our map — the caller
    reports it as ``category="other"`` so the counts still add up.
    """
    key = package.lower()
    return _PACKAGE_CATEGORY.get(key)


def _parse_pyproject(path: Path) -> List[str]:
    """Return project.dependencies package names (no version pins)."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return []
    deps = (data.get("project") or {}).get("dependencies") or []
    return [_strip_version(d) for d in deps if isinstance(d, str)]


def _strip_version(spec: str) -> str:
    """Drop ``>=1.2.3``, ``[extra]``, ``;python_version`` qualifiers."""
    out = spec.strip()
    for sep in (";", "[", "<=", ">=", "==", "!=", "~=", "<", ">", " "):
        if sep in out:
            out = out.split(sep, 1)[0]
    return out.strip()


def _parse_requirements(path: Path) -> List[str]:
    """One package per line, comments and ``-r`` includes ignored."""
    out: List[str] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        # Skip comments, pip options (``-r other.txt``, ``--index-url``),
        # and inline VCS/URL dependency specifiers.  Must use the full
        # scheme prefix because a package name like ``httpx`` starts
        # with ``http`` and is NOT a URL.
        if (
            stripped.startswith(("#", "-", "git+"))
            or stripped.startswith(("http://", "https://"))
        ):
            continue
        out.append(_strip_version(stripped))
    return out


def _parse_package_json(path: Path) -> List[str]:
    """Return dependencies + devDependencies keys from a package.json."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    out: Set[str] = set()
    for key in ("dependencies", "devDependencies", "peerDependencies"):
        section = data.get(key) or {}
        if isinstance(section, dict):
            out.update(section.keys())
    return sorted(out)


def _scan_integrations(root: Path) -> List[Dict[str, Any]]:
    """Collect dependencies across every manifest we recognise."""
    integrations: List[Integration] = []
    seen: Set[Tuple[str, str]] = set()

    def _add(packages: Iterable[str], manifest: str) -> None:
        for pkg in packages:
            if not pkg:
                continue
            key = (pkg.lower(), manifest)
            if key in seen:
                continue
            seen.add(key)
            category = _categorise(pkg) or "other"
            integrations.append(Integration(
                package=pkg, category=category, manifest=manifest,
            ))

    for py_proj in root.rglob("pyproject.toml"):
        if any(part in _SKIP_DIRS for part in py_proj.parts):
            continue
        _add(_parse_pyproject(py_proj), _rel(py_proj, root))

    for req in root.rglob("requirements*.txt"):
        if any(part in _SKIP_DIRS for part in req.parts):
            continue
        _add(_parse_requirements(req), _rel(req, root))

    for pkg_json in root.rglob("package.json"):
        if any(part in _SKIP_DIRS for part in pkg_json.parts):
            continue
        _add(_parse_package_json(pkg_json), _rel(pkg_json, root))

    integrations.sort(key=lambda i: (i.category, i.package, i.manifest))
    return [i.to_dict() for i in integrations]


# --------------------------------------------------------------------------- #
# Top level                                                                   #
# --------------------------------------------------------------------------- #

def scan_inventory(root: Path) -> Dict[str, Any]:
    """Full inventory: databases + env vars + integrations.

    Returns ``{"databases": [...], "env_vars": {...}, "integrations": [...]}``
    with per-section counts rolled up into ``summary``.  ``env_vars`` is
    itself a dict with ``declared``, ``reads``, and ``summary`` keys so
    a caller can report "declared but unread" / "read but undeclared"
    without a second pass.
    """
    root = Path(root).resolve()
    databases = _scan_databases(root)
    declared = _scan_env_declarations(root)
    reads = _scan_env_reads(root)
    integrations = _scan_integrations(root)

    categories: Dict[str, int] = {}
    for item in integrations:
        categories[item["category"]] = categories.get(item["category"], 0) + 1

    return {
        "root": str(root),
        "databases": databases,
        "env_vars": {
            "declared": declared,
            "reads": reads,
            "summary": _env_summary(declared, reads),
        },
        "integrations": integrations,
        "summary": {
            "tables": len({t["name"] for t in databases}),
            "env_declared": len(declared),
            "env_read_sites": len(reads),
            "integrations": len(integrations),
            "integration_categories": dict(sorted(categories.items())),
        },
    }


__all__ = ["scan_inventory"]
