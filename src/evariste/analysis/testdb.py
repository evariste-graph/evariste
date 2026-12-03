"""A throwaway database built from the scanned ORM models.

Every table :func:`evariste.analysis.stack_audit.orm_models` finds becomes a
SQLite table with the same name and columns, filled with rows that
look like the real thing (emails, phones, amounts, dates) and foreign
keys that point at rows that exist. Apps under preview get its URL
instead of any production DSN.

Columns come from :func:`evariste.analysis.architecture.class_fields`,
including those a model inherits from mixins (``IdMixin``,
``TimestampMixin``). Values are seeded, so two builds of the same
schema give the same rows.
"""
from __future__ import annotations

import json
import random
import re
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from evariste.graph.model import Graph, Node

_ROWS = 20
_SAMPLE = 3

_FIRST = ["Camille", "Louis", "Emma", "Hugo", "Léa", "Jules", "Chloé", "Lucas", "Inès", "Nathan",
          "Sarah", "Adam", "Manon", "Noah", "Zoé", "Gabriel", "Alice", "Raphaël", "Jade", "Arthur"]
_LAST = ["Martin", "Bernard", "Dubois", "Thomas", "Robert", "Richard", "Petit", "Durand", "Leroy",
         "Moreau", "Simon", "Laurent", "Lefebvre", "Michel", "Garcia", "David", "Bertrand", "Roux"]
_WORDS = ("school pickup weekend dentist invoice holiday swimming lesson birthday uniform "
          "canteen transport insurance doctor trip books music football summer camp").split()
_CITIES = ["Paris", "Lyon", "Marseille", "Toulouse", "Nantes", "Lille", "Bordeaux", "Nice"]

_PY_TYPES = {
    "int": "INTEGER", "float": "REAL", "Decimal": "NUMERIC", "bool": "BOOLEAN",
    "datetime": "TIMESTAMP", "date": "DATE", "time": "TIME", "str": "TEXT",
    "bytes": "BLOB", "dict": "JSON", "list": "JSON", "UUID": "TEXT", "uuid": "TEXT",
}
_SA_TYPES = {
    "BigInteger": "INTEGER", "SmallInteger": "INTEGER", "Integer": "INTEGER",
    "Numeric": "NUMERIC", "Float": "REAL", "Boolean": "BOOLEAN", "DateTime": "TIMESTAMP",
    "Date": "DATE", "Time": "TIME", "Text": "TEXT", "String": "TEXT", "LargeBinary": "BLOB",
    "JSON": "JSON", "JSONB": "JSON", "Uuid": "TEXT", "UUID": "TEXT", "Enum": "TEXT",
}
_BASE_SKIP = {"Base", "DeclarativeBase", "Model", "SQLModel", "object", "Generic"}


def _sql_type(field: Dict[str, Any]) -> str:
    if field.get("sql_type") in _SA_TYPES:
        return _SA_TYPES[field["sql_type"]]
    head = re.split(r"[\[\]| ,]", (field.get("type") or "").strip())[0].split(".")[-1]
    return _PY_TYPES.get(head, "TEXT")


def _fields_with_mixins(graph: Graph, model: Node, by_label: Dict[str, Node],
                        seen: Optional[Set[str]] = None) -> List[Dict[str, Any]]:
    """Columns of ``model``, inherited ones first, without repeats."""
    from evariste.analysis.architecture import _base_names, _src, class_fields

    seen = seen if seen is not None else set()
    if model.id in seen:
        return []
    seen.add(model.id)
    out: List[Dict[str, Any]] = []
    for base in sorted(_base_names(model) - _BASE_SKIP):
        parent = by_label.get(base)
        if parent is not None:
            out.extend(_fields_with_mixins(graph, parent, by_label, seen))
    out.extend(class_fields(_src(graph, model)))
    unique: Dict[str, Dict[str, Any]] = {}
    for f in out:
        unique[f["column"]] = f
    return list(unique.values())


def schema_from_graph(graph: Graph) -> List[Dict[str, Any]]:
    """``[{table, columns}]`` for every ORM model, parents before children."""
    from evariste.analysis.architecture import _TABLENAME, _src
    from evariste.analysis.stack_audit import orm_models

    models = orm_models(graph)
    by_label = {n.label: n for n in graph.nodes.values() if n.kind == "class"}
    tables: Dict[str, Dict[str, Any]] = {}
    for model in models.values():
        tname = _TABLENAME.search(_src(graph, model))
        if not tname:
            continue
        cols = _fields_with_mixins(graph, model, by_label)
        if not any(c["pk"] for c in cols):
            cols.insert(0, {"name": "id", "column": "id", "type": "int", "sql_type": "Integer",
                            "pk": True, "fk": None, "nullable": False, "unique": True})
        tables[tname.group(1)] = {"table": tname.group(1), "model": model.label, "columns": cols}
    return _parents_first(tables)


def _parents_first(tables: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    order: List[str] = []
    state: Dict[str, int] = {}

    def visit(name: str) -> None:
        if state.get(name) == 2:
            return
        if state.get(name) == 1:     # a cycle: the later table's FK gets NULLs
            return
        state[name] = 1
        for c in tables[name]["columns"]:
            if c["fk"] in tables and c["fk"] != name:
                visit(c["fk"])
        state[name] = 2
        order.append(name)

    for name in sorted(tables):
        visit(name)
    return [tables[n] for n in order]


def _value(col: Dict[str, Any], i: int, rng: random.Random, ids: Dict[str, List[int]]) -> Any:
    value = _raw_value(col, i, rng, ids)
    if col["unique"] and not col["fk"]:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return i + 1
        if isinstance(value, str) and str(i) not in value:
            return f"{value}-{i}"
    return value


def _raw_value(col: Dict[str, Any], i: int, rng: random.Random, ids: Dict[str, List[int]]) -> Any:
    name = col["column"].lower()
    kind = _sql_type(col)
    if col["fk"]:
        pool = ids.get(col["fk"]) or []
        if not pool:
            return None
        # One row per parent when the key is unique (one subscription per user).
        return pool[i] if col["unique"] else rng.choice(pool)
    first, last = _FIRST[i % len(_FIRST)], _LAST[(i * 7) % len(_LAST)]
    if kind == "BOOLEAN" or name.startswith(("is_", "has_", "can_")):
        return 1 if rng.random() < 0.7 else 0
    if kind in ("TIMESTAMP", "DATE") or name.endswith(("_at", "_on", "date", "expiry")):
        day = datetime(2026, 1, 1) + timedelta(days=rng.randint(0, 300), minutes=rng.randint(0, 1439))
        if "birth" in name:
            day = datetime(2012, 1, 1) + timedelta(days=rng.randint(0, 3650))
        return day.date().isoformat() if kind == "DATE" else day.isoformat(sep=" ")
    if kind in ("INTEGER", "REAL", "NUMERIC"):
        if any(k in name for k in ("amount", "price", "total", "cost", "balance")):
            return round(rng.uniform(5, 500), 2)
        if "seat" in name or "rank" in name or "position" in name or "order" in name:
            return i + 1
        return rng.randint(1, 100)
    if kind == "JSON":
        return json.dumps({"note": rng.choice(_WORDS)})
    if kind == "BLOB":
        return b"evariste test file"
    if any(k in name for k in ("amount", "price", "total", "cost", "balance")):
        return f"{rng.uniform(5, 500):.2f}"
    if "percent" in name or "share" in name:
        return str(rng.choice([25, 50, 60, 75]))
    if "category" in name or "tag" in name:
        return rng.choice(["school", "health", "leisure", "food", "clothing", "transport"])
    if "email" in name:
        return f"{first}.{last}.{i}@example.test".lower().replace("é", "e").replace("ë", "e")
    if "username" in name or name == "login" or name == "handle":
        return f"{first.lower()}{i}"
    if "first" in name:
        return first
    if "last" in name or "surname" in name:
        return last
    if "name" in name:
        return f"{first} {last}" if any(k in name for k in ("full", "user", "display")) else f"{rng.choice(_WORDS).title()} {i}"
    if "phone" in name or "mobile" in name:
        return f"+33 6 {rng.randint(10, 99)} {rng.randint(10, 99)} {rng.randint(10, 99)} {rng.randint(10, 99)}"
    if any(k in name for k in ("password", "hash", "token", "secret", "key")):
        return f"test-{rng.getrandbits(64):016x}"
    if any(k in name for k in ("url", "picture", "avatar", "image", "photo")):
        return f"https://picsum.photos/seed/evariste{i}/200"
    if "code" in name:
        return f"{rng.randint(0, 999999):06d}"
    if "currency" in name:
        return "EUR"
    if "status" in name or "state" in name:
        return rng.choice(["active", "pending", "done"])
    if name == "role" or name.endswith("_role"):
        return rng.choice(["parent", "parent", "lawyer"])
    if "city" in name:
        return rng.choice(_CITIES)
    if "address" in name:
        return f"{rng.randint(1, 120)} rue {rng.choice(_LAST)}, {rng.choice(_CITIES)}"
    if any(k in name for k in ("title", "subject", "label")):
        return f"{rng.choice(_WORDS).title()} {rng.choice(_WORDS)}"
    if any(k in name for k in ("content", "description", "body", "bio", "note", "message", "text")):
        return " ".join(rng.choice(_WORDS) for _ in range(8)).capitalize() + "."
    if "type" in name or "kind" in name or "channel" in name or "plan" in name:
        return rng.choice(["standard", "basic", "premium"])
    return f"{name}-{i}"


def build_sqlite(graph: Graph, path: Path, *, rows: int = _ROWS, seed: int = 7) -> Dict[str, Any]:
    """Create (or replace) ``path`` with the schema and filler rows.

    Returns ``{"tables": [{name, columns, rows, sample}], "built_at"}``."""
    schema = schema_from_graph(graph)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".building")
    if tmp.exists():
        tmp.unlink()
    rng = random.Random(seed)
    ids: Dict[str, List[int]] = {}
    summary: List[Dict[str, Any]] = []
    conn = sqlite3.connect(tmp)
    try:
        for t in schema:
            cols = t["columns"]
            pk_cols = [c["column"] for c in cols if c["pk"]]
            defs = []
            for c in cols:
                d = f'"{c["column"]}" {_sql_type(c)}'
                if c["pk"] and len(pk_cols) == 1:
                    d += " PRIMARY KEY"
                elif c["unique"]:
                    d += " UNIQUE"
                if c["fk"] and c["fk"] in ids:
                    d += f' REFERENCES "{c["fk"]}"'
                defs.append(d)
            if len(pk_cols) > 1:
                pk_list = ", ".join(f'"{n}"' for n in pk_cols)
                defs.append(f"PRIMARY KEY ({pk_list})")
            conn.execute(f'CREATE TABLE "{t["table"]}" ({", ".join(defs)})')
            names = [c["column"] for c in cols]
            pk = next((c for c in cols if c["pk"]), None)
            count = min([rows] + [len(ids.get(c["fk"]) or [])
                                  for c in cols if c["fk"] and c["unique"] and ids.get(c["fk"])])
            made: List[int] = []
            for i in range(count):
                values: List[Any] = []
                for c in cols:
                    if c["pk"]:
                        values.append(i + 1 if _sql_type(c) == "INTEGER" else f"{t['table']}-{i + 1}")
                    else:
                        values.append(_value(c, i, rng, ids))
                conn.execute(
                    f'INSERT INTO "{t["table"]}" ({", ".join(f"{chr(34)}{n}{chr(34)}" for n in names)}) '
                    f'VALUES ({", ".join("?" for _ in names)})', values)
                made.append(i + 1)
            ids[t["table"]] = made
            sample = conn.execute(f'SELECT * FROM "{t["table"]}" LIMIT {_SAMPLE}').fetchall()
            summary.append({
                "name": t["table"], "model": t["model"], "columns": names, "rows": count,
                "sample": [dict(zip(names, (v if not isinstance(v, bytes) else "<bytes>" for v in r)))
                           for r in sample],
            })
        conn.commit()
    finally:
        conn.close()
    tmp.replace(path)
    return {"tables": summary, "built_at": int(time.time())}


def database_url(graph: Graph, path: Path) -> str:
    """SQLAlchemy URL for ``path``, async driver when the app is async."""
    asynchronous = any("create_async_engine" in text or "AsyncSession" in text
                       for text in graph.sources.values())
    return f"sqlite+aiosqlite:///{path}" if asynchronous else f"sqlite:///{path}"


def preview_env(url: str) -> Dict[str, str]:
    """The names apps commonly read their database from, all one URL."""
    return {
        "DATABASE_URL": url,
        "SQLALCHEMY_DATABASE_URI": url,
        "DB_URL": url,
        "EVARISTE_TEST_DB": "1",
    }
