"""A database made by the pre-Alembic store opens without recreating its tables."""

from __future__ import annotations

import sqlite3

import pytest

from evariste.db.session import Database
from evariste.repositories import Store


def _legacy_db(path, version: int) -> None:
    """The schema the old store left at ``version`` 22: revision 0001's
    tables, its own ledger, and no ``savings_log.detail`` yet."""
    Database(path, migrate=False).upgrade("0001")
    c = sqlite3.connect(path)
    c.execute("DROP TABLE alembic_version")
    c.execute("ALTER TABLE savings_log DROP COLUMN detail")
    c.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY, applied_at INTEGER)")
    c.executemany("INSERT INTO schema_version VALUES (?, 0)", [(v,) for v in range(1, version + 1)])
    c.execute("INSERT INTO tenants (id, email, plan, sub_status, created_at) "
              "VALUES ('tnt_1', 'a@b.c', 'free', 'trialing', 0)")
    c.commit()
    c.close()


def test_legacy_database_is_stamped_then_upgraded(tmp_path) -> None:
    path = tmp_path / "legacy.db"
    _legacy_db(path, 22)
    store = Store(db_path=path)
    assert store.tenants.get("tnt_1") is not None
    c = sqlite3.connect(path)
    assert c.execute("SELECT version_num FROM alembic_version").fetchone()[0] != "0001"
    assert "detail" in {r[1] for r in c.execute("PRAGMA table_info(savings_log)")}
    assert c.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == 23
    Store(db_path=path)


def test_legacy_21_gets_llm_usage_then_upgrades(tmp_path) -> None:
    path = tmp_path / "legacy21.db"
    _legacy_db(path, 21)
    c = sqlite3.connect(path)
    c.execute("DROP TABLE llm_usage")
    c.commit()
    c.close()
    store = Store(db_path=path)
    assert store.tenants.get("tnt_1") is not None
    c = sqlite3.connect(path)
    assert "llm_usage" in {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert c.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == 23
    Store(db_path=path)


def test_older_legacy_database_is_refused(tmp_path) -> None:
    path = tmp_path / "old.db"
    _legacy_db(path, 14)
    with pytest.raises(RuntimeError, match="legacy schema version 14"):
        Store(db_path=path)


def test_ledger_rows_from_before_the_detail_column_still_list() -> None:
    from evariste.schemas.project import SavingsLogRow

    row = SavingsLogRow(id="s1", created_at=1, detail=None)
    assert row.detail == {}
