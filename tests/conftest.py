"""Dialect-parity harness.

By default the suite runs against SQLite. Setting ``EVARISTE_TEST_POSTGRES_URL``
runs the same tests against Postgres: every ``Store(...)`` connects to that URL,
Alembic migrates it once, and data tables are truncated around each test.
``alembic_version`` is kept so the next ``Store`` does not re-run migrations.

Tests marked ``sqlite_only`` are skipped on the Postgres run.

    pytest -q
    EVARISTE_TEST_POSTGRES_URL=postgresql://postgres:evariste@localhost:55432/evariste_test pytest -q
"""

from __future__ import annotations

import os
from typing import Iterator

import pytest

_PG_URL = os.getenv("EVARISTE_TEST_POSTGRES_URL")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "sqlite_only: test uses SQLite-specific syntax; skipped on Postgres parity runs.",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if not _PG_URL:
        return
    skip = pytest.mark.skip(reason="dialect-pinned test; not valid on Postgres")
    for item in items:
        if "sqlite_only" in item.keywords:
            item.add_marker(skip)


def _truncate_data_tables(url: str) -> None:
    import psycopg

    with psycopg.connect(url, autocommit=True) as c, c.cursor() as cur:
        cur.execute(
            "SELECT tablename FROM pg_catalog.pg_tables "
            "WHERE schemaname='public' AND tablename <> 'alembic_version'"
        )
        tables = [r[0] for r in cur.fetchall()]
        if tables:
            quoted = ", ".join(f'"{t}"' for t in tables)
            cur.execute(f"TRUNCATE {quoted} RESTART IDENTITY CASCADE")


@pytest.fixture
def bind_graph():
    """Make ``current_graph()`` return a given graph for the rest of the test."""
    from evariste.graph.model import reset_active_graph, set_active_graph

    tokens = []
    yield lambda graph: tokens.append(set_active_graph(graph))
    for token in reversed(tokens):
        reset_active_graph(token)


@pytest.fixture(autouse=True)
def _plan_room(monkeypatch: pytest.MonkeyPatch) -> None:
    """Free allows one project with three repos. Tests that are not about
    plans create more, so the caps are lifted here; ``test_billing_plans``
    removes these two variables to test the real numbers."""
    monkeypatch.setenv("EVARISTE_FREE_PROJECTS", "10000")
    monkeypatch.setenv("EVARISTE_FREE_REPOS", "10000")


@pytest.fixture(autouse=True)
def _pg_isolation(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    if not _PG_URL:
        yield
        return

    from evariste.repositories import Store

    orig_init = Store.__init__

    def _init_pg(self, db_path=None, *, db=None):  # noqa: ANN001
        orig_init(self, _PG_URL, db=db)

    _truncate_data_tables(_PG_URL)
    monkeypatch.setattr(Store, "__init__", _init_pg)
    try:
        yield
    finally:
        _truncate_data_tables(_PG_URL)
