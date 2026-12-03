"""Engine, session factory and schema migration for one database URL.

``Database("~/.evariste/server/tenants.db")`` opens SQLite;
``Database("postgresql://…")`` opens Postgres through psycopg 3. Either way
the schema is brought to the latest Alembic revision on open.
"""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Iterator, Optional, Union

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

DEFAULT_DB_PATH = Path.home() / ".evariste" / "server" / "tenants.db"
MIGRATIONS_DIR = Path(__file__).with_name("migrations")

_POSTGRES_SCHEMES = ("postgres://", "postgresql://", "postgres+psycopg://",
                     "postgresql+psycopg://")


def is_postgres_url(target: Union[str, os.PathLike, None]) -> bool:
    return target is not None and str(target).lower().startswith(_POSTGRES_SCHEMES)


def sqlalchemy_url(target: Union[str, os.PathLike]) -> str:
    """Filesystem path → ``sqlite:///path``; any Postgres spelling → ``postgresql+psycopg://``."""
    raw = str(target)
    if not is_postgres_url(raw):
        if raw.startswith("sqlite:"):
            return raw
        path = Path(raw).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{path}"
    rest = raw.split("://", 1)[1]
    return f"postgresql+psycopg://{rest}"


def _sqlite_pragmas(engine: Engine) -> None:
    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_conn, _record):  # noqa: ANN001
        cur = dbapi_conn.cursor()
        for pragma in ("journal_mode=WAL", "synchronous=NORMAL",
                       "foreign_keys=ON", "busy_timeout=5000"):
            cur.execute(f"PRAGMA {pragma}")
        cur.close()


class Database:
    """One engine + one session factory. Repositories borrow sessions from here."""

    def __init__(self, target: Union[str, os.PathLike] = DEFAULT_DB_PATH, *,
                 migrate: bool = True) -> None:
        self.url = sqlalchemy_url(target)
        self.is_postgres = self.url.startswith("postgresql")
        if self.is_postgres:
            # Fly Postgres pools in transaction mode; server-side prepared
            # statements break across pooled connections.
            self.engine = create_engine(self.url, pool_pre_ping=True,
                                        connect_args={"prepare_threshold": None})
        else:
            self.engine = create_engine(self.url, pool_pre_ping=True,
                                        connect_args={"check_same_thread": False})
            _sqlite_pragmas(self.engine)
        self._sessions = sessionmaker(self.engine, expire_on_commit=False)
        # Active Unit-of-Work session scoped to the current thread / asyncio task.
        self._tx_session: ContextVar[Optional[Session]] = ContextVar(
            f"evariste_tx_{id(self)}", default=None,
        )
        if migrate:
            self.upgrade()

    @contextmanager
    def transaction(self) -> Iterator[Session]:
        """Atomic Unit of Work spanning multiple repository calls.

        Any nested ``self.session()`` inside this block reuses the same
        SQLAlchemy session and flushes without committing; the outer block
        commits once on success or rolls back every write on error.
        Nested ``transaction()`` calls use a SAVEPOINT.
        """
        existing = self._tx_session.get()
        if existing is not None:
            with existing.begin_nested():
                yield existing
            return
        session = self._sessions()
        token = self._tx_session.set(session)
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            self._tx_session.reset(token)
            session.close()

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Unit of work: joins an active ``transaction()`` if present, otherwise
        opens a short session that commits on success and rolls back on error."""
        active = self._tx_session.get()
        if active is not None:
            yield active
            active.flush()
            return
        session = self._sessions()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def upgrade(self, revision: str = "head") -> None:
        """Run Alembic migrations on this engine."""
        from alembic import command
        from alembic.config import Config

        config = Config()
        config.set_main_option("script_location", str(MIGRATIONS_DIR))
        config.set_main_option("sqlalchemy.url", self.url.replace("%", "%%"))
        with self.engine.begin() as connection:
            config.attributes["connection"] = connection
            if _adopt_legacy_schema(connection):
                command.stamp(config, LEGACY_BASELINE)
            command.upgrade(config, revision)

    def close(self) -> None:
        self.engine.dispose()


# Before Alembic, the store numbered its own migrations in ``schema_version``.
# Its last one, 23, is the schema Alembic revision 0001 creates.
LEGACY_BASELINE = "0001"
_LEGACY_FINAL = 23
_LEGACY_OLDEST_ADOPTED = 21

# Legacy 22, as revision 0001 creates it (0002 alters this table, so the
# names and types must match).
_LLM_USAGE_DDL = (
    "CREATE TABLE llm_usage ("
    " id VARCHAR(32) NOT NULL, tenant_id VARCHAR(32) NOT NULL, project_id VARCHAR(32),"
    " provider VARCHAR(32) NOT NULL, model VARCHAR(120) NOT NULL,"
    " input_tokens BIGINT NOT NULL, output_tokens BIGINT NOT NULL,"
    " cost_usd FLOAT NOT NULL, billed_usd FLOAT NOT NULL, created_at BIGINT NOT NULL,"
    " CONSTRAINT pk_llm_usage PRIMARY KEY (id))",
    "CREATE INDEX ix_llm_usage_tenant ON llm_usage (tenant_id, created_at)",
)


def _adopt_legacy_schema(connection) -> bool:  # noqa: ANN001
    """True when ``connection`` holds a pre-Alembic database, now brought to
    legacy version 23, so it can be stamped at revision 0001 instead of
    having 0001 create tables that already exist."""
    from sqlalchemy import inspect, text

    tables = set(inspect(connection).get_table_names())
    if "alembic_version" in tables or "schema_version" not in tables:
        return False
    version = connection.execute(text("SELECT MAX(version) FROM schema_version")).scalar() or 0
    if version < _LEGACY_OLDEST_ADOPTED:
        raise RuntimeError(
            f"This database is at legacy schema version {version}; run the previous "
            f"release once to reach {_LEGACY_OLDEST_ADOPTED} before upgrading.")
    if "llm_usage" not in tables:
        for ddl in _LLM_USAGE_DDL:
            connection.execute(text(ddl))
    columns = {c["name"] for c in inspect(connection).get_columns("savings_log")}
    if "detail" not in columns:
        connection.execute(text("ALTER TABLE savings_log ADD COLUMN detail TEXT"))
    if version < _LEGACY_FINAL:
        connection.execute(text("INSERT INTO schema_version (version, applied_at) VALUES (:v, :t)"),
                           {"v": _LEGACY_FINAL, "t": int(time.time())})
    return True
