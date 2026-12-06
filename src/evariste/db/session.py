"""Engine, session factory and schema creation for the workspace database."""
from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Iterator, Optional, Union

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

DEFAULT_DB_PATH = Path.home() / ".evariste" / "workspace.db"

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
            self.engine = create_engine(self.url, pool_pre_ping=True,
                                        connect_args={"prepare_threshold": None})
        else:
            extra = {"poolclass": StaticPool} if self.url == "sqlite:///:memory:" else {}
            self.engine = create_engine(self.url, pool_pre_ping=True,
                                        connect_args={"check_same_thread": False}, **extra)
            _sqlite_pragmas(self.engine)
        self._sessions = sessionmaker(self.engine, expire_on_commit=False)
        self._tx_session: ContextVar[Optional[Session]] = ContextVar(
            f"evariste_tx_{id(self)}", default=None,
        )
        if migrate:
            self.upgrade()

    @contextmanager
    def transaction(self) -> Iterator[Session]:
        """Atomic Unit of Work spanning multiple repository calls."""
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
        """Unit of work: joins an active ``transaction()`` if present, otherwise commits on success."""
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

    def upgrade(self) -> None:
        """Create all workspace tables on this engine if they do not exist."""
        import evariste.db.models  # noqa: F401
        from evariste.db.base import Base

        Base.metadata.create_all(self.engine)

    def close(self) -> None:
        self.engine.dispose()
