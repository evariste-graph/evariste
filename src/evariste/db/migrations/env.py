"""Alembic environment.

``Database.upgrade()`` passes its open connection in ``config.attributes``;
the ``alembic`` CLI (``alembic -c alembic.ini …``) uses ``sqlalchemy.url``
or ``EVARISTE_DB_URL`` instead.
"""
from __future__ import annotations

import os

from alembic import context
from sqlalchemy import create_engine

import evariste.db.models  # noqa: F401  (registers every table)
from evariste.db.base import Base
from evariste.db.session import DEFAULT_DB_PATH, sqlalchemy_url

config = context.config
target_metadata = Base.metadata


def _configure(connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        render_as_batch=connection.dialect.name == "sqlite",
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run() -> None:
    connection = config.attributes.get("connection")
    if connection is not None:
        _configure(connection)
        return
    url = (os.environ.get("EVARISTE_DB_URL") or config.get_main_option("sqlalchemy.url")
           or str(DEFAULT_DB_PATH))
    engine = create_engine(sqlalchemy_url(url))
    with engine.begin() as conn:
        _configure(conn)


if context.is_offline_mode():
    context.configure(url=sqlalchemy_url(config.get_main_option("sqlalchemy.url") or
                                         str(DEFAULT_DB_PATH)),
                      target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    run()
