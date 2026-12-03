"""What every repository shares: the database handle and a portable upsert."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence, Type

from sqlalchemy.orm import Session

from evariste.db.base import Base
from evariste.db.session import Database


class Repository:
    def __init__(self, db: Database) -> None:
        self.db = db


def upsert(session: Session, model: Type[Base], rows: List[Dict[str, Any]], *,
           keys: Sequence[str], update: Iterable[str] = (),
           add: Iterable[str] = ()) -> None:
    """``INSERT … ON CONFLICT (keys) DO UPDATE``: columns in ``update`` take the new
    value, columns in ``add`` are incremented by it. Runs as executemany, so the
    batch size is not bounded by SQLite's parameter limit."""
    if not rows:
        return
    if session.get_bind().dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    else:
        from sqlalchemy.dialects.sqlite import insert
    stmt = insert(model)
    table = model.__table__
    set_ = {col: stmt.excluded[col] for col in update}
    set_.update({col: table.c[col] + stmt.excluded[col] for col in add})
    session.execute(stmt.on_conflict_do_update(index_elements=list(keys), set_=set_), rows)
