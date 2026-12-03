"""Declarative base, id factories and column helpers shared by every table."""
from __future__ import annotations

import secrets
import time

from sqlalchemy import BigInteger, Float, MetaData, Numeric
from sqlalchemy.orm import DeclarativeBase, mapped_column

# Exact fixed-point USD storage on PostgreSQL; keeps SQLite FLOAT to avoid
# destructive table drop/recreate (ON DELETE CASCADE) under PRAGMA foreign_keys=ON.
USD_TYPE = Numeric(12, 6, asdecimal=False).with_variant(Float(), "sqlite")

NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def now() -> int:
    """Epoch seconds; every timestamp column stores this."""
    return int(time.time())


def prefixed_id(prefix: str) -> str:
    """Opaque public id such as ``tnt_<16 hex>`` (64 bits)."""
    return f"{prefix}_{secrets.token_hex(8)}"


def created_at():
    return mapped_column(BigInteger, nullable=False, default=now)


def timestamp(nullable: bool = True):
    return mapped_column(BigInteger, nullable=nullable)
