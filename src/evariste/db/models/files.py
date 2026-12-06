"""Files joined to chat turns from the user's computer, kept in the database."""
from __future__ import annotations

from typing import Optional

from sqlalchemy import ForeignKey, Integer, LargeBinary, String
from sqlalchemy.orm import Mapped, mapped_column

from evariste.db.base import Base, created_at, prefixed_id, timestamp


class ChatFile(Base):
    """One uploaded file, deduplicated by sha256."""

    __tablename__ = "chat_files"

    id: Mapped[str] = mapped_column(String(32), primary_key=True,
                                    default=lambda: prefixed_id("file"))
    project_id: Mapped[Optional[str]] = mapped_column(
        ForeignKey("projects.id", ondelete="SET NULL"), index=True)
    name: Mapped[str] = mapped_column(String(300))
    kind: Mapped[str] = mapped_column(String(16))
    mime: Mapped[str] = mapped_column(String(100))
    size: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64), unique=True)
    data: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[int] = created_at()
    last_used_at: Mapped[Optional[int]] = timestamp()
