"""Files joined to chat turns from the user's computer, kept in the database."""
from __future__ import annotations

from typing import Optional

from sqlalchemy import ForeignKey, Integer, LargeBinary, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from evariste.db.base import Base, created_at, prefixed_id, timestamp


class ChatFile(Base):
    """One uploaded file. The same bytes twice in an account are one row."""

    __tablename__ = "chat_files"
    __table_args__ = (UniqueConstraint("tenant_id", "sha256"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True,
                                    default=lambda: prefixed_id("file"))
    tenant_id: Mapped[str] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"), index=True)
    project_id: Mapped[Optional[str]] = mapped_column(
        ForeignKey("projects.id", ondelete="SET NULL"), index=True)
    name: Mapped[str] = mapped_column(String(300))
    # text | image | pdf, sniffed from the bytes, not the browser's guess.
    kind: Mapped[str] = mapped_column(String(16))
    mime: Mapped[str] = mapped_column(String(100))
    size: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64))
    data: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[int] = created_at()
    last_used_at: Mapped[Optional[int]] = timestamp()
