"""Chat turns as they run, so a reload or another tab picks a turn back up."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy import JSON, BigInteger, ForeignKey, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from evariste.db.base import Base, created_at, now


class ChatTurn(Base):
    """One question and what the turn has streamed so far; the answer once done.

    ``status`` is ``running``, ``done``, ``error`` or ``interrupted`` (the
    server restarted mid-turn). The id is the browser's, sent with the
    question, so the browser knows it before the answer exists.
    """

    __tablename__ = "chat_turns"
    __table_args__ = (Index("ix_chat_turns_chat", "tenant_id", "project_id", "chat_id"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(ForeignKey("tenants.id", ondelete="CASCADE"))
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    chat_id: Mapped[Optional[str]] = mapped_column(String(64))
    question: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(16), default="running")
    trace: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list)
    response: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON)
    error: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[int] = created_at()
    updated_at: Mapped[int] = mapped_column(BigInteger, default=now, onupdate=now)
