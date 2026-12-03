"""Chat turns: started with the question, filled in as the turn streams."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy import select, update

from evariste.db.base import now
from evariste.db.models.chat import ChatTurn
from evariste.repositories.base import Repository


class ChatTurnRepository(Repository):

    def start(self, tenant_id: str, project_id: str, turn_id: str, *,
              chat_id: Optional[str], question: str) -> bool:
        """Record a running turn; False when this id was already used."""
        with self.db.session() as s:
            if s.get(ChatTurn, turn_id) is not None:
                return False
            s.add(ChatTurn(id=turn_id, tenant_id=tenant_id, project_id=project_id,
                           chat_id=chat_id, question=question[:20000], status="running",
                           trace=[]))
        return True

    def get(self, tenant_id: str, project_id: str, turn_id: str) -> Optional[ChatTurn]:
        with self.db.session() as s:
            return s.execute(select(ChatTurn).where(
                ChatTurn.id == turn_id, ChatTurn.tenant_id == tenant_id,
                ChatTurn.project_id == project_id)).scalar_one_or_none()

    def list_for_project(self, tenant_id: str, project_id: str, limit: int = 10) -> List[ChatTurn]:
        with self.db.session() as s:
            return list(s.execute(
                select(ChatTurn)
                .where(ChatTurn.tenant_id == tenant_id, ChatTurn.project_id == project_id)
                .order_by(ChatTurn.updated_at.desc())
                .limit(limit)
            ).scalars().all())

    def save_trace(self, turn_id: str, trace: List[Dict[str, Any]]) -> None:
        self._set(turn_id, trace=trace)

    def finish(self, turn_id: str, trace: List[Dict[str, Any]], response: Dict[str, Any]) -> None:
        self._set(turn_id, status="done", trace=trace, response=response)

    def fail(self, turn_id: str, trace: List[Dict[str, Any]], error: str,
             status: str = "error") -> None:
        self._set(turn_id, status=status, trace=trace, error=error[:4000])

    def _set(self, turn_id: str, **values: Any) -> None:
        with self.db.session() as s:
            s.execute(update(ChatTurn).where(ChatTurn.id == turn_id)
                      .values(updated_at=now(), **values))
