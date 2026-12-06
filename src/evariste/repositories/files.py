"""Chat files: uploaded bytes, deduplicated by sha256, under a storage quota."""
from __future__ import annotations

import hashlib
from typing import Dict, Iterable, Optional, Tuple

from sqlalchemy import delete, func, select

from evariste.db.base import now
from evariste.db.models.files import ChatFile
from evariste.repositories.base import Repository


class ChatFileRepository(Repository):

    def put(self, *, project_id: Optional[str], name: str, kind: str,
            mime: str, data: bytes, quota: int) -> ChatFile:
        """Store ``data``, or return the row that already holds these bytes."""
        digest = hashlib.sha256(data).hexdigest()
        with self.db.session() as s:
            row = s.execute(select(ChatFile).where(ChatFile.sha256 == digest)).scalar_one_or_none()
            if row is not None:
                row.last_used_at = now()
                return row
            used = int(s.scalar(select(func.coalesce(func.sum(ChatFile.size), 0))) or 0)
            if used + len(data) > quota:
                oldest = s.execute(
                    select(ChatFile.id, ChatFile.size).order_by(
                        func.coalesce(ChatFile.last_used_at, ChatFile.created_at), ChatFile.created_at)
                ).all()
                for file_id, size in oldest:
                    if used + len(data) <= quota:
                        break
                    s.execute(delete(ChatFile).where(ChatFile.id == file_id))
                    used -= int(size)
            row = ChatFile(project_id=project_id, name=name, kind=kind,
                           mime=mime, size=len(data), sha256=digest, data=data)
            s.add(row)
            s.flush()
            return row

    def take(self, ids: Iterable[str]) -> Dict[str, ChatFile]:
        """The workspace files among ``ids``, marked as used now."""
        wanted = list(dict.fromkeys(ids))
        if not wanted:
            return {}
        with self.db.session() as s:
            rows = s.execute(select(ChatFile).where(ChatFile.id.in_(wanted))).scalars().all()
            stamp = now()
            for row in rows:
                row.last_used_at = stamp
            return {row.id: row for row in rows}

    def usage(self) -> Tuple[int, int]:
        """(file count, bytes) stored in the workspace."""
        with self.db.session() as s:
            count, size = s.execute(
                select(func.count(ChatFile.id), func.coalesce(func.sum(ChatFile.size), 0))).one()
        return int(count), int(size)

    def delete(self, file_id: str) -> bool:
        with self.db.session() as s:
            res = s.execute(delete(ChatFile).where(ChatFile.id == file_id))
            return bool(res.rowcount)
