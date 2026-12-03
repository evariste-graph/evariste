"""A project's named databases and the guarded writes waiting on a person."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy import select

from evariste.db.base import now, prefixed_id
from evariste.db.models import ProjectDatabase, ProjectDbApproval
from evariste.repositories.base import Repository

_DB_FIELDS = ("name", "engine", "kind", "policy", "url_sealed", "bindings", "notes")


def _db_dict(row: ProjectDatabase) -> Dict[str, Any]:
    return {"id": row.id, "name": row.name, "engine": row.engine, "kind": row.kind,
            "policy": row.policy, "url_sealed": row.url_sealed,
            "bindings": list(row.bindings or []), "notes": row.notes or "",
            "created_at": row.created_at, "updated_at": row.updated_at}


def _approval_dict(row: ProjectDbApproval) -> Dict[str, Any]:
    return {"id": row.id, "database_id": row.database_id, "action": row.action,
            "payload": dict(row.payload or {}), "reason": row.reason or "", "status": row.status,
            "result": row.result, "requested_by": row.requested_by, "decided_by": row.decided_by,
            "created_at": row.created_at, "decided_at": row.decided_at}


class DatabaseRepository(Repository):

    def list(self, tenant_id: str, project_id: str) -> List[Dict[str, Any]]:
        with self.db.session() as s:
            rows = s.scalars(select(ProjectDatabase).where(
                ProjectDatabase.tenant_id == tenant_id, ProjectDatabase.project_id == project_id,
            ).order_by(ProjectDatabase.created_at)).all()
            return [_db_dict(r) for r in rows]

    def get(self, tenant_id: str, project_id: str, ref: str) -> Optional[Dict[str, Any]]:
        """By id or by name."""
        for row in self.list(tenant_id, project_id):
            if ref in (row["id"], row["name"]):
                return row
        return None

    def put(self, tenant_id: str, project_id: str, database_id: Optional[str] = None,
            **fields: Any) -> Dict[str, Any]:
        """Create, or change only the fields passed."""
        with self.db.session() as s:
            row = s.get(ProjectDatabase, database_id) if database_id else None
            if row is not None and (row.tenant_id, row.project_id) != (tenant_id, project_id):
                row = None
            if row is None:
                row = ProjectDatabase(id=database_id or prefixed_id("pdb"), tenant_id=tenant_id,
                                      project_id=project_id, created_at=now())
                s.add(row)
            for key in _DB_FIELDS:
                if fields.get(key) is not None:
                    setattr(row, key, fields[key])
            row.updated_at = now()
            s.flush()
            return _db_dict(row)

    def delete(self, tenant_id: str, project_id: str, database_id: str) -> bool:
        with self.db.session() as s:
            row = s.get(ProjectDatabase, database_id)
            if row is None or (row.tenant_id, row.project_id) != (tenant_id, project_id):
                return False
            s.delete(row)
            return True


class DbApprovalRepository(Repository):

    def create(self, tenant_id: str, project_id: str, *, database_id: str, action: str,
               payload: Dict[str, Any], reason: str = "",
               requested_by: Optional[str] = None) -> Dict[str, Any]:
        with self.db.session() as s:
            row = ProjectDbApproval(id=prefixed_id("dba"), tenant_id=tenant_id, project_id=project_id,
                                    database_id=database_id, action=action, payload=payload,
                                    reason=reason, status="pending", requested_by=requested_by,
                                    created_at=now())
            s.add(row)
            s.flush()
            return _approval_dict(row)

    def get(self, tenant_id: str, project_id: str, approval_id: str) -> Optional[Dict[str, Any]]:
        with self.db.session() as s:
            row = s.get(ProjectDbApproval, approval_id)
            if row is None or (row.tenant_id, row.project_id) != (tenant_id, project_id):
                return None
            return _approval_dict(row)

    def list(self, tenant_id: str, project_id: str, limit: int = 30) -> List[Dict[str, Any]]:
        with self.db.session() as s:
            rows = s.scalars(select(ProjectDbApproval).where(
                ProjectDbApproval.tenant_id == tenant_id, ProjectDbApproval.project_id == project_id,
            ).order_by(ProjectDbApproval.created_at.desc()).limit(limit)).all()
            return [_approval_dict(r) for r in rows]

    def decide(self, tenant_id: str, project_id: str, approval_id: str, *, status: str,
               decided_by: Optional[str] = None, result: Optional[Dict[str, Any]] = None,
               only_from: str = "pending") -> Optional[Dict[str, Any]]:
        """Move an approval on; None when it is not in ``only_from`` (a double click)."""
        with self.db.session() as s:
            row = s.get(ProjectDbApproval, approval_id)
            if row is None or (row.tenant_id, row.project_id) != (tenant_id, project_id):
                return None
            if row.status != only_from:
                return None
            row.status = status
            if decided_by is not None:
                row.decided_by = decided_by
            if result is not None:
                row.result = result
            row.decided_at = now()
            s.flush()
            return _approval_dict(row)
