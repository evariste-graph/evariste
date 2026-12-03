"""Who may do what on a project.

The account (tenant) is the team account. Its owners (admins) and API keys
(``user_id`` None) hold every right. Anyone else is a ``member`` who reaches
only the projects they were invited to, with that project's role, its
push-to-default right and its branch patterns.
"""
from __future__ import annotations

import fnmatch
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from evariste.repositories import Store
from evariste.services.errors import Conflict, Forbidden, NotFound, PaymentRequired

LEVELS = ("none", "read", "write", "owner")


@dataclass
class Access:
    level: str = "none"
    can_push_main: bool = False
    branches: List[str] = field(default_factory=list)

    def allows(self, need: str) -> bool:
        return LEVELS.index(self.level) >= LEVELS.index(need)

    def branch_ok(self, branch: Optional[str]) -> bool:
        if self.level == "owner" or not branch:
            return True
        return any(fnmatch.fnmatchcase(branch, p) for p in self.branches)


FULL = Access(level="owner", can_push_main=True, branches=["*"])


def split_patterns(raw: str) -> List[str]:
    return [p.strip() for p in (raw or "").split(",") if p.strip()]


def is_owner_user(store: Store, tenant_id: str, user_id: Optional[str]) -> bool:
    if user_id is None:
        return True
    user = store.users.get(user_id)
    return user is not None and user.tenant_id == tenant_id and (user.role or "owner") == "owner"


def project_access(store: Store, tenant_id: str, user_id: Optional[str], project_id: str) -> Access:
    if is_owner_user(store, tenant_id, user_id):
        return FULL
    for row in store.members.for_user(tenant_id, user_id or ""):
        if row.project_id == project_id:
            return Access(level="write" if row.role == "write" else "read",
                          can_push_main=bool(row.can_push_main) and row.role == "write",
                          branches=split_patterns(row.branches))
    return Access()


def visible_project_ids(store: Store, tenant_id: str, user_id: Optional[str]) -> Optional[set]:
    """Projects a member may see; None means every project (admins, keys)."""
    if is_owner_user(store, tenant_id, user_id):
        return None
    return {row.project_id for row in store.members.for_user(tenant_id, user_id or "")}


def require_project_access(store: Store, tenant_id: str, user_id: Optional[str],
                           project_id: str, need: str = "read") -> Access:
    access = project_access(store, tenant_id, user_id, project_id)
    if access.level == "none":
        raise NotFound("project not found")
    if not access.allows(need):
        raise Forbidden(f"You have {access.level} access to this project; this needs {need}.")
    return access


def require_branch(access: Access, branch: Optional[str], *, default_branch: Optional[str] = None,
                   pushing: bool = False) -> None:
    """Refuse work on a branch the member may not use, and a push onto the
    default branch without ``can_push_main``."""
    if access.level == "owner":
        return
    if pushing and branch and default_branch and branch == default_branch and not access.can_push_main:
        raise Forbidden(f"You may not push to {default_branch} on this project.")
    if branch and branch != default_branch and not access.branch_ok(branch):
        allowed = ", ".join(access.branches) or "none"
        raise Forbidden(f"You may not work on {branch} (allowed: {allowed}).")


def require_owner(store: Store, tenant_id: str, user_id: Optional[str]) -> None:
    if not is_owner_user(store, tenant_id, user_id):
        raise Forbidden("Only the account admin manages people and project access.")


@dataclass
class InviteResult:
    email: str
    projects: List[str]
    emailed: bool
    note: str


def invite(store: Store, tenant_id: str, inviter_id: Optional[str], email: str,
           project_ids: Sequence[str], *, role: str, can_push_main: bool,
           branches: Sequence[str]) -> InviteResult:
    """Give ``email`` these projects of the account and, when they have no
    sign-in yet, email them a link to join. Someone already in the account
    just gains the projects."""
    email = email.strip().lower()
    names = {p["id"]: p["name"] for p in store.projects.list(tenant_id)}
    missing = [p for p in project_ids if p not in names]
    if missing or not project_ids:
        raise NotFound("project not found")
    existing = store.users.find_by_email(email)
    if existing is not None and existing.tenant_id != tenant_id:
        raise Conflict("That email already has its own Évariste account. Invite another "
                       "address of theirs, or ask them to delete that account first.")
    if existing is not None and (existing.role or "owner") == "owner":
        raise Conflict("That person is an admin of this account and already reaches every project.")
    _require_seat(store, tenant_id, email)
    push = can_push_main and role == "write"
    for pid in project_ids:
        store.members.put(tenant_id, pid, email, role=role, can_push_main=push,
                          branches=",".join(branches) or "*",
                          user_id=existing.id if existing is not None else None)
    if existing is not None:
        emailed, note = False, "added; they see the project the next time they open Évariste"
    else:
        emailed, note = _send_invite(store, tenant_id, inviter_id, email)
    store.audit.record(tenant_id=tenant_id, user_id=inviter_id, event="project.invite",
                       metadata={"email": email, "projects": list(project_ids), "role": role,
                                 "can_push_main": push, "emailed": emailed})
    return InviteResult(email=email, projects=[names[p] for p in project_ids],
                        emailed=emailed, note=note)


def resend_invite(store: Store, tenant_id: str, email: str) -> InviteResult:
    """Email a pending invite again."""
    email = email.strip().lower()
    rows = [r for r in store.members.for_tenant(tenant_id) if r.email == email]
    if not rows:
        raise NotFound("no invite for that email")
    if any(r.user_id for r in rows):
        return InviteResult(email=email, projects=[], emailed=False, note="they have already joined")
    emailed, note = _send_invite(store, tenant_id, None, email)
    return InviteResult(email=email, projects=[], emailed=emailed, note=note)


def _send_invite(store: Store, tenant_id: str, inviter_id: Optional[str],
                 email: str) -> Tuple[bool, str]:
    del store, tenant_id, inviter_id, email
    return False, "Invite recorded locally."


def _require_seat(store: Store, tenant_id: str, email: str) -> None:
    del store, tenant_id, email


def _grant(row: Any, project_name: str) -> Dict[str, Any]:
    return {"member_id": row.id, "project_id": row.project_id, "project_name": project_name,
            "role": "write" if row.role == "write" else "read",
            "can_push_main": bool(row.can_push_main), "branches": split_patterns(row.branches)}


def people_in_account(store: Store, tenant_id: str) -> List[Dict[str, Any]]:
    """Everyone in the team account: the admins, then each member with the
    projects they reach and what they may do on each."""
    users = {u.id: u for u in store.users.list(tenant_id)}
    by_email = {u.email: u for u in users.values()}
    names = {p["id"]: p["name"] for p in store.projects.list(tenant_id)}
    rows: Dict[str, Dict[str, Any]] = {}
    for user in users.values():
        admin = (user.role or "owner") == "owner"
        rows[user.email] = {"email": user.email, "user_id": user.id, "name": user.display_name,
                            "joined": True, "admin": admin, "projects": []}
    for m in store.members.for_tenant(tenant_id):
        user = users.get(m.user_id or "") or by_email.get(m.email)
        row = rows.setdefault(m.email, {"email": m.email, "user_id": getattr(user, "id", None),
                                        "name": getattr(user, "display_name", None),
                                        "joined": user is not None, "admin": False,
                                        "projects": []})
        if m.project_id in names:
            row["projects"].append(_grant(m, names[m.project_id]))
    for row in rows.values():
        row["projects"].sort(key=lambda g: g["project_name"].lower())
    return sorted(rows.values(), key=lambda r: (not r["admin"], not r["joined"], r["email"]))


def people_on_project(store: Store, tenant_id: str, project_id: str,
                      presence: Sequence[Dict[str, Any]] = ()) -> List[Dict[str, Any]]:
    """Everyone who can reach the project, what they may do, and whether they
    are working on it now (an editor linked, or a chat turn in the last hour)."""
    import time

    users = {u.id: u for u in store.users.list(tenant_id)}
    rows: Dict[str, Dict[str, Any]] = {}
    for user in users.values():
        if (user.role or "owner") == "owner":
            rows[user.email] = _person(user.email, user, "owner", True, ["*"])
    for m in store.members.for_project(tenant_id, project_id):
        user = users.get(m.user_id or "")
        role = "write" if m.role == "write" else "read"
        row = rows.setdefault(m.email, _person(m.email, user, role, bool(m.can_push_main),
                                               split_patterns(m.branches)))
        row["member_id"] = m.id
    since = int(time.time()) - 3600
    recent: Dict[str, int] = {}
    for entry in store.audit.list(tenant_id, limit=200):
        if entry.event != "project.ask" or not entry.user_id or entry.created_at < since:
            continue
        try:
            meta = json.loads(entry.metadata_json or "{}")
        except ValueError:
            continue
        if isinstance(meta, dict) and meta.get("project_id") == project_id:
            recent.setdefault(entry.user_id, entry.created_at)
    live = list(presence)
    for row in rows.values():
        uid = row.get("user_id")
        row["last_turn_at"] = recent.get(uid) if uid else None
        row["linked"] = [{"repo": p.get("repo"), "branch": p.get("branch"), "since": p.get("since")}
                         for p in live if p.get("who") in (row["email"], row.get("name"))]
        row["working"] = bool(row["last_turn_at"] or row["linked"])
    return sorted(rows.values(), key=lambda r: (not r["working"], LEVELS.index(r["level"]) * -1,
                                                r["email"]))


def _person(email: str, user: Any, level: str, push: bool, branches: List[str]) -> Dict[str, Any]:
    return {"email": email, "user_id": getattr(user, "id", None), "member_id": None,
            "name": getattr(user, "display_name", None), "joined": user is not None,
            "level": level, "can_push_main": push, "branches": list(branches)}
