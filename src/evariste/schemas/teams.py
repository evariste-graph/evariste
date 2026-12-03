"""Bodies of the ``/user/people`` and ``/user/projects/{id}/members`` routes."""
from __future__ import annotations

import re
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

GrantRole = Literal["read", "write"]
AccessLevel = Literal["none", "read", "write", "owner"]
_PATTERN = r"^[A-Za-z0-9._/*?\-]{1,200}$"
_EMAIL = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"


def _clean_patterns(value: List[str]) -> List[str]:
    cleaned = [p.strip() for p in value if p.strip()]
    for p in cleaned:
        if not re.fullmatch(_PATTERN, p) or "," in p:
            raise ValueError(f"not a branch pattern: {p!r}")
    return cleaned or ["*"]


class MemberRights(BaseModel):
    """What someone may do on a project. ``branches`` are glob patterns."""

    role: GrantRole = "write"
    can_push_main: bool = False
    branches: List[str] = Field(default_factory=lambda: ["*"], max_length=20)

    @field_validator("branches")
    @classmethod
    def _patterns(cls, value: List[str]) -> List[str]:
        return _clean_patterns(value)

    @model_validator(mode="after")
    def _one_push_right(self) -> "MemberRights":
        """Push to main, and so to any branch; or push only to ``branches``."""
        if self.role == "read":
            self.can_push_main = False
        elif self.can_push_main:
            self.branches = ["*"]
        return self


class ProjectInvite(MemberRights):
    """``POST /user/projects/{id}/members``."""

    email: str = Field(..., min_length=3, max_length=320, pattern=_EMAIL)


class AccountInvite(ProjectInvite):
    """``POST /user/people``: one invite that reaches several projects."""

    project_ids: List[str] = Field(..., min_length=1, max_length=200)


class ResendInvite(BaseModel):
    email: str = Field(..., min_length=3, max_length=320, pattern=_EMAIL)


class InviteSent(BaseModel):
    """What the invite did. ``emailed`` false comes with ``note`` saying why."""

    email: str
    projects: List[str] = Field(default_factory=list)
    emailed: bool = False
    note: str = ""


class LinkedEditor(BaseModel):
    repo: Optional[str] = None
    branch: Optional[str] = None
    since: Optional[int] = None


class ProjectPerson(BaseModel):
    """Someone who can reach the project, what they may do, and whether they
    are working on it now. ``member_id`` is None for account admins."""

    email: str
    user_id: Optional[str] = None
    member_id: Optional[str] = None
    name: Optional[str] = None
    joined: bool = False
    level: AccessLevel
    can_push_main: bool = False
    branches: List[str] = Field(default_factory=list)
    working: bool = False
    last_turn_at: Optional[int] = None
    linked: List[LinkedEditor] = Field(default_factory=list)


class MyAccess(BaseModel):
    level: AccessLevel
    can_push_main: bool = False
    branches: List[str] = Field(default_factory=list)
    manage: bool = False


class ProjectAccessView(BaseModel):
    """``GET /user/projects/{id}/access``: the people on the project and the
    caller's own rights (the UI hides what they cannot do)."""

    me: MyAccess
    people: List[ProjectPerson] = Field(default_factory=list)


class ProjectMemberAdded(BaseModel):
    invite: InviteSent
    access: ProjectAccessView


class PersonGrant(BaseModel):
    member_id: str
    project_id: str
    project_name: str
    role: GrantRole
    can_push_main: bool = False
    branches: List[str] = Field(default_factory=list)


class AccountPerson(BaseModel):
    email: str
    user_id: Optional[str] = None
    name: Optional[str] = None
    joined: bool = False
    admin: bool = False
    projects: List[PersonGrant] = Field(default_factory=list)


class ProjectChoice(BaseModel):
    id: str
    name: str


class PeopleView(BaseModel):
    """``GET /user/people``: everyone in the team account and the projects
    each reaches. ``manage``: the caller is an admin and may change it."""

    manage: bool = False
    people: List[AccountPerson] = Field(default_factory=list)
    projects: List[ProjectChoice] = Field(default_factory=list)
