"""Who works on a project and what they may do.

``/user/projects/{id}/access`` and ``/members``: the people on one project;
the account admin invites by email, changes a role or removes someone.
``/user/people``: the team account as a whole, everyone and the projects
each reaches.
"""

from __future__ import annotations

from typing import Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException

from evariste.api.deps import _get_store, _user_dep
from evariste.auth.tenancy import Tenant
from evariste.repositories import Store
from evariste.schemas.teams import (
    AccountInvite, AccountPerson, InviteSent, MemberRights, MyAccess, PeopleView,
    ProjectAccessView, ProjectChoice, ProjectInvite, ProjectMemberAdded, ProjectPerson,
    ResendInvite,
)
from evariste.services import teams as access_svc
from evariste.services.errors import Conflict, NotFound

router = APIRouter(prefix="/user", tags=["user — people"])


def _view(store: Store, tenant_id: str, user_id: Optional[str], project_id: str) -> ProjectAccessView:
    from evariste.services.live_link import PRESENCE

    mine = access_svc.project_access(store, tenant_id, user_id, project_id)
    people = [ProjectPerson(**row) for row in access_svc.people_on_project(
        store, tenant_id, project_id, PRESENCE.list(tenant_id, project_id))]
    return ProjectAccessView(
        me=MyAccess(level=mine.level, can_push_main=mine.can_push_main, branches=mine.branches,
                    manage=access_svc.is_owner_user(store, tenant_id, user_id)),
        people=people)


def _invite(store: Store, tenant_id: str, user_id: Optional[str], email: str,
            project_ids: list, body: MemberRights) -> InviteSent:
    try:
        result = access_svc.invite(store, tenant_id, user_id, email, project_ids, role=body.role,
                                   can_push_main=body.can_push_main, branches=body.branches)
    except NotFound as e:
        raise HTTPException(status_code=404, detail=str(e)) from None
    except Conflict as e:
        raise HTTPException(status_code=409, detail=str(e)) from None
    return InviteSent(email=result.email, projects=result.projects,
                      emailed=result.emailed, note=result.note)


def _member_on(store: Store, tenant_id: str, project_id: str, member_id: str):  # noqa: ANN202
    row = store.members.get(tenant_id, member_id)
    if row is None or row.project_id != project_id:
        raise HTTPException(status_code=404, detail="member not found")
    return row


@router.get("/projects/{project_id}/access", response_model=ProjectAccessView)
def get_project_access(
    project_id: str,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> ProjectAccessView:
    tenant, user_id = auth
    if (store.projects.get(tenant.id, project_id) is None
            or access_svc.project_access(store, tenant.id, user_id, project_id).level == "none"):
        raise HTTPException(status_code=404, detail="project not found")
    return _view(store, tenant.id, user_id, project_id)


@router.post("/projects/{project_id}/members", response_model=ProjectMemberAdded)
def invite_to_project(
    project_id: str,
    body: ProjectInvite,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> ProjectMemberAdded:
    tenant, user_id = auth
    access_svc.require_owner(store, tenant.id, user_id)
    sent = _invite(store, tenant.id, user_id, body.email, [project_id], body)
    return ProjectMemberAdded(invite=sent, access=_view(store, tenant.id, user_id, project_id))


@router.patch("/projects/{project_id}/members/{member_id}", response_model=ProjectAccessView)
def change_project_member(
    project_id: str,
    member_id: str,
    body: MemberRights,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> ProjectAccessView:
    tenant, user_id = auth
    access_svc.require_owner(store, tenant.id, user_id)
    row = _member_on(store, tenant.id, project_id, member_id)
    push = body.can_push_main and body.role == "write"
    store.members.put(tenant.id, project_id, row.email, role=body.role, can_push_main=push,
                      branches=",".join(body.branches))
    store.audit.record(tenant_id=tenant.id, user_id=user_id, event="project.member.change",
                       metadata={"project_id": project_id, "email": row.email,
                                 "role": body.role, "can_push_main": push,
                                 "branches": body.branches})
    return _view(store, tenant.id, user_id, project_id)


@router.delete("/projects/{project_id}/members/{member_id}", response_model=ProjectAccessView)
def remove_project_member(
    project_id: str,
    member_id: str,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> ProjectAccessView:
    tenant, user_id = auth
    access_svc.require_owner(store, tenant.id, user_id)
    row = _member_on(store, tenant.id, project_id, member_id)
    store.members.remove(tenant.id, member_id)
    store.audit.record(tenant_id=tenant.id, user_id=user_id, event="project.member.remove",
                       metadata={"project_id": project_id, "email": row.email})
    return _view(store, tenant.id, user_id, project_id)


def _people(store: Store, tenant_id: str, user_id: Optional[str]) -> PeopleView:
    manage = access_svc.is_owner_user(store, tenant_id, user_id)
    people = [AccountPerson(**row) for row in access_svc.people_in_account(store, tenant_id)]
    projects = [ProjectChoice(id=p["id"], name=p["name"]) for p in store.projects.list(tenant_id)]
    if not manage:
        me = store.users.get(user_id or "")
        people = [p for p in people if me is not None and p.email == me.email]
        seen = {g.project_id for p in people for g in p.projects}
        projects = [p for p in projects if p.id in seen]
    return PeopleView(manage=manage, people=people, projects=projects)


@router.get("/people", response_model=PeopleView)
def list_people(
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> PeopleView:
    tenant, user_id = auth
    return _people(store, tenant.id, user_id)


@router.post("/people", response_model=InviteSent)
def invite_person(
    body: AccountInvite,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> InviteSent:
    tenant, user_id = auth
    access_svc.require_owner(store, tenant.id, user_id)
    return _invite(store, tenant.id, user_id, body.email, body.project_ids, body)


@router.post("/people/resend", response_model=InviteSent)
def resend_invite(
    body: ResendInvite,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> InviteSent:
    tenant, user_id = auth
    access_svc.require_owner(store, tenant.id, user_id)
    try:
        result = access_svc.resend_invite(store, tenant.id, body.email)
    except NotFound as e:
        raise HTTPException(status_code=404, detail=str(e)) from None
    return InviteSent(email=result.email, emailed=result.emailed, note=result.note)


@router.delete("/people/{email}", response_model=PeopleView)
def remove_person(
    email: str,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> PeopleView:
    """Take someone off every project of the account."""
    tenant, user_id = auth
    access_svc.require_owner(store, tenant.id, user_id)
    if not store.members.remove_person(tenant.id, email):
        raise HTTPException(status_code=404, detail="that person is on no project")
    store.audit.record(tenant_id=tenant.id, user_id=user_id, event="people.remove",
                       metadata={"email": email.strip().lower()})
    return _people(store, tenant.id, user_id)
