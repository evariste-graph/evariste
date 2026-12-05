"""Session surface: signup / login / logout / register / me / patch_me."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.exc import IntegrityError

from evariste.auth.tenancy import Tenant, hash_password, verify_password
from evariste.schemas.account import UserCreate, UserLogin
from evariste.repositories import Store
from evariste.api.deps import _bearer_dep, _get_store, _user_dep
from evariste.schemas.api import (
    PatchProfileRequest,
    ProfileResponse,
    RegisterRequest,
    RegisterResponse,
    SessionResponse,
)
from evariste.api.utils import _hash_ip, _mint_session, _profile_response, _registration_enabled

# Module-level router with full ``/user`` prefix so Évariste's static scanner captures each endpoint as.
router = APIRouter(prefix="/user", tags=["user"])


@router.post("/signup", response_model=SessionResponse, status_code=201)
def signup(
    body: UserCreate,
    request: Request,
    store: Store = Depends(_get_store),
) -> SessionResponse:
    """Create a tenant + user in one shot and return a JWT."""
    if not _registration_enabled():
        raise HTTPException(
            status_code=404,
            detail="signup disabled (set EVARISTE_PUBLIC_SIGNUP=1)",
        )
    email = body.email.strip()
    # Our model is "one email → one user → one tenant"; the
    # pre-check gives a nice 409 before we burn a tenant row.
    if store.users.find_by_email(email) is not None:
        raise HTTPException(status_code=409, detail="email_taken")
    tenant, _raw_api_key = store.tenants.create(
        plan="free", sub_status="trialing", key_label="signup",
        email=email, display_name=body.display_name,
    )
    try:
        user = store.users.create(
            tenant_id=tenant.id, email=email,
            password_hash=hash_password(body.password),
            display_name=body.display_name, role="owner",
        )
    except IntegrityError:
        # Race between the pre-check and the insert. Same 409.
        raise HTTPException(status_code=409, detail="email_taken") from None

    store.audit.record(
        tenant_id=tenant.id, user_id=user.id, event="user.signup",
        ip_hash=_hash_ip(request),
        metadata={"display_name": body.display_name},
    )
    store.users.touch_login(user.id)
    user = store.users.get(user.id) or user
    return _mint_session(user)


@router.post("/login", response_model=SessionResponse)
def login(
    body: UserLogin,
    request: Request,
    store: Store = Depends(_get_store),
) -> SessionResponse:
    """Validate credentials and mint a JWT."""
    user = store.users.find_by_email(body.email.strip())
    dummy_hash = (
        "pbkdf2$sha256$600000$AAAAAAAAAAAAAAAAAAAAAA$"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    )
    candidate = user.password_hash if user else dummy_hash
    if not verify_password(body.password, candidate) or user is None:
        if user is not None:
            store.audit.record(
                tenant_id=user.tenant_id, user_id=user.id,
                event="user.login.failed", ip_hash=_hash_ip(request),
            )
        raise HTTPException(status_code=401, detail="invalid_credentials")

    store.users.touch_login(user.id)
    store.audit.record(
        tenant_id=user.tenant_id, user_id=user.id, event="user.login",
        ip_hash=_hash_ip(request),
    )
    user = store.users.get(user.id) or user
    return _mint_session(user)


@router.post("/logout")
def logout(
    request: Request,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> dict:
    """Server-side logout is advisory — JWTs are stateless so the frontend must discard the token too."""
    tenant, user_id = auth
    store.audit.record(
        tenant_id=tenant.id, user_id=user_id, event="user.logout",
        ip_hash=_hash_ip(request),
    )
    return {"ok": True}


@router.post("/register", response_model=RegisterResponse)
def register(
    body: RegisterRequest,
    store: Store = Depends(_get_store),
) -> RegisterResponse:
    if not _registration_enabled():
        raise HTTPException(
            status_code=404,
            detail="registration disabled (set EVARISTE_PUBLIC_SIGNUP=1)",
        )
    tenant, raw = store.tenants.create(
        plan=body.plan,
        sub_status="trialing",
        key_label="signup",
        email=body.email.strip(),
        display_name=body.display_name,
    )
    return RegisterResponse(
        tenant_id=tenant.id,
        api_key=raw,
        plan=tenant.plan,
        sub_status=tenant.sub_status,
        email=body.email.strip(),
    )


@router.get("/me", response_model=ProfileResponse)
def me(
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> ProfileResponse:
    tenant, _user_id = auth
    rec = store.tenants.get(tenant.id)
    if rec is None:
        raise HTTPException(status_code=404, detail="tenant missing")
    return _profile_response(rec)


@router.patch("/me", response_model=ProfileResponse)
def patch_me(
    body: PatchProfileRequest,
    tenant: Tenant = Depends(_bearer_dep),
    store: Store = Depends(_get_store),
) -> ProfileResponse:
    data = body.model_dump(exclude_unset=True)
    if not data:
        raise HTTPException(
            status_code=400,
            detail="provide email and/or display_name",
        )
    kw: Dict[str, Optional[str]] = {}
    if "email" in data and data["email"] is not None:
        kw["email"] = data["email"].strip()
    if "display_name" in data:
        kw["display_name"] = data["display_name"]
    if not kw:
        raise HTTPException(status_code=400, detail="no valid fields")
    store.tenants.set_contact(tenant.id, **kw)
    rec = store.tenants.get(tenant.id)
    if rec is None:
        raise HTTPException(status_code=404, detail="tenant missing")
    return _profile_response(rec)
