"""Repository CRUD."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException

from evariste.api.deps import _get_store
from evariste.repositories import Store
from evariste.schemas.project import RepoCreate, RepoRead

router = APIRouter(prefix="/user", tags=["user"])


@router.get("/repos", response_model=List[RepoRead])
def list_repos(store: Store = Depends(_get_store)) -> List[RepoRead]:
    return store.repos.list()  # type: ignore[return-value]


@router.post("/repos", response_model=RepoRead, status_code=201)
def create_repo(body: RepoCreate, store: Store = Depends(_get_store)) -> RepoRead:
    """Register a repo in the local workspace."""
    return store.repos.create(  # type: ignore[return-value]
        name=body.name,
        provider=body.provider,
        provider_repo_id=body.provider_repo_id,
        default_branch=body.default_branch,
    )


@router.delete("/repos/{repo_id}")
def delete_repo(repo_id: str, store: Store = Depends(_get_store)) -> dict:
    if not store.repos.delete(repo_id):
        raise HTTPException(status_code=404, detail="repo not found")
    return {"ok": True}
