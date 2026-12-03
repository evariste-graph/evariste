"""``POST /user/projects/{id}/files``: keep a file from the user's computer
for a chat turn. The body is the file's raw bytes; ``?name=`` is its name."""

from __future__ import annotations

import asyncio
from typing import Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from evariste.api.deps import _get_store, _user_dep
from evariste.auth.tenancy import Tenant
from evariste.repositories import Store
from evariste.schemas.files import ChatFileRead
from evariste.services.chat_files import MAX_FILE_BYTES, MB, store_upload
from evariste.services.errors import TooLarge

router = APIRouter(prefix="/user", tags=["user"])


@router.post("/projects/{project_id}/files", response_model=ChatFileRead)
async def upload_chat_file(
    project_id: str,
    request: Request,
    name: str = Query(..., min_length=1, max_length=300),
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> ChatFileRead:
    tenant, _user_id = auth
    if await asyncio.to_thread(store.projects.get, tenant.id, project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    too_large = TooLarge(f"Files stop at {MAX_FILE_BYTES // MB} MB.")
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_FILE_BYTES:
        raise too_large
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_FILE_BYTES:
            raise too_large
    return await asyncio.to_thread(store_upload, store, tenant.id, project_id, name, bytes(data))
