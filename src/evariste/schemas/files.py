"""Body of ``POST /user/projects/{id}/files``."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class ChatFileRead(BaseModel):
    """A stored upload; its ``id`` goes in an ask's ``attachments``."""

    id: str
    name: str
    kind: Literal["text", "image", "pdf"]
    mime: str
    size: int
