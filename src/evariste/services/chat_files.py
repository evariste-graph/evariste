"""Files from the user's computer, joined to chat turns.

The bytes are kept in ``chat_files``. The type is read from the bytes:
UTF-8 text is inlined in the prompt, images and PDFs go to the model as
media. Anything else is refused.

Limits: ``MAX_FILE_BYTES`` per file, ``MAX_TURN_MEDIA_BYTES`` of media
per turn (Gemini's inline cap), and ``ACCOUNT_QUOTA_BYTES`` per account,
past which the files used longest ago are deleted.
"""
from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from evariste.repositories import Store
from evariste.schemas.files import ChatFileRead
from evariste.services.errors import NotFound, TooLarge, UnsupportedMedia

MB = 1024 * 1024
MAX_FILE_BYTES = 5 * MB
MAX_TURN_MEDIA_BYTES = 20 * MB
ACCOUNT_QUOTA_BYTES = 200 * MB
MAX_TEXT_CHARS = 200_000

_IMAGE_MAGIC: Tuple[Tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)


@dataclass
class Media:
    """An image or PDF for the model, base64 as every vendor API takes it."""
    name: str
    kind: str
    mime: str
    data: str

    def wire(self) -> Dict[str, str]:
        return {"name": self.name, "kind": self.kind, "mime": self.mime, "data": self.data}


def sniff(data: bytes) -> Tuple[str, str]:
    """``(kind, mime)`` from the first bytes; text is UTF-8 without NUL."""
    for magic, mime in _IMAGE_MAGIC:
        if data.startswith(magic):
            return "image", mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image", "image/webp"
    if data.startswith(b"%PDF-"):
        return "pdf", "application/pdf"
    if b"\x00" not in data:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            pass
        else:
            if len(text) > MAX_TEXT_CHARS:
                raise TooLarge(f"Text files stop at {MAX_TEXT_CHARS // 1000}k characters.")
            return "text", "text/plain"
    raise UnsupportedMedia("Join text, images (PNG, JPEG, GIF, WebP) or PDF.")


def _clean_name(name: str) -> str:
    base = os.path.basename(name.replace("\\", "/")).strip()
    return base[:300] or "file"


def store_upload(store: Store, tenant_id: str, project_id: Optional[str], name: str,
                 data: bytes) -> ChatFileRead:
    if not data:
        raise UnsupportedMedia("The file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise TooLarge(f"Files stop at {MAX_FILE_BYTES // MB} MB.")
    kind, mime = sniff(data)
    row = store.chat_files.put(tenant_id, project_id=project_id, name=_clean_name(name),
                               kind=kind, mime=mime, data=data, quota=ACCOUNT_QUOTA_BYTES)
    return ChatFileRead(id=row.id, name=row.name, kind=row.kind, mime=row.mime, size=row.size)


def load_turn_files(store: Store, tenant_id: str,
                    wanted: List[Tuple[str, str]]) -> Tuple[Dict[str, str], List[Media]]:
    """For ``(file_id, name)`` pairs: text files by file id, the rest as media."""
    rows = store.chat_files.take(tenant_id, [file_id for file_id, _ in wanted])
    texts: Dict[str, str] = {}
    media: List[Media] = []
    total = 0
    for file_id, name in wanted:
        row = rows.get(file_id)
        if row is None:
            raise NotFound(f"{name}: that upload is no longer stored; join it again.")
        if row.kind == "text":
            texts[file_id] = row.data.decode("utf-8", errors="replace")
            continue
        total += row.size
        if total > MAX_TURN_MEDIA_BYTES:
            raise TooLarge(f"A turn carries at most {MAX_TURN_MEDIA_BYTES // MB} MB of images and PDFs.")
        media.append(Media(name=name, kind=row.kind, mime=row.mime,
                           data=base64.b64encode(row.data).decode("ascii")))
    return texts, media
