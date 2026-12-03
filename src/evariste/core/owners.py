"""Local workspace owner helpers."""

from __future__ import annotations

import os
from typing import Optional, Set


def owner_emails() -> Set[str]:
    raw = os.environ.get("EVARISTE_ADMIN_EMAILS", "")
    owners = {e.strip().lower() for e in raw.split(",") if e.strip()}
    if os.environ.get("EVARISTE_LOCAL_MODE", "").strip().lower() in ("1", "true", "yes"):
        local_email = os.environ.get("EVARISTE_LOCAL_EMAIL", "local@evariste.local").strip().lower()
        owners.add(local_email or "local@evariste.local")
    return owners


def is_owner(email: Optional[str]) -> bool:
    return bool(email) and email.strip().lower() in owner_emails()
