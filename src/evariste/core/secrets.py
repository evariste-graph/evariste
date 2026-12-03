"""Encrypt small secrets (test database credentials) at rest.

The key is ``EVARISTE_SECRET_KEY`` when set. Without it, a key file is
created once next to the tenants database (``~/.evariste/server`` by
default, mode 0600) so sealed values survive restarts on a laptop or a
Fly volume. Losing the key only loses the sealed values: the user
types them again.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Dict

from cryptography.fernet import Fernet, InvalidToken


def _key_file() -> Path:
    raw = os.getenv("EVARISTE_SECRET_KEY_FILE")
    if raw:
        return Path(raw)
    tenants_db = os.getenv("EVARISTE_TENANTS_DB")
    if tenants_db:
        vol_key = Path(tenants_db).resolve().parent / "secret.key"
        legacy = Path.home() / ".evariste" / "server" / "secret.key"
        if not vol_key.is_file() and legacy.is_file():
            try:
                vol_key.parent.mkdir(parents=True, exist_ok=True)
                vol_key.write_bytes(legacy.read_bytes())
                os.chmod(vol_key, 0o600)
            except OSError:
                return legacy
        return vol_key
    return Path.home() / ".evariste" / "server" / "secret.key"


def _fernet() -> Fernet:
    raw = os.getenv("EVARISTE_SECRET_KEY")
    if raw:
        # Any string works: hash it to the 32 bytes Fernet wants.
        return Fernet(base64.urlsafe_b64encode(hashlib.sha256(raw.encode()).digest()))
    path = _key_file()
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(Fernet.generate_key())
    return Fernet(path.read_bytes().strip())


def seal(values: Dict[str, str]) -> str:
    return _fernet().encrypt(json.dumps(values).encode()).decode()


def unseal(token: str) -> Dict[str, str]:
    """The sealed dict, or ``{}`` when the key changed."""
    try:
        return json.loads(_fernet().decrypt(token.encode()))
    except (InvalidToken, ValueError):
        return {}
