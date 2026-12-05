"""API-key format: minting and hashing."""

from __future__ import annotations

import hashlib
import secrets

KEY_PREFIX_LIVE = "sk_live_"
KEY_PREFIX_TEST = "sk_test_"
KEY_BODY_HEX_LEN = 48                         # 48 hex = 192 bits of entropy


def issue_key(*, live: bool = True) -> str:
    """Generate a fresh API key."""
    prefix = KEY_PREFIX_LIVE if live else KEY_PREFIX_TEST
    # token_hex(N) returns 2*N hex chars. We want 48 chars => 24 bytes.
    return prefix + secrets.token_hex(KEY_BODY_HEX_LEN // 2)


def hash_key(key: str) -> str:
    """Return the canonical SHA-256 hex digest of an API key."""
    if not isinstance(key, str):
        raise TypeError(f"key must be str, got {type(key).__name__}")
    # Encode as UTF-8 to be explicit; ASCII would also work since hex chars are ASCII, but explicit beats.
    return hashlib.sha256(key.encode("utf-8")).hexdigest()
