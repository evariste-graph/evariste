"""API-key format: minting and hashing.

    sk_live_<48 hex chars>          ← production keys
    sk_test_<48 hex chars>          ← (future) sandbox keys

48 hex chars = 192 bits of entropy, which is overkill for the threat
model (random-guess attacks on a public WSS endpoint) but matches
standard surface area so customers feel at home pasting them. The
``sk_live_`` prefix is *not* a secret — its only job is to make
leaks easy to grep for in customer config files / Slack screenshots
when an oncall is investigating an abuse report.

We store ``sha256(key)``, not the raw key:

* The key itself is uniformly-random 192 bits — there's nothing for
  an offline attacker to brute-force, so a slow KDF (bcrypt/argon2)
  buys us nothing. ``hashlib.sha256`` is plenty.
* On lookup we compute ``sha256(presented_key)`` and do an indexed
  primary-key SELECT. O(1), µs-fast, no per-request KDF cost.
* On a DB compromise the attacker gets hashes only; rotating every
  customer's key is annoying but not catastrophic.
"""

from __future__ import annotations

import hashlib
import secrets

KEY_PREFIX_LIVE = "sk_live_"
KEY_PREFIX_TEST = "sk_test_"
KEY_BODY_HEX_LEN = 48                         # 48 hex = 192 bits of entropy


def issue_key(*, live: bool = True) -> str:
    """Generate a fresh API key. ``live=False`` issues a test-mode key.

    ``secrets.token_hex`` is the right primitive: it pulls from the
    OS CSPRNG (``/dev/urandom`` / ``BCryptGenRandom``) and returns a
    URL-safe hex string. standard keys are base62, but the
    bytes-per-char tradeoff doesn't matter when you've got 192 bits
    of entropy — the visual prefix is what customers latch onto.
    """
    prefix = KEY_PREFIX_LIVE if live else KEY_PREFIX_TEST
    # token_hex(N) returns 2*N hex chars. We want 48 chars => 24 bytes.
    return prefix + secrets.token_hex(KEY_BODY_HEX_LEN // 2)


def hash_key(key: str) -> str:
    """Return the canonical SHA-256 hex digest of an API key. Idempotent
    and deterministic — the gateway hashes on every request and joins
    against the stored hash to find the tenant."""
    if not isinstance(key, str):
        raise TypeError(f"key must be str, got {type(key).__name__}")
    # Encode as UTF-8 to be explicit; ASCII would also work since hex
    # chars are ASCII, but explicit beats implicit when the input is
    # arriving from an HTTP header that *theoretically* could contain
    # anything before the validation step.
    return hashlib.sha256(key.encode("utf-8")).hexdigest()
