"""Tests for :mod:`evariste.auth.tenancy`.

We test the pure functions (``hash_key``, ``parse_bearer``,
``looks_like_evariste_key``, ``issue_key``) and the resolver
(``resolve_bearer``) against an in-memory fake store. The SQLite
:class:`Store` is exercised separately in ``test_server_store.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Dict

import pytest

from evariste.core.api_keys import (
    KEY_BODY_HEX_LEN,
    KEY_PREFIX_LIVE,
    KEY_PREFIX_TEST,
    hash_key,
    issue_key,
)
from evariste.auth.tenancy import (
    Tenant,
    TenantNotFound,
    TenantSuspended,
    constant_time_eq,
    issue_tenant_id,
    looks_like_evariste_key,
    parse_bearer,
    resolve_bearer,
)


# --------------------------------------------------------------------------- #
# Pure helpers                                                                #
# --------------------------------------------------------------------------- #


def test_issue_key_shape_live() -> None:
    k = issue_key()
    assert k.startswith(KEY_PREFIX_LIVE)
    body = k[len(KEY_PREFIX_LIVE):]
    assert len(body) == KEY_BODY_HEX_LEN
    # Hex-purity catches a regression where someone swaps ``token_hex``
    # for ``token_urlsafe`` and the agent's ``[0-9a-f]{48}`` regex
    # silently rejects every key.
    int(body, 16)


def test_issue_key_test_mode_uses_different_prefix() -> None:
    k = issue_key(live=False)
    assert k.startswith(KEY_PREFIX_TEST)
    assert not k.startswith(KEY_PREFIX_LIVE)


def test_issue_key_returns_distinct_values() -> None:
    # 192 bits of entropy means a duplicate is astronomically unlikely;
    # if this ever fails ``secrets.token_hex`` is broken or someone
    # replaced it with a deterministic mock.
    keys = {issue_key() for _ in range(100)}
    assert len(keys) == 100


def test_hash_key_is_deterministic_and_64_hex_chars() -> None:
    k = "sk_live_" + "a" * KEY_BODY_HEX_LEN
    h1 = hash_key(k)
    h2 = hash_key(k)
    assert h1 == h2
    # SHA-256 hex is 64 chars exactly. Catches a regression where
    # someone swaps for sha1 (40) / sha512 (128).
    assert len(h1) == 64
    int(h1, 16)


def test_hash_key_rejects_non_str() -> None:
    with pytest.raises(TypeError):
        hash_key(b"sk_live_aaaa")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Bearer parsing                                                              #
# --------------------------------------------------------------------------- #


def test_parse_bearer_happy_path() -> None:
    assert parse_bearer("Bearer sk_live_abc") == "sk_live_abc"


def test_parse_bearer_case_insensitive_scheme() -> None:
    # RFC 6750 §2.1 — scheme names are case-insensitive. Real
    # clients sometimes send ``BEARER`` or ``bearer``; rejecting them
    # is hostile.
    assert parse_bearer("BEARER sk_live_abc") == "sk_live_abc"
    assert parse_bearer("bearer sk_live_abc") == "sk_live_abc"


def test_parse_bearer_rejects_basic_scheme() -> None:
    assert parse_bearer("Basic dXNlcjpwYXNz") is None


def test_parse_bearer_rejects_raw_token() -> None:
    # No scheme = invalid. We deliberately don't try to be helpful
    # here — accepting raw tokens would let a misconfigured curl
    # `-H "Authorization: $TOK"` succeed and mask the real bug.
    assert parse_bearer("sk_live_abc") is None


def test_parse_bearer_rejects_missing_or_empty() -> None:
    assert parse_bearer(None) is None
    assert parse_bearer("") is None
    assert parse_bearer("   ") is None
    assert parse_bearer("Bearer ") is None
    assert parse_bearer("Bearer    ") is None


def test_parse_bearer_strips_surrounding_whitespace() -> None:
    assert parse_bearer("  Bearer sk_live_abc  ") == "sk_live_abc"


# --------------------------------------------------------------------------- #
# Cheap shape check                                                           #
# --------------------------------------------------------------------------- #


def test_looks_like_evariste_key_accepts_well_formed() -> None:
    assert looks_like_evariste_key(issue_key())
    assert looks_like_evariste_key(issue_key(live=False))


def test_looks_like_evariste_key_rejects_garbage() -> None:
    assert not looks_like_evariste_key("hunter2")
    assert not looks_like_evariste_key("sk_live_short")
    # Wrong length (47 instead of 48):
    assert not looks_like_evariste_key("sk_live_" + "a" * (KEY_BODY_HEX_LEN - 1))
    # Non-hex char in the body:
    assert not looks_like_evariste_key("sk_live_" + "g" * KEY_BODY_HEX_LEN)
    # Wrong prefix:
    assert not looks_like_evariste_key("pk_live_" + "a" * KEY_BODY_HEX_LEN)


# --------------------------------------------------------------------------- #
# Resolver                                                                    #
# --------------------------------------------------------------------------- #


class _FakeStore:
    """In-memory stand-in for :class:`Store` with the three repositories the
    resolvers use. Keys are looked up by hash, as in the ``api_keys`` table."""

    def __init__(self) -> None:
        self._by_hash: Dict[str, Tenant] = {}
        self._by_id: Dict[str, Tenant] = {}
        self.api_keys = SimpleNamespace(find_tenant=self._by_hash.get, touch=lambda _h: None)
        self.tenants = SimpleNamespace(get=self._by_id.get)
        self.users = SimpleNamespace(find_by_email=lambda _e: None)

    def add(self, tenant: Tenant, api_key: str) -> None:
        self._by_hash[hash_key(api_key)] = tenant
        self._by_id[tenant.id] = tenant


def _t(**kw) -> Tenant:
    """Build a Tenant ORM row for tests.  No ``api_key_hash`` —
    that lives on the ``ApiKey`` row (modeled implicitly by
    ``_FakeStore._by_hash``)."""
    return Tenant(
        id=kw.get("tenant_id", kw.get("id", "tnt_test")),
        sub_status=kw.get("sub_status", "active"),
        plan=kw.get("plan", "pro"),
    )


def test_resolve_bearer_happy_path() -> None:
    store = _FakeStore()
    key = issue_key()
    store.add(_t(), key)
    tenant = resolve_bearer(key, store=store)
    assert tenant.id == "tnt_test"
    assert tenant.is_active()


def test_resolve_bearer_missing_token_raises_not_found() -> None:
    store = _FakeStore()
    with pytest.raises(TenantNotFound):
        resolve_bearer(None, store=store)


def test_resolve_bearer_malformed_token_raises_not_found() -> None:
    store = _FakeStore()
    with pytest.raises(TenantNotFound):
        resolve_bearer("hunter2", store=store)


def test_resolve_bearer_unknown_token_raises_not_found() -> None:
    store = _FakeStore()
    # Well-formed but unregistered. This is the path that catches
    # a regression where the resolver would fall through to a default
    # "anonymous tenant" instead of refusing.
    with pytest.raises(TenantNotFound):
        resolve_bearer(issue_key(), store=store)


@pytest.mark.parametrize("status", ["canceled", "incomplete_expired"])
def test_resolve_bearer_inactive_tenant_raises_suspended(status: str) -> None:
    store = _FakeStore()
    key = issue_key()
    store.add(_t(sub_status=status), key)
    with pytest.raises(TenantSuspended):
        resolve_bearer(key, store=store)


@pytest.mark.parametrize("status", ["active", "trialing", "past_due"])
def test_resolve_bearer_grace_states_are_active(status: str) -> None:
    # past_due gets one billing cycle of grace; trialing and active
    # are obviously fine. This test pins the exact set of "still
    # served" states so a future tightening (e.g. kicking past_due
    # immediately) is a deliberate change, not a silent regression.
    store = _FakeStore()
    key = issue_key()
    store.add(_t(sub_status=status), key)
    tenant = resolve_bearer(key, store=store)
    assert tenant.is_active()


# --------------------------------------------------------------------------- #
# Misc                                                                        #
# --------------------------------------------------------------------------- #


def test_constant_time_eq_returns_correct_truth_value() -> None:
    # We don't try to assert *timing* (notoriously flaky), only that
    # the wrapper preserves equality semantics.
    assert constant_time_eq("a", "a")
    assert not constant_time_eq("a", "b")
    assert not constant_time_eq("abc", "abd")


def test_issue_tenant_id_shape() -> None:
    tid = issue_tenant_id()
    assert tid.startswith("tnt_")
    body = tid[len("tnt_"):]
    int(body, 16)


# --------------------------------------------------------------------------- #
# Password hashing (PBKDF2)                                                   #
# --------------------------------------------------------------------------- #


def test_hash_password_round_trip() -> None:
    from evariste.auth.tenancy import hash_password, verify_password

    h = hash_password("hunter2secure")
    assert h.startswith("pbkdf2$sha256$")
    assert verify_password("hunter2secure", h)
    assert not verify_password("wrong", h)


def test_hash_password_salts_each_call() -> None:
    """Two hashes of the same password must differ (random salt)."""
    from evariste.auth.tenancy import hash_password

    a = hash_password("same")
    b = hash_password("same")
    assert a != b


def test_verify_password_handles_malformed_input() -> None:
    from evariste.auth.tenancy import verify_password

    assert not verify_password("x", None)
    assert not verify_password("x", "")
    assert not verify_password("x", "not-a-pbkdf2-hash")
    assert not verify_password("x", "pbkdf2$sha1$600000$aa$bb")  # wrong hash
    assert not verify_password("x", "pbkdf2$sha256$notint$aa$bb")


# --------------------------------------------------------------------------- #
# JWT (HS256) — hand-rolled                                                   #
# --------------------------------------------------------------------------- #


def test_issue_jwt_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    from evariste.auth.tenancy import issue_jwt, verify_jwt
    monkeypatch.setenv("EVARISTE_JWT_SECRET", "test-secret-32-bytes-exactly-aaaa")

    tok = issue_jwt(user_id="usr_abc", tenant_id="tnt_xyz",
                    extra_claims={"role": "admin"})
    claims = verify_jwt(tok)
    assert claims["sub"] == "usr_abc"
    assert claims["tid"] == "tnt_xyz"
    assert claims["role"] == "admin"
    assert claims["exp"] > claims["iat"]


def test_jwt_rejects_tampered_signature(monkeypatch: pytest.MonkeyPatch) -> None:
    from evariste.auth.tenancy import issue_jwt, verify_jwt, JWTError
    monkeypatch.setenv("EVARISTE_JWT_SECRET", "test-secret")
    tok = issue_jwt(user_id="u", tenant_id="t")
    # Flip a few chars in the signature segment.
    header, body, sig = tok.rsplit(".", 2)
    bad = f"{header}.{body}.AAAAAAAAAAAAAAAAAAAAAAA"
    with pytest.raises(JWTError):
        verify_jwt(bad)


def test_jwt_rejects_wrong_alg(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevents the classic ``alg: none`` downgrade attack."""
    import base64, json
    from evariste.auth.tenancy import verify_jwt, JWTError
    monkeypatch.setenv("EVARISTE_JWT_SECRET", "test-secret")

    def _b64u(d: bytes) -> str:
        return base64.urlsafe_b64encode(d).rstrip(b"=").decode()

    header = _b64u(json.dumps({"alg": "none", "typ": "JWT"}).encode())
    body = _b64u(json.dumps({"sub": "u", "tid": "t", "exp": 9999999999}).encode())
    tok = f"{header}.{body}."
    with pytest.raises(JWTError):
        verify_jwt(tok)


def test_jwt_rejects_expired(monkeypatch: pytest.MonkeyPatch) -> None:
    from evariste.auth.tenancy import issue_jwt, verify_jwt, JWTError
    monkeypatch.setenv("EVARISTE_JWT_SECRET", "test-secret")
    # TTL floor is 60 seconds; freeze time at +120s so even that
    # floor is in the past.
    import time
    tok = issue_jwt(user_id="u", tenant_id="t", ttl_seconds=1)
    monkeypatch.setattr(time, "time", lambda: time.time.__wrapped__() + 120
                        if hasattr(time.time, "__wrapped__")
                        else 10**12)
    with pytest.raises(JWTError):
        verify_jwt(tok)


def test_resolve_bearer_any_handles_both_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The unified resolver accepts an sk_live_... key or a JWT and
    returns the user_id only for the JWT path."""
    from evariste.auth.tenancy import issue_jwt, resolve_bearer_any

    monkeypatch.setenv("EVARISTE_JWT_SECRET", "test-secret")
    store = _FakeStore()
    # API key path.
    key = issue_key()
    store.add(_t(tenant_id="tnt_x"), key)
    tenant, uid = resolve_bearer_any(key, store=store)
    assert tenant.id == "tnt_x" and uid is None
    # JWT path.
    tok = issue_jwt(user_id="usr_1", tenant_id="tnt_x")
    tenant2, uid2 = resolve_bearer_any(tok, store=store)
    assert tenant2.id == "tnt_x" and uid2 == "usr_1"


def test_resolve_bearer_any_rejects_junk(monkeypatch: pytest.MonkeyPatch) -> None:
    from evariste.auth.tenancy import resolve_bearer_any
    monkeypatch.setenv("EVARISTE_JWT_SECRET", "test-secret")
    store = _FakeStore()
    with pytest.raises(TenantNotFound):
        resolve_bearer_any("not-even-close", store=store)
    with pytest.raises(TenantNotFound):
        resolve_bearer_any(None, store=store)
    # Three parts but not a valid JWT.
    with pytest.raises(TenantNotFound):
        resolve_bearer_any("aa.bb.cc", store=store)
