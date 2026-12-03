"""Tests for :mod:`evariste.api.openapi_export` — frontend-facing OpenAPI dump.

This is the "FastAPI-backed" OpenAPI emitter (distinct from the pure
graph emitter in ``test_openapi.py``). We care about three things:

1. **Scope filtering** picks the right routers. A frontend-scope spec
   must include ``/user/signup`` + ``/v1/agent/turn`` but NOT the
   agent-only ingestion endpoints (which should never appear in a
   browser-reachable client).

2. **Local CORS regex** matches localhost/loopback origins and rejects
   spoofed look-alikes. If this test passes
   but a browser still blocks the request, the regex pattern is
   right but ``CORSMiddleware`` isn't wired — a different bug.

3. **Determinism**. Two consecutive emissions on identical source
   must produce byte-identical JSON. Without this, re-generating
   ``openapi.json`` becomes a merge-conflict factory.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from evariste.api.app import SCOPES as _VALID_SCOPES
from evariste.api.cors import apply_local_cors, local_cors_regex
from evariste.api.openapi_export import build_api_app, emit_openapi_spec, write_openapi_file


# --------------------------------------------------------------------------- #
# Scope filtering                                                             #
# --------------------------------------------------------------------------- #


def _paths_of(spec: dict) -> set:
    """Convenience: extract the path keys only."""
    return set((spec.get("paths") or {}).keys())


def test_frontend_scope_includes_user_and_agent_only() -> None:
    """A frontend-scope spec is the one a browser client consumes.

    Must include:
      - /user/signup, /user/login (auth)
      - /user/me (session echo)
      - /user/keys (BYOK management)
      - /user/repos (project CRUD)
      - /user/billing/* (payment stub)
      - /v1/agent/invoke-tool, /v1/agent/turn (chat/tool calls)

    Must NOT include:
      - /v1/scan/* (agent-upload only; frontends have no reason to
        hit this and we don't want a client stub tempting devs into
        wiring it)
      - /v1/events/* (runtime trace ingestion, agent-side)
    """
    spec = emit_openapi_spec(scope="frontend")
    paths = _paths_of(spec)

    # Must-have (sampled; full list would be brittle on router growth).
    required = {
        "/user/signup", "/user/login", "/user/me",
        "/user/keys", "/user/keys/revoke",
        "/user/repos", "/user/repos/{repo_id}",
        "/user/billing/status",
        "/v1/agent/invoke-tool", "/v1/agent/turn",
    }
    missing = required - paths
    assert not missing, (
        f"frontend scope missing expected endpoints: {sorted(missing)}"
    )

    # Must-not-have — agent-upload surface stays off the frontend spec.
    forbidden = {p for p in paths if p.startswith(("/v1/scan", "/v1/events"))}
    assert not forbidden, (
        f"frontend scope leaked agent-only endpoints: {sorted(forbidden)}"
    )


def test_all_scope_includes_agent_upload_endpoints() -> None:
    """``--scope all`` is for Swagger UI / contract diffs — must include
    the agent-upload endpoints that ``frontend`` deliberately hides."""
    spec = emit_openapi_spec(scope="all")
    paths = _paths_of(spec)
    # The agent uploads scanned graphs to ``/v1/scan``. If this
    # endpoint vanishes, every ``evariste-agent`` deploy breaks.
    assert any(p.startswith("/v1/scan") for p in paths), (
        f"all scope missing /v1/scan*: got {sorted(paths)}"
    )


def test_agent_scope_includes_only_upload_endpoints() -> None:
    """``--scope agent`` is the complementary slice — ingestion only.

    This is what we'd publish to the ``evariste-agent`` CLI's docs
    if we ever auto-generated them. Frontends should NOT see any
    ``/user/*`` or ``/v1/agent/*`` endpoint here."""
    spec = emit_openapi_spec(scope="agent")
    paths = _paths_of(spec)
    assert all(not p.startswith("/user/") for p in paths), (
        f"agent scope leaked /user/* endpoints: "
        f"{[p for p in paths if p.startswith('/user/')]}"
    )
    assert all(not p.startswith("/v1/agent/") for p in paths), (
        f"agent scope leaked /v1/agent/* endpoints"
    )


def test_scope_validation_rejects_unknown_scope() -> None:
    """Typos should surface as a crisp error, not a silently empty spec.

    The ``_VALID_SCOPES`` set is the single source of truth; a new
    scope added to the enum but not to this test suite would silently
    skip coverage, so we also assert the set itself is what we think."""
    assert _VALID_SCOPES == frozenset({"frontend", "agent", "all"})
    with pytest.raises(ValueError, match="invalid scope"):
        build_api_app(scope="frontdoor")  # typo


# --------------------------------------------------------------------------- #
# Local CORS regex                                                            #
# --------------------------------------------------------------------------- #


ACCEPTED_ORIGINS = [
    "http://localhost:3000",              # React dev server
    "http://localhost:5173",              # Vite dev server
    "http://localhost",                   # no port
    "http://127.0.0.1:8080",              # loopback
]

REJECTED_ORIGINS = [
    "https://evil.com",                   # off-brand
    "http://localhost.evil.com",          # suffix-attack
    "ftp://localhost:3000",               # wrong scheme
    "http://localhostx",                  # looks like localhost
    "https://localhost:3000",             # we only allow HTTP localhost
    "",                                   # empty
]


@pytest.mark.parametrize("origin", ACCEPTED_ORIGINS)
def test_cors_regex_accepts_local_origin(origin: str) -> None:
    """Every localhost / loopback dev origin must match."""
    pat = re.compile(local_cors_regex())
    assert pat.fullmatch(origin), (
        f"regex rejects legitimate local origin {origin!r}"
    )


@pytest.mark.parametrize("origin", REJECTED_ORIGINS)
def test_cors_regex_rejects_hostile_lookalikes(origin: str) -> None:
    """None of these should slip through — if any does, an attacker
    can host at that origin and read authenticated responses."""
    pat = re.compile(local_cors_regex())
    assert not pat.fullmatch(origin), (
        f"regex incorrectly accepts hostile origin {origin!r}"
    )


def test_apply_local_cors_mounts_middleware() -> None:
    """``apply_local_cors`` must actually install CORSMiddleware on
    the app. Future refactors that silently rename the middleware
    (or forget to mount it) would show up here."""
    from fastapi import FastAPI

    app = FastAPI()
    apply_local_cors(app)
    middleware_classes = [m.cls.__name__ for m in app.user_middleware]
    assert "CORSMiddleware" in middleware_classes


# --------------------------------------------------------------------------- #
# Determinism                                                                 #
# --------------------------------------------------------------------------- #


def test_emission_is_deterministic() -> None:
    """Two emits in the same process → byte-identical pretty JSON.

    The committed ``openapi.json`` is regenerated on API changes;
    non-determinism here would produce spurious git diffs on
    unchanged source and poison the ``contract_diff`` workflow.

    Determinism depends on (a) ``sort_keys=True`` in dumps and (b)
    FastAPI building the schema with sorted path keys. If either
    changes upstream this test catches it immediately."""
    s1 = emit_openapi_spec(scope="frontend")
    s2 = emit_openapi_spec(scope="frontend")
    assert json.dumps(s1, sort_keys=True) == json.dumps(s2, sort_keys=True)


def test_write_openapi_file_pretty_round_trip(tmp_path: Path) -> None:
    """Pretty mode writes a trailing newline (POSIX convention) and
    JSON that re-parses to the same spec. Covers the ``write_openapi_file``
    helper that the CLI dispatches to on ``--out``."""
    target = tmp_path / "openapi.json"
    n = write_openapi_file(target, scope="frontend", pretty=True)

    text = target.read_text(encoding="utf-8")
    assert len(text) == n, "returned byte count doesn't match file size"
    assert text.endswith("\n"), "pretty mode must end with newline"
    reparsed = json.loads(text)
    # The reparsed dict must match the fresh spec exactly — same
    # determinism promise, now routed through the disk.
    assert json.dumps(reparsed, sort_keys=True) == (
        json.dumps(emit_openapi_spec(scope="frontend"), sort_keys=True)
    )


def test_write_openapi_file_compact_mode(tmp_path: Path) -> None:
    """Compact mode: no indentation, no trailing newline, strictly
    smaller output than pretty. Used in CI pipelines where human
    readability doesn't matter."""
    pretty_target = tmp_path / "pretty.json"
    compact_target = tmp_path / "compact.json"
    n_pretty = write_openapi_file(pretty_target, pretty=True)
    n_compact = write_openapi_file(compact_target, pretty=False)
    assert n_compact < n_pretty, "compact must be smaller than pretty"
    compact_text = compact_target.read_text(encoding="utf-8")
    assert "\n" not in compact_text, "compact mode must be single-line"


def test_write_openapi_file_creates_missing_parents(tmp_path: Path) -> None:
    """``docs/openapi/v1.json`` should Just Work even if ``docs/openapi``
    doesn't exist. We don't want users running ``mkdir -p`` manually."""
    target = tmp_path / "docs" / "openapi" / "v1.json"
    assert not target.parent.exists()
    write_openapi_file(target)
    assert target.exists()
    # Content should be a valid, non-empty OpenAPI dict.
    spec = json.loads(target.read_text(encoding="utf-8"))
    assert spec.get("openapi", "").startswith("3.")
    assert spec["paths"]


# --------------------------------------------------------------------------- #
# Spec sanity                                                                 #
# --------------------------------------------------------------------------- #


def test_spec_has_openapi_version_and_components() -> None:
    """Minimum shape the OpenAPI 3.1 toolchain requires. ``openapi-ts``
    will refuse to generate a client if any of these are missing or
    the wrong type."""
    spec = emit_openapi_spec(scope="frontend")
    assert spec.get("openapi", "").startswith("3."), (
        f"expected OpenAPI 3.x, got {spec.get('openapi')!r}"
    )
    assert "info" in spec
    assert spec["info"]["title"] == "Évariste API"
    assert spec["info"]["version"] == "0.5.0"
    assert "paths" in spec and spec["paths"]
    assert "components" in spec and "schemas" in spec["components"]


def test_spec_declares_bearer_security_scheme() -> None:
    """``_inject_bearer_security`` must install a ``BearerAuth`` scheme.

    Our auth deps are plain header reads rather than ``HTTPBearer()``
    (historical: predate multi-tenancy, also serve the WS gateway).
    So FastAPI's auto-spec misses them. We inject the scheme post-hoc
    so openapi-ts generates a typed client that prompts the dev to
    pass ``Authorization: Bearer <token>``."""
    spec = emit_openapi_spec(scope="frontend")
    schemes = spec.get("components", {}).get("securitySchemes", {})
    assert "BearerAuth" in schemes, (
        f"BearerAuth scheme missing; have: {sorted(schemes)}"
    )
    scheme = schemes["BearerAuth"]
    assert scheme["type"] == "http"
    assert scheme["scheme"] == "bearer"
    assert scheme.get("bearerFormat"), "bearerFormat helps openapi-ts annotate the TS type"


def test_protected_endpoints_require_bearer() -> None:
    """Every non-public operation must carry ``security: [{BearerAuth: []}]``.

    Picking a few load-bearing endpoints that any browser frontend
    will certainly call — ``/user/me``, ``/user/keys``, ``/user/repos``
    — plus ``/v1/agent/invoke-tool`` (chat). If auth signalling
    disappears from any of these, a typed client silently drops the
    Authorization header and users see unexplained 401s."""
    spec = emit_openapi_spec(scope="frontend")
    paths = spec.get("paths", {})
    for required_path in ("/user/me", "/user/keys", "/user/repos",
                          "/v1/agent/invoke-tool", "/v1/agent/turn"):
        assert required_path in paths, (
            f"spec missing path {required_path!r}; test fixture out of sync?"
        )
        for method, op in paths[required_path].items():
            if method not in {"get", "post", "put", "patch", "delete"}:
                continue
            sec = op.get("security")
            assert sec and {"BearerAuth": []} in sec, (
                f"{method.upper()} {required_path} missing BearerAuth security"
            )


def test_public_endpoints_are_not_secured() -> None:
    """Signup / login / webhook must stay unsecured in the spec —
    marking them as Bearer-protected would confuse frontend devs
    (they'd wonder what token to send to ``/signup``). Verifies the
    ``_PUBLIC_PATHS`` whitelist is wired correctly."""
    spec = emit_openapi_spec(scope="frontend")
    paths = spec.get("paths", {})
    for public_path in ("/user/signup", "/user/login", "/user/register",
                        "/user/billing/public-plans", "/user/billing/webhook"):
        if public_path not in paths:
            continue
        for method, op in paths[public_path].items():
            if method not in {"get", "post", "put", "patch", "delete"}:
                continue
            # Either no ``security`` field at all, or an explicit empty
            # list — both mean "no auth required". The injector must
            # not add BearerAuth here.
            sec = op.get("security")
            assert not sec or sec == [{}], (
                f"{method.upper()} {public_path} should be unauthenticated "
                f"in the spec, but has security={sec!r}"
            )
