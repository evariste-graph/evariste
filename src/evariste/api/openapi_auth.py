"""Declare Bearer auth in the OpenAPI spec."""

from __future__ import annotations

from typing import Any, Dict

PUBLIC_PATHS: frozenset = frozenset({
    "/user/health",
    "/user/signup",
    "/user/login",
    "/user/register",
})

_METHODS = {"get", "post", "put", "patch", "delete", "head"}


def add_bearer_security(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Add ``BearerAuth`` scheme and require it on non-public operations."""
    schemes = spec.setdefault("components", {}).setdefault("securitySchemes", {})
    schemes.setdefault("BearerAuth", {
        "type": "http",
        "scheme": "bearer",
        "bearerFormat": "evariste-token",
        "description": (
            "Évariste API key (``sk_live_...``), session JWT, or ``evariste-local`` "
            "in local workspace mode."
        ),
    })
    for path, path_item in (spec.get("paths") or {}).items():
        if path in PUBLIC_PATHS:
            continue
        for method, op in path_item.items():
            if method in _METHODS and isinstance(op, dict) and "security" not in op:
                op["security"] = [{"BearerAuth": []}]
    return spec
