"""Which browser origins may call the local server.

An explicit ``EVARISTE_CORS_ORIGINS`` list wins. Otherwise localhost and
loopback origins are allowed by one anchored regex.
"""

from __future__ import annotations

from typing import Any

from starlette.middleware.cors import CORSMiddleware

from evariste.api.settings import ServerSettings

_LOCALHOST_RE = r"^http://localhost(:\d+)?$"
_LOOPBACK_RE = r"^http://127\.0\.0\.1(:\d+)?$"


def local_cors_regex() -> str:
    """Localhost and loopback HTTP origins."""
    return f"(?:{_LOCALHOST_RE})|(?:{_LOOPBACK_RE})"


def apply_local_cors(app: Any, *, allow_credentials: bool = True) -> None:
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=local_cors_regex(),
        allow_credentials=allow_credentials,
        allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS", "HEAD"],
        allow_headers=["Authorization", "Content-Type", "Accept", "X-Requested-With"],
        max_age=3600,
    )


def configure_cors(app: Any, settings: ServerSettings) -> None:
    origins = settings.cors_origin_list
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            # Browsers reject credentials with a wildcard origin.
            allow_credentials="*" not in origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    elif settings.cors_local:
        apply_local_cors(app)
