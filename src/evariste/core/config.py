"""User-side configuration store for the Évariste agent.

A tiny JSON file at ``~/.evariste/config.json`` (overridable via the
``EVARISTE_CONFIG`` env var) holds the credentials and gateway URL
that the MCP shim needs at boot. The file is created with mode 0600
(owner read/write only) because it carries a long-lived API key.

Why a flat JSON file and not the OS keychain (yet)?
    A keychain integration is the *right* answer for a shipped product
    — but it triples the per-platform code (macOS Keychain, Linux
    ``libsecret``, Windows Credential Manager) and adds runtime deps
    (``keyring`` is the obvious lib but pulls dbus on Linux). Stage A
    of the daemonization plan ships the working zero-arg shim today
    on a flat config; Stage B swaps the storage backend to the
    platform's keychain without changing any caller. Same load /
    save signatures, same env-var override.

This module is **import-light on purpose**: no fastapi, no httpx, no
pydantic. It is touched on every shim spawn (which Cursor does *very*
often — every MCP refresh, every editor restart) and an extra import
turns into a perceptible startup lag inside the editor.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse, urlunparse


# Default location. Overridable via ``EVARISTE_CONFIG`` so tests (and
# the smoke-test harness) can point at a tmpdir without leaking into
# the developer's real config.
def _default_config_path() -> Path:
    override = os.environ.get("EVARISTE_CONFIG")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".evariste" / "config.json"


# Default gateway URL. Overridable per-config; we fall back to the
# production endpoint so a fresh ``evariste login`` with no
# ``--server`` flag points at the right place.
DEFAULT_SERVER_URL = "wss://app.evariste.co/v1/mcp/ws"


# --------------------------------------------------------------------------- #
# Dataclass                                                                   #
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    """Everything the MCP shim needs to talk to the gateway.

    Kept deliberately small so future fields (``team_id``, ``proxy``,
    ``log_level``, …) can be added without breaking existing config
    files — :func:`load` ignores unknown keys, :func:`save` writes
    only the fields that have a non-default value.
    """

    api_key: Optional[str] = None
    server_url: str = DEFAULT_SERVER_URL
    # Bring-your-own LLM key. Évariste never ships one; ``evariste chat``
    # and the product-manager sandbox read this (0600 file) instead of
    # embedding a vendor key in the wheel.
    llm_api_key: Optional[str] = None
    llm_provider: Optional[str] = None
    # Per-tool defaults the user wants applied to every shim run.
    # Empty by default. Things like ``"scan_timeout": 60`` go here so
    # power-users can tune without re-editing mcp.json.
    defaults: Dict[str, Any] = field(default_factory=dict)
    # Local stamp consent. Default **on** so memory accumulates after
    # the first green ask / hook-with-tests. ``evariste disable`` is
    # the opt-out. Dashboard ask stamps regardless.
    memory_write: bool = True

    def is_logged_in(self) -> bool:
        """True iff the user has run ``evariste login`` at least once
        and the resulting key is at least vaguely plausibly shaped."""
        return bool(self.api_key) and len(self.api_key) >= 16


# --------------------------------------------------------------------------- #
# IO                                                                          #
# --------------------------------------------------------------------------- #
def load(path: Optional[Path] = None) -> Config:
    """Return the user's config — empty/default ``Config`` if missing.

    We **never** raise on a missing file because the shim treats "no
    config" as "user hasn't logged in yet" and surfaces a friendly
    error pointing at ``evariste login``. We *do* raise on a malformed
    file so the user immediately sees what's wrong (a hand-edited
    config that lost a closing brace shouldn't silently fall back to
    "logged out" — that would be confusing).
    """
    p = path or _default_config_path()
    if not p.exists():
        return Config()

    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        # Re-raise with a more actionable message — most users editing
        # this file are doing so by hand right now (Stage A) and
        # appreciate knowing where to look.
        raise RuntimeError(
            f"evariste: malformed config at {p}: {e}. "
            f"Delete the file and run `evariste login` again."
        ) from e

    if not isinstance(raw, dict):
        raise RuntimeError(
            f"evariste: config at {p} is not a JSON object."
        )

    # Whitelist known fields. Unknown keys are ignored so a forward-
    # compat config (written by a newer release) doesn't trip an
    # older shim — JSON is structurally tolerant on read.
    return Config(
        api_key=raw.get("api_key"),
        server_url=raw.get("server_url") or DEFAULT_SERVER_URL,
        llm_api_key=raw.get("llm_api_key"),
        llm_provider=raw.get("llm_provider"),
        defaults=dict(raw.get("defaults") or {}),
        memory_write=(
            bool(raw["memory_write"]) if "memory_write" in raw else True
        ),
    )


def save(cfg: Config, path: Optional[Path] = None) -> Path:
    """Persist ``cfg`` atomically to ``path`` with 0600 permissions.

    The atomic rename pattern (write to ``.tmp`` then ``os.replace``)
    is what every well-behaved Unix tool does to avoid leaving a
    half-written config on disk if the process is killed mid-write.
    On Windows, ``os.replace`` is also atomic (``MoveFileExW`` with
    ``MOVEFILE_REPLACE_EXISTING``).

    The chmod is **after** the write so tests that point
    ``EVARISTE_CONFIG`` at a tmp file owned by another user (rare,
    but happens in CI) don't fail before any IO happens.
    """
    p = path or _default_config_path()
    p.parent.mkdir(parents=True, exist_ok=True)

    # ``asdict`` gives us a plain dict, then drop fields that match
    # the dataclass default — keeps the file readable when someone
    # ``cat``s it.
    payload = asdict(cfg)
    if not payload.get("defaults"):
        payload.pop("defaults", None)
    if not payload.get("llm_api_key"):
        payload.pop("llm_api_key", None)
    if not payload.get("llm_provider"):
        payload.pop("llm_provider", None)
    if payload.get("server_url") == DEFAULT_SERVER_URL:
        # Keep server_url in the file (transparency: user wants to see
        # where their key is being sent) — this branch is here as a
        # placeholder if we ever choose to elide it.
        pass

    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True),
                   encoding="utf-8")

    # 0600 — owner read/write only. ``os.chmod`` is a no-op on Windows
    # for non-archive bits, but the file is in the user's home
    # directory there too so the security model is equivalent.
    if os.name == "posix":
        try:
            os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            # Best-effort: a NFS / FUSE mount may refuse chmod. The
            # write itself succeeded, that's the priority.
            pass

    os.replace(tmp, p)
    return p


def status_summary(cfg: Optional[Config] = None,
                   path: Optional[Path] = None) -> str:
    """Render a short human-readable status line for ``evariste status``.

    We mask the API key down to its prefix + last 4 chars so a user
    pasting a screenshot to debug doesn't accidentally leak credentials.
    """
    p = path or _default_config_path()
    cfg = cfg or load(path)
    if not cfg.is_logged_in():
        return f"not logged in (run `evariste login`). config: {p}"

    key = cfg.api_key or ""
    masked = f"{key[:8]}…{key[-4:]}" if len(key) > 12 else "***"
    lines = [
        f"logged in as {masked}",
        f"  server : {cfg.server_url}",
        f"  config : {p}",
    ]
    if cfg.llm_api_key:
        lk = cfg.llm_api_key
        lmasked = f"{lk[:4]}…{lk[-4:]}" if len(lk) > 8 else "***"
        prov = cfg.llm_provider or "openai"
        lines.append(f"  llm    : {prov} {lmasked}  (your key — Évariste ships none)")
    write = (
        "on (evariste disable to opt out)"
        if cfg.memory_write
        else "off (evariste enable to stamp)"
    )
    lines.append(f"  memory : write {write}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Convenience: get-or-die                                                     #
# --------------------------------------------------------------------------- #
def require_login(path: Optional[Path] = None) -> Config:
    """Load the config and abort the process with a clear message if
    the user hasn't logged in yet. Used by the MCP shim — Cursor sees
    a non-zero exit + the stderr message in its MCP panel, which is
    the cleanest way to surface "configure me" to a non-CLI user.
    """
    cfg = load(path)
    if not cfg.is_logged_in():
        sys.stderr.write(
            "evariste: not logged in.\n"
            "Bring your own key — Évariste never ships one.\n"
            "Run `evariste login --key sk_live_...` once, then "
            "restart your editor.\n"
        )
        sys.exit(2)
    return cfg


# ----------------------------------------------------------------- #
# Path resolution for the MCP shim                                  #
# ----------------------------------------------------------------- #
# Moved here from ``cli.py`` so ``productmanager`` can import it
# without reaching back into ``cli`` (which would close a module
# cycle: cli → productmanager → cli).  Pure stdlib — no CLI deps.
def resolve_evariste_mcp_binary() -> Optional[str]:
    """Path to ``evariste-mcp`` on this machine for ``mcp.json``.

    ``pip install --user`` drops console scripts in ``~/.local/bin``, which is
    **not** ``sys.executable``'s directory (often ``/usr/bin``). Cursor must
    get an absolute path that exists.
    """
    found = shutil.which("evariste-mcp")
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / "evariste-mcp"
    if local_bin.is_file():
        return str(local_bin.resolve())
    beside_py = Path(sys.executable).resolve().parent / "evariste-mcp"
    if beside_py.is_file():
        return str(beside_py)
    return None


# ----------------------------------------------------------------- #
# URL plumbing                                                      #
# ----------------------------------------------------------------- #
# Moved out of ``agent_local.py`` so lower-layer modules
# (``auto_trace`` and ``coding_agent``) can import it without
# depending on an agent-tier module.  Same reasoning as
# ``resolve_evariste_mcp_binary``: pure-stdlib leaf.
def ws_url_to_http_base(ws_url: str) -> str:
    """Convert ``ws[s]://host[:port]/v1/mcp/ws`` to ``http[s]://host[:port]``.

    The agent is given the WS URL (it's the only one Cursor configs
    care about) but the ingestion endpoints live on regular HTTP. We
    derive the HTTP base by:

      * swapping ``ws``→``http`` / ``wss``→``https`` on the scheme,
      * dropping the path (``/v1/mcp/ws`` is replaced with the
        ingestion endpoint at the call site),
      * dropping any query string the user passed to the WS (e.g.
        a debug ``?token=`` — ingestion uses Authorization, not
        query-string secrets).
    """
    parsed = urlparse(ws_url)
    scheme = {"ws": "http", "wss": "https"}.get(parsed.scheme, parsed.scheme)
    return urlunparse((scheme, parsed.netloc, "", "", "", ""))


MCP_HTTP_SUFFIX = "/v1/mcp"


def hosted_mcp_entry(cfg: Config) -> Dict[str, Any]:
    """``mcpServers`` entry for the hosted Streamable HTTP MCP.

    The gateway serves the tenant's uploaded graph, so the editor needs
    no local process. The entry carries the API key: write it only to a
    file git ignores.
    """
    if not cfg.is_logged_in():
        raise RuntimeError("evariste: not logged in; run `evariste login --key sk_live_...` first.")
    return {
        "url": ws_url_to_http_base(cfg.server_url) + MCP_HTTP_SUFFIX,
        "headers": {"Authorization": f"Bearer {cfg.api_key}"},
    }
