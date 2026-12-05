"""User-side configuration store for the Évariste agent."""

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


# Default location.
def _default_config_path() -> Path:
    override = os.environ.get("EVARISTE_CONFIG")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".evariste" / "config.json"


# Default gateway URL.
DEFAULT_SERVER_URL = "wss://app.evariste.co/v1/mcp/ws"


# Dataclass
@dataclass
class Config:
    """Everything the MCP shim needs to talk to the gateway."""

    api_key: Optional[str] = None
    server_url: str = DEFAULT_SERVER_URL
    # Bring-your-own LLM key. Évariste never ships one; ``evariste chat`` and the product-manager sandbox read.
    llm_api_key: Optional[str] = None
    llm_provider: Optional[str] = None
    # Per-tool defaults the user wants applied to every shim run.
    defaults: Dict[str, Any] = field(default_factory=dict)
    # Local stamp consent.
    memory_write: bool = True

    def is_logged_in(self) -> bool:
        """True iff the user has run ``evariste login`` at least once and the resulting key is at least vaguely plausibly shaped."""
        return bool(self.api_key) and len(self.api_key) >= 16


# IO
def load(path: Optional[Path] = None) -> Config:
    """Return the user's config — empty/default ``Config`` if missing."""
    p = path or _default_config_path()
    if not p.exists():
        return Config()

    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        # Re-raise with a more actionable message — most users editing this file are doing so by hand right now.
        raise RuntimeError(
            f"evariste: malformed config at {p}: {e}. "
            f"Delete the file and run `evariste login` again."
        ) from e

    if not isinstance(raw, dict):
        raise RuntimeError(
            f"evariste: config at {p} is not a JSON object."
        )

    # Whitelist known fields.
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
    """Persist ``cfg`` atomically to ``path`` with 0600 permissions."""
    p = path or _default_config_path()
    p.parent.mkdir(parents=True, exist_ok=True)

    # ``asdict`` gives us a plain dict, then drop fields that match the dataclass default — keeps the file.
    payload = asdict(cfg)
    if not payload.get("defaults"):
        payload.pop("defaults", None)
    if not payload.get("llm_api_key"):
        payload.pop("llm_api_key", None)
    if not payload.get("llm_provider"):
        payload.pop("llm_provider", None)
    if payload.get("server_url") == DEFAULT_SERVER_URL:
        # Keep server_url in the file (transparency: user wants to see where their key is being sent) — this branch.
        pass

    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True),
                   encoding="utf-8")

    # 0600 — owner read/write only.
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
    """Render a short human-readable status line for ``evariste status``."""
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


# Convenience: get-or-die
def require_login(path: Optional[Path] = None) -> Config:
    """Load the config and abort the process with a clear message if the user hasn't logged in yet."""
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


# Path resolution for the MCP shim
def resolve_evariste_mcp_binary() -> Optional[str]:
    """Path to ``evariste-mcp`` on this machine for ``mcp.json``."""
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


# URL plumbing
def ws_url_to_http_base(ws_url: str) -> str:
    """Convert ``ws[s]://host[:port]/v1/mcp/ws`` to ``http[s]://host[:port]``."""
    parsed = urlparse(ws_url)
    scheme = {"ws": "http", "wss": "https"}.get(parsed.scheme, parsed.scheme)
    return urlunparse((scheme, parsed.netloc, "", "", "", ""))


MCP_HTTP_SUFFIX = "/v1/mcp"


def hosted_mcp_entry(cfg: Config) -> Dict[str, Any]:
    """``mcpServers`` entry for the hosted Streamable HTTP MCP."""
    if not cfg.is_logged_in():
        raise RuntimeError("evariste: not logged in; run `evariste login --key sk_live_...` first.")
    return {
        "url": ws_url_to_http_base(cfg.server_url) + MCP_HTTP_SUFFIX,
        "headers": {"Authorization": f"Bearer {cfg.api_key}"},
    }
