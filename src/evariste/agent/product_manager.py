"""Product-manager sandbox — isolated branches, local Docker, never prod DB.

``evariste chat pm`` is the mode a
non-engineer cofounder can run to:

1. Answer a few questions (handle, which repos, branch name).
2. Get a dedicated ``pm/<handle>/<timestamp>`` git branch in every
   listed repo — never ``main`` / ``production``.
3. Bring those apps up with **Docker on this machine**, wired to a
   **local** Postgres. Production database URLs are refused, stripped
   from the environment, and never interpolated from a repo ``.env``.
4. Point Évariste MCP / ``evariste chat --productmanager`` at a
   **local** gateway whose SQLite file lives under
   ``~/.evariste/productmanager/`` — not a production volume.
5. Inspect modifications with ``evariste chat pm diff`` and
   run commands with ``evariste chat pm run --repo webapp -- …``.

Nothing in this module opens a network connection to
``api.evariste.ai`` or to any host that looks like a hosted database.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


# --------------------------------------------------------------------------- #
# Constants                                                                   #
# --------------------------------------------------------------------------- #

# Session files live here so a sandbox can never share a tenants.db with
# the hosted Fly volume or with a developer's ``~/.evariste/server/``.
def _default_pm_home() -> Path:
    override = os.environ.get("EVARISTE_PM_HOME")
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / ".evariste" / "productmanager"


SESSION_FILENAME = "session.json"
SANDBOX_CONFIG_FILENAME = "config.json"
WRAPPER_FILENAME = "evariste-mcp-pm"
COMPOSE_FILENAME = "compose.yml"
GATEWAY_PID_FILENAME = "gateway.pid"
CURSOR_COMMAND_NAME = "productmanager.md"

# Branch names we will never create or check out. A product manager
# sandbox is an isolated line of work; landing on the production
# branch would make "see modifications" and "local docker" lie.
FORBIDDEN_BRANCHES = frozenset({
    "main", "master", "production", "prod", "release", "staging",
    "develop", "trunk",
})

# Host fragments that mean "this is not a laptop database". Checked
# case-insensitively against compose files, env values, and commands.
PRODUCTION_HOST_MARKERS = (
    "amazonaws.com",
    "rds.amazonaws",
    "neon.tech",
    "supabase.co",
    "supabase.com",
    "planetscale.com",
    "psdb.cloud",
    "flycast",
    "heroku.com",
    "amazonaws.com.cn",
    "railway.app",
    "render.com",
    "cloudsql",
    "googleapis.com",
    "azure.com",
    "azurewebsites.net",
    "digitalocean.com",
    "mongodb.net",
    "mongoatlas",
    "redis.cache.windows",
    "upstash.io",
    "timescaledb.io",
    "cockroachlabs.cloud",
    "db.bit.io",
    "api.evariste.ai",
    "app.evariste.co",
)

# Environment keys that may carry a database DSN. A sandbox child
# process never inherits these from the PM's shell — leftover
# ``export DATABASE_URL=postgres://prod…`` is the classic accident.
DB_ENV_KEYS = frozenset({
    "DATABASE_URL", "DATABASE_URI", "DB_URL", "DB_URI", "DB_HOST",
    "POSTGRES_URL", "POSTGRES_URI", "POSTGRES_HOST", "PGHOST", "PGUSER",
    "PGPASSWORD", "PGDATABASE", "MYSQL_HOST", "MYSQL_URL", "MYSQL_URI",
    "REDIS_URL", "REDIS_HOST", "MONGO_URI", "MONGODB_URI", "MONGO_URL",
    "NEON_DATABASE_URL", "SUPABASE_DB_URL", "SUPABASE_DATABASE_URL",
    "PLANETSCALE_URL", "JDBC_DATABASE_URL", "TYPEORM_URL",
    "SQLALCHEMY_DATABASE_URI", "PRISMA_DATABASE_URL",
})

COMPOSE_FILENAMES = (
    "compose.yaml", "compose.yml",
    "docker-compose.yaml", "docker-compose.yml",
)

# Commands that would push the sandbox onto a real environment.
_FORBIDDEN_CMD = re.compile(
    r"""
    \b(fly(?:ctl)?\s+deploy)
    |\b(heroku\s+(push|run|pg:))
    |\b(kubectl\s+apply)
    |\b(terraform\s+apply)
    |\b(eb\s+deploy)
    |\b(cap\s+production)
    |\b(rails\s+db:push)
    """,
    re.IGNORECASE | re.VERBOSE,
)

CURSOR_COMMAND_BODY = """\
---
description: Product-manager sandbox — local Docker, isolated git branches, never production DB
---

# Product-manager sandbox

You are helping a **product manager** use Évariste against one or more
local repos (for example `webapp`). They are not deploying anything.

## Hard rules

- **Bring your own key.** Évariste never ships an LLM API key
  (OpenAI / Anthropic / Gemini). Ask them to paste theirs in a
  terminal so it is hidden; do not echo it back into chat.
- **Never** use a production database. No RDS, Neon, Supabase,
  Postgres, Heroku, or `api.evariste.ai` tenants DB.
- **Never** run `fly deploy`, `kubectl apply`, `heroku`, or similar.
- Work only on the `pm/<handle>/…` branches this mode creates.
- After edits, show modifications with `evariste productmanager diff`.

## First, if the sandbox is not running

Ask (skip any answer already in the user message):

1. What should we call you? (git branch prefix, e.g. `alex`)
2. Which repos? Comma-separated paths. Example: `~/Desktop/webapp`
3. Optional branch name, or accept `pm/<handle>/<timestamp>`
4. Confirm: local Docker with a **local** database? (default yes)
5. Their LLM API key — they must bring their own. Prefer running
   the CLI in a real terminal (hidden prompt). Do not put the key
   in this chat.

Then run in **their** terminal:

```bash
evariste productmanager start --handle HANDLE --repo PATH [--repo PATH2]
```

(`--yes` also needs `--llm-api-key` or `OPENAI_API_KEY` in the environment.)

Open the generated `*.code-workspace` if they want every repo in one
Cursor window. Restart Cursor / toggle MCP so `evariste` is green.

## While they work

- Orient with Évariste MCP: `brief`, then `survey` mode `overview`.
- For a feature that spans UI and API, use **front-to-back synergy**:
  `survey` → `front_to_back`, then `surface` (`called_from` on each
  route), then `inspect` / `links` with `kinds: ["calls_http"]`.
- Run a command in a named repo:

```bash
evariste productmanager run --repo webapp -- <command>
```

- Show their modifications:

```bash
evariste productmanager diff
```

- Stop containers (branches stay):

```bash
evariste productmanager stop
```

If they ask to "try it against prod" or paste a production
`DATABASE_URL`, refuse and keep them on the local Docker database.
"""


# --------------------------------------------------------------------------- #
# Errors + session model                                                      #
# --------------------------------------------------------------------------- #

class SandboxError(RuntimeError):
    """User-facing failure (bad repo, production DSN, missing docker)."""


@dataclass
class RepoState:
    """One git checkout participating in the sandbox."""

    name: str
    path: str
    branch: str
    compose_file: Optional[str] = None


@dataclass
class Session:
    """Persisted product-manager sandbox (JSON at ``session.json``)."""

    handle: str
    branch: str
    repos: List[RepoState] = field(default_factory=list)
    created_at: str = ""
    gateway_url: str = "ws://127.0.0.1:18080/v1/mcp/ws"
    gateway_http: str = "http://127.0.0.1:18080"
    gateway_port: int = 18080
    gateway_pid: Optional[int] = None
    docker_project: str = ""
    db_port: int = 15432
    db_password: str = ""
    db_container: str = ""
    database_url_docker: str = ""
    database_url_host: str = ""
    tenants_db: str = ""
    api_key: str = ""
    tenant_id: str = ""
    docker_gateway: bool = False
    evariste_root: Optional[str] = None

    def repo_by_name(self, name: str) -> RepoState:
        key = name.strip().lower()
        for r in self.repos:
            if r.name.lower() == key:
                return r
        known = ", ".join(r.name for r in self.repos) or "(none)"
        raise SandboxError(f"unknown repo {name!r}. Known: {known}")


# --------------------------------------------------------------------------- #
# Paths + persistence                                                         #
# --------------------------------------------------------------------------- #

def pm_home() -> Path:
    home = _default_pm_home()
    home.mkdir(parents=True, exist_ok=True)
    return home


def session_path() -> Path:
    return pm_home() / SESSION_FILENAME


def sandbox_config_path() -> Path:
    return pm_home() / SANDBOX_CONFIG_FILENAME


def load_session(path: Optional[Path] = None) -> Optional[Session]:
    p = path or session_path()
    if not p.is_file():
        return None
    raw = json.loads(p.read_text(encoding="utf-8"))
    repos = [RepoState(**r) for r in (raw.get("repos") or [])]
    raw = dict(raw)
    raw["repos"] = repos
    # Ignore unknown keys so a newer session file still loads.
    allowed = {f.name for f in fields(Session)}
    return Session(**{k: v for k, v in raw.items() if k in allowed})


def save_session(session: Session, path: Optional[Path] = None) -> Path:
    p = path or session_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(session)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True),
                   encoding="utf-8")
    if os.name == "posix":
        try:
            os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            pass
    os.replace(tmp, p)
    return p


def active_sandbox_repos() -> Optional[List[Tuple[str, str]]]:
    """Return ``[(name, path), …]`` when this process is the PM shim.

    The wrapper script sets ``EVARISTE_PM_SESSION``. Regular
    ``evariste-mcp`` (developer talking to production) does **not**
    set it, so we never silently scan extra checkouts.
    """
    flagged = os.environ.get("EVARISTE_PM_SESSION")
    if not flagged:
        return None
    session = load_session(Path(flagged).expanduser())
    if session is None or not session.repos:
        return None
    return [(r.name, r.path) for r in session.repos]


# --------------------------------------------------------------------------- #
# Safety: production DB / deploy detection                                    #
# --------------------------------------------------------------------------- #

def looks_like_production_dsn(value: str) -> bool:
    """True if ``value`` appears to address a hosted / production DB.

    Local names we allow: localhost, 127.0.0.1, ::1, docker service
    DNS (``sandbox-db``, ``postgres``, ``db``), and unix sockets.
    """
    if not value:
        return False
    lower = value.strip().lower()
    if any(marker in lower for marker in PRODUCTION_HOST_MARKERS):
        return True
    # Bare hostnames that are classic prod shorthands.
    if re.search(r"\b(prod|production|live)-?(db|database|postgres|mysql)\b",
                 lower):
        return True
    return False


def scan_text_for_production(text: str, *, origin: str) -> None:
    """Raise :class:`SandboxError` if ``text`` embeds a production DSN."""
    if looks_like_production_dsn(text):
        raise SandboxError(
            f"{origin} looks like a production database URL. "
            "Product-manager mode never connects to production. "
            "Use ${DATABASE_URL} interpolation and the local Docker "
            "Postgres this command starts."
        )


def assert_compose_safe(compose_file: Path) -> None:
    text = compose_file.read_text(encoding="utf-8", errors="replace")
    scan_text_for_production(text, origin=str(compose_file))


def forbidden_command(command: str) -> Optional[str]:
    """Return a reason string if ``command`` must not run in this mode."""
    if looks_like_production_dsn(command):
        return "command contains a production-looking database URL"
    m = _FORBIDDEN_CMD.search(command)
    if m:
        return f"refusing production deploy command ({m.group(0)!r})"
    return None


def scrub_db_env(env: Dict[str, str]) -> Dict[str, str]:
    """Drop inherited DB connection variables so a shell export cannot leak."""
    return {k: v for k, v in env.items() if k.upper() not in DB_ENV_KEYS}


# --------------------------------------------------------------------------- #
# Git + repo resolution                                                       #
# --------------------------------------------------------------------------- #

def slugify_handle(raw: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw.strip()).strip("-._")
    s = s.lower() or "pm"
    return s[:40]


def default_branch_name(handle: str, now: Optional[datetime] = None) -> str:
    ts = (now or datetime.now(timezone.utc)).strftime("%Y%m%d-%H%M%S")
    return f"pm/{slugify_handle(handle)}/{ts}"


# Safe branch prefixes.  ``pm/`` for the product-manager sandbox,
# ``evariste/`` for cross-repo workspaces created by the agent.
# Both guarantee the branch cannot be confused with a release line
# (``main``, ``production``, ``staging``, …).
ALLOWED_BRANCH_PREFIXES: Tuple[str, ...] = ("pm/", "evariste/")


def assert_branch_allowed(branch: str) -> None:
    head = branch.strip().split("/")[0].lower()
    if branch.strip().lower() in FORBIDDEN_BRANCHES or head in FORBIDDEN_BRANCHES:
        raise SandboxError(
            f"refusing branch {branch!r} — product-manager mode "
            "never checks out main/production/release branches"
        )
    if not branch.startswith(ALLOWED_BRANCH_PREFIXES):
        prefixes = " or ".join(repr(p) for p in ALLOWED_BRANCH_PREFIXES)
        raise SandboxError(
            f"branch must start with {prefixes} (got {branch!r}) so it "
            "cannot be mistaken for a release line"
        )


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=check,
    )


def is_git_repo(path: Path) -> bool:
    r = _git(path, "rev-parse", "--is-inside-work-tree", check=False)
    return r.returncode == 0 and r.stdout.strip() == "true"


def find_compose_file(repo: Path) -> Optional[Path]:
    for name in COMPOSE_FILENAMES:
        cand = repo / name
        if cand.is_file():
            return cand
    return None


def repo_name_from_path(path: Path) -> str:
    return slugify_handle(path.name)


def resolve_repo_path(raw: str) -> Path:
    p = Path(raw).expanduser().resolve()
    if not p.exists():
        raise SandboxError(f"no such path: {p}")
    if not p.is_dir():
        raise SandboxError(f"not a directory: {p}")
    return p


def create_sandbox_branch(repo: Path, branch: str) -> str:
    """Create or check out ``branch`` in ``repo``. Returns the branch name."""
    assert_branch_allowed(branch)
    if not is_git_repo(repo):
        raise SandboxError(f"{repo} is not a git repository")
    current = _git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    if current == branch:
        return branch
    exists = _git(repo, "rev-parse", "--verify", branch, check=False)
    if exists.returncode == 0:
        r = _git(repo, "checkout", branch, check=False)
    else:
        r = _git(repo, "checkout", "-b", branch, check=False)
    if r.returncode != 0:
        raise SandboxError(
            f"git checkout {branch} failed in {repo}: "
            f"{(r.stderr or r.stdout).strip()}"
        )
    return branch


def repo_modifications(repo: Path) -> Dict[str, str]:
    """Git status + diff against HEAD — what the PM came to see."""
    status = _git(repo, "status", "--short", "--branch")
    diff = _git(repo, "diff", "HEAD", "--stat")
    full = _git(repo, "diff", "HEAD")
    return {
        "status": status.stdout,
        "stat": diff.stdout,
        "diff": full.stdout,
    }


# --------------------------------------------------------------------------- #
# Docker compose helpers                                                      #
# --------------------------------------------------------------------------- #

def docker_available() -> bool:
    return shutil.which("docker") is not None


def compose_bin() -> List[str]:
    """Prefer ``docker compose`` (v2 plugin); fall back to the old binary."""
    if shutil.which("docker"):
        probe = subprocess.run(
            ["docker", "compose", "version"],
            capture_output=True, text=True,
        )
        if probe.returncode == 0:
            return ["docker", "compose"]
    if shutil.which("docker-compose"):
        return ["docker-compose"]
    raise SandboxError(
        "Docker is required to deploy the sandbox locally. "
        "Install Docker Desktop, or pass --no-docker to only "
        "create branches and run the local Évariste gateway."
    )


def parse_compose_service_names(text: str) -> List[str]:
    """Best-effort parse of ``services:`` keys without a YAML library.

    Runtime prefer ``docker compose config --services``. This exists
    so tests (and a missing docker daemon) still get an overlay.
    """
    names: List[str] = []
    in_services = False
    services_indent: Optional[int] = None
    for raw in text.splitlines():
        if re.match(r"^services\s*:", raw):
            in_services = True
            services_indent = len(raw) - len(raw.lstrip(" "))
            continue
        if not in_services:
            continue
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if services_indent is not None and indent <= services_indent and raw.strip():
            break
        # A service key is the first indent level under ``services:``.
        if services_indent is None:
            continue
        if indent == services_indent + 2 and re.match(r"^\s+[\w.-]+\s*:", raw):
            names.append(raw.strip().split(":", 1)[0].strip())
    return names


def compose_service_names(compose_file: Path) -> List[str]:
    try:
        bin = compose_bin()
        r = subprocess.run(
            [*bin, "-f", str(compose_file), "config", "--services"],
            capture_output=True, text=True, check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    except SandboxError:
        pass
    return parse_compose_service_names(
        compose_file.read_text(encoding="utf-8", errors="replace")
    )


def find_evariste_root(explicit: Optional[str] = None) -> Optional[Path]:
    candidates: List[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser().resolve())
    env = os.environ.get("EVARISTE_ROOT")
    if env:
        candidates.append(Path(env).expanduser().resolve())
    # Editable install: this file is src/evariste/agent/product_manager.py
    # so parents[3] is the checkout root.
    candidates.append(Path(__file__).resolve().parents[3])
    cwd = Path.cwd().resolve()
    candidates.extend([cwd, *cwd.parents])
    seen = set()
    for p in candidates:
        if p in seen:
            continue
        seen.add(p)
        if (p / "deploy" / "fly" / "Dockerfile").is_file():
            return p
    return None


def write_sandbox_compose(
    *,
    home: Path,
    session: Session,
    include_gateway: bool,
) -> Path:
    """Write the sandbox-only compose file (Postgres ± local gateway)."""
    data_dir = home / "data"
    pg_dir = home / "pgdata"
    data_dir.mkdir(parents=True, exist_ok=True)
    pg_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Generated by `evariste productmanager`. LOCAL SANDBOX ONLY.",
        "# This file is not used in production and must never be pointed",
        "# at a hosted database.",
        f"name: {session.docker_project}",
        "",
        "services:",
        "  sandbox-db:",
        "    image: postgres:16-alpine",
        f"    container_name: {session.db_container}",
        "    environment:",
        "      POSTGRES_USER: evariste",
        f"      POSTGRES_PASSWORD: {session.db_password}",
        "      POSTGRES_DB: sandbox",
        "    ports:",
        f'      - "{session.db_port}:5432"',
        "    volumes:",
        f"      - {pg_dir}:/var/lib/postgresql/data",
        "    healthcheck:",
        '      test: ["CMD-SHELL", "pg_isready -U evariste -d sandbox"]',
        "      interval: 5s",
        "      timeout: 3s",
        "      retries: 20",
        "    networks:",
        "      default:",
        '        aliases: ["sandbox-db"]',
    ]
    if include_gateway:
        root = session.evariste_root
        if not root:
            raise SandboxError(
                "--docker-gateway needs the Évariste checkout "
                "(Dockerfile). Pass --evariste-root PATH."
            )
        lines += [
            "  evariste-gateway:",
            "    build:",
            f"      context: {root}",
            "      dockerfile: Dockerfile",
            "    ports:",
            f'      - "{session.gateway_port}:8080"',
            "    environment:",
            "      EVARISTE_TENANTS_DB: /data/tenants.db",
            "      EVARISTE_PUBLIC_SIGNUP: \"1\"",
            "      EVARISTE_HOST: 0.0.0.0",
            "      EVARISTE_PORT: \"8080\"",
            "    volumes:",
            f"      - {data_dir}:/data",
            "    healthcheck:",
            '      test: ["CMD", "python", "-c", '
            '"import urllib.request as u; u.urlopen(\'http://127.0.0.1:8080/v1/health\')"]',
            "      interval: 5s",
            "      timeout: 5s",
            "      retries: 24",
            "      start_period: 25s",
            "    depends_on:",
            "      sandbox-db:",
            "        condition: service_started",
        ]
    lines.append("")
    path = home / COMPOSE_FILENAME
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_repo_overlay(
    *,
    home: Path,
    repo: RepoState,
    session: Session,
    services: Sequence[str],
) -> Tuple[Path, Path]:
    """Overlay that forces every service onto the local Postgres.

    We also attach the repo compose project to the sandbox network so
    the hostname ``sandbox-db`` resolves. The env-file is the only
    interpolation source — the repo's own ``.env`` is never loaded.
    """
    overlay_dir = home / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    yml = overlay_dir / f"{repo.name}.yml"
    envp = overlay_dir / f"{repo.name}.env"
    lines = [
        f"# Overlay for {repo.name} — local Docker DB only.",
        "services:",
    ]
    for svc in services:
        lines += [
            f"  {svc}:",
            "    environment:",
            f"      DATABASE_URL: {session.database_url_docker}",
            "      POSTGRES_HOST: sandbox-db",
            "      PGHOST: sandbox-db",
            "      PGUSER: evariste",
            f"      PGPASSWORD: {session.db_password}",
            "      PGDATABASE: sandbox",
            "      EVARISTE_PM_SANDBOX: \"1\"",
            "    networks:",
            "      - default",
            "      - evariste_pm",
        ]
    lines += [
        "networks:",
        "  evariste_pm:",
        "    name: " + session.docker_project + "_default",
        "    external: true",
        "",
    ]
    yml.write_text("\n".join(lines), encoding="utf-8")
    envp.write_text(
        "\n".join([
            f"DATABASE_URL={session.database_url_docker}",
            "POSTGRES_HOST=sandbox-db",
            "PGHOST=sandbox-db",
            "PGUSER=evariste",
            f"PGPASSWORD={session.db_password}",
            "PGDATABASE=sandbox",
            "EVARISTE_PM_SANDBOX=1",
            "",
        ]),
        encoding="utf-8",
    )
    return yml, envp


def _compose_argv(project: str, files: Sequence[Path],
                  env_file: Optional[Path], extra: Sequence[str]) -> List[str]:
    cmd = [*compose_bin(), "-p", project]
    for f in files:
        cmd.extend(["-f", str(f)])
    if env_file is not None:
        cmd.extend(["--env-file", str(env_file)])
    cmd.extend(extra)
    return cmd


def run_compose(argv: List[str], *, cwd: Optional[Path] = None) -> None:
    r = subprocess.run(argv, cwd=str(cwd) if cwd else None)
    if r.returncode != 0:
        raise SandboxError(
            "docker compose failed: " + " ".join(shlex.quote(a) for a in argv)
        )


# --------------------------------------------------------------------------- #
# Local gateway (isolated SQLite — never the Fly volume)                      #
# --------------------------------------------------------------------------- #

def mint_local_tenant(tenants_db: Path, handle: str) -> Tuple[str, str]:
    """Create a **test** key in the sandbox SQLite file.

    ``live_key=False`` issues ``sk_test_…`` so this key is greppable
    as non-production. The file is under ``pm_home()``, not
    ``~/.evariste/server/tenants.db``.
    """
    from evariste.repositories import Store

    tenants_db.parent.mkdir(parents=True, exist_ok=True)
    store = Store(tenants_db)
    try:
        tenant, raw = store.tenants.create(
            plan="dev",
            sub_status="active",
            key_label=f"pm-{handle}",
            live_key=False,
            display_name=f"productmanager:{handle}",
            email=f"{handle}@sandbox.evariste.local",
        )
        return tenant.id, raw
    finally:
        store.close()


def write_sandbox_config(
    *,
    api_key: str,
    server_url: str,
    llm_api_key: Optional[str] = None,
    llm_provider: Optional[str] = None,
) -> Path:
    """0600 config used only by the PM MCP wrapper.

    We do **not** overwrite ``~/.evariste/config.json`` — that file
    may point at production, and a cofounder stopping the sandbox
    should get their previous gateway back.

    ``llm_api_key`` is the user's own model key (BYOK). Évariste
    never ships one; chat reads it from this file.
    """
    from evariste.core import config as cfg_mod

    cfg = cfg_mod.Config(
        api_key=api_key,
        server_url=server_url,
        llm_api_key=llm_api_key,
        llm_provider=llm_provider,
        defaults={"productmanager": True, "scan_timeout": 120},
    )
    path = sandbox_config_path()
    cfg_mod.save(cfg, path)
    return path


def write_mcp_wrapper(mcp_bin: str) -> Path:
    wrapper = pm_home() / WRAPPER_FILENAME
    body = (
        "#!/bin/sh\n"
        "# Generated by evariste productmanager. Local sandbox only.\n"
        f'export EVARISTE_CONFIG="{sandbox_config_path()}"\n'
        f'export EVARISTE_PM_SESSION="{session_path()}"\n'
        f'exec "{mcp_bin}" "$@"\n'
    )
    wrapper.write_text(body, encoding="utf-8")
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    return wrapper


def write_cursor_command() -> Path:
    """Install ``/productmanager`` for this user (all Cursor windows).

    Tests set ``EVARISTE_PM_HOME`` and must not touch the real
    ``~/.cursor/commands``. The copy into the user commands dir is
    skipped in that case; the file still lands under the sandbox home
    so we can assert on it.
    """
    dest_dir = pm_home() / "cursor-commands"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / CURSOR_COMMAND_NAME
    dest.write_text(CURSOR_COMMAND_BODY, encoding="utf-8")
    if os.environ.get("EVARISTE_PM_HOME"):
        return dest
    user_dir = Path.home() / ".cursor" / "commands"
    user_dir.mkdir(parents=True, exist_ok=True)
    user_dest = user_dir / CURSOR_COMMAND_NAME
    user_dest.write_text(CURSOR_COMMAND_BODY, encoding="utf-8")
    return user_dest


def write_code_workspace(session: Session) -> Path:
    folders = [{"path": r.path, "name": r.name} for r in session.repos]
    payload = {
        "folders": folders,
        "settings": {
            "window.title": f"Évariste PM sandbox — {session.handle}",
        },
    }
    path = pm_home() / f"evariste-pm-{session.handle}.code-workspace"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _backup_mcp_json(repo: Path) -> None:
    mcp = repo / ".cursor" / "mcp.json"
    bak = repo / ".cursor" / "mcp.json.evariste-pm.bak"
    if mcp.is_file() and not bak.exists():
        bak.write_text(mcp.read_text(encoding="utf-8"), encoding="utf-8")


def _restore_mcp_json(repo: Path) -> None:
    mcp = repo / ".cursor" / "mcp.json"
    bak = repo / ".cursor" / "mcp.json.evariste-pm.bak"
    if bak.is_file():
        mcp.parent.mkdir(parents=True, exist_ok=True)
        mcp.write_text(bak.read_text(encoding="utf-8"), encoding="utf-8")
        bak.unlink()


def _git_exclude_cursor_dir(repo: Path) -> None:
    """Hide sandbox MCP wiring from ``git status`` without committing.

    ``.git/info/exclude`` is local-only (not shared, not committed), so
    the PM's ``diff`` shows their code changes rather than the
    ``.cursor/mcp.json`` we drop in.
    """
    exclude = repo / ".git" / "info" / "exclude"
    if not exclude.parent.is_dir():
        return
    existing = exclude.read_text(encoding="utf-8") if exclude.is_file() else ""
    if ".cursor/" in existing:
        return
    with exclude.open("a", encoding="utf-8") as fh:
        fh.write("\n# evariste productmanager (local MCP wiring)\n.cursor/\n")


def wire_repo_mcp(repo: Path, wrapper: Path) -> None:
    """Point this checkout's Cursor MCP at the sandbox wrapper.

    Cursor spawns MCP with ``cwd`` = the folder that owns
    ``.cursor/mcp.json``. The wrapper ignores cwd and scans every
    sandbox repo from ``EVARISTE_PM_SESSION``, so a PM can open just
    one repo and still see the other checkouts in the graph.
    """
    _backup_mcp_json(repo)
    cursor_dir = repo / ".cursor"
    cursor_dir.mkdir(parents=True, exist_ok=True)
    mcp_path = cursor_dir / "mcp.json"
    existing: Dict[str, Any] = {}
    if mcp_path.is_file():
        try:
            existing = json.loads(mcp_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
        if not isinstance(existing, dict):
            existing = {}
    servers = existing.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
    servers["evariste"] = {"command": str(wrapper)}
    existing["mcpServers"] = servers
    mcp_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    _git_exclude_cursor_dir(repo)


def start_local_gateway(*, tenants_db: Path, port: int, host: str = "127.0.0.1") -> int:
    """Spawn ``evariste-server`` against the **sandbox** SQLite file."""
    log_path = pm_home() / "gateway.log"
    log = open(log_path, "ab")  # noqa: SIM115 — kept open for the child
    env = os.environ.copy()
    env["EVARISTE_TENANTS_DB"] = str(tenants_db)
    env["EVARISTE_PORT"] = str(port)
    env["EVARISTE_HOST"] = host
    env["EVARISTE_PUBLIC_SIGNUP"] = "1"
    # Never let a stray production URL leak into the child.
    env.pop("EVARISTE_SERVER_URL", None)
    cmd = [
        sys.executable, "-c",
        "from evariste.cli.main import server_main; raise SystemExit(server_main())",
        "--tenants-db", str(tenants_db),
        "--port", str(port),
        "--host", host,
    ]
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    (pm_home() / GATEWAY_PID_FILENAME).write_text(str(proc.pid), encoding="utf-8")
    return proc.pid


def stop_local_gateway(pid: Optional[int]) -> None:
    pid_file = pm_home() / GATEWAY_PID_FILENAME
    if pid is None and pid_file.is_file():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
        except ValueError:
            pid = None
    if pid:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
        # Give uvicorn a moment, then SIGKILL.
        for _ in range(20):
            try:
                os.kill(pid, 0)
            except OSError:
                break
            time.sleep(0.1)
        else:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    if pid_file.is_file():
        pid_file.unlink()


def wait_http(url: str, timeout: float = 45.0) -> None:
    deadline = time.time() + timeout
    last_err = "timeout"
    while time.time() < deadline:
        try:
            import urllib.request
            with urllib.request.urlopen(url, timeout=2) as resp:
                if 200 <= getattr(resp, "status", 200) < 500:
                    return
        except Exception as e:  # noqa: BLE001 — probe loop
            last_err = str(e)
        time.sleep(0.4)
    raise SandboxError(f"sandbox gateway did not become ready at {url}: {last_err}")


def resolve_mcp_bin() -> str:
    # Pulled from config.py (not cli.py) to keep this module below
    # cli in the import graph.  cli.py re-exports the same symbol
    # under its old name for any lingering importers.
    from evariste.core.config import resolve_evariste_mcp_binary

    found = resolve_evariste_mcp_binary()
    if found:
        return found
    raise SandboxError(
        "cannot find evariste-mcp. Run `pip install -e .` in the "
        "Évariste checkout, or `evariste install`."
    )


# --------------------------------------------------------------------------- #
# Orchestration                                                               #
# --------------------------------------------------------------------------- #

def build_session(
    *,
    handle: str,
    repo_paths: Sequence[str],
    branch: Optional[str],
    gateway_port: int,
    db_port: int,
    docker_gateway: bool,
    evariste_root: Optional[str],
) -> Session:
    handle = slugify_handle(handle)
    branch = branch or default_branch_name(handle)
    assert_branch_allowed(branch)
    if not repo_paths:
        raise SandboxError("need at least one --repo path")

    repos: List[RepoState] = []
    seen_names: set[str] = set()
    for raw in repo_paths:
        path = resolve_repo_path(raw)
        name = repo_name_from_path(path)
        if name in seen_names:
            name = slugify_handle(str(path).replace(os.sep, "-"))[-40:]
        seen_names.add(name)
        compose = find_compose_file(path)
        if compose is not None:
            assert_compose_safe(compose)
        repos.append(RepoState(
            name=name,
            path=str(path),
            branch=branch,
            compose_file=str(compose) if compose else None,
        ))

    password = secrets.token_urlsafe(18)
    project = f"evariste-pm-{handle}"
    db_container = f"evariste-pm-{handle}-db"
    docker_dsn = (
        f"postgresql://evariste:{password}@sandbox-db:5432/sandbox"
    )
    host_dsn = (
        f"postgresql://evariste:{password}@127.0.0.1:{db_port}/sandbox"
    )
    root = find_evariste_root(evariste_root)
    home = pm_home()
    tenants_db = home / "data" / "tenants.db"
    return Session(
        handle=handle,
        branch=branch,
        repos=repos,
        created_at=datetime.now(timezone.utc).isoformat(),
        gateway_url=f"ws://127.0.0.1:{gateway_port}/v1/mcp/ws",
        gateway_http=f"http://127.0.0.1:{gateway_port}",
        gateway_port=gateway_port,
        docker_project=project,
        db_port=db_port,
        db_password=password,
        db_container=db_container,
        database_url_docker=docker_dsn,
        database_url_host=host_dsn,
        tenants_db=str(tenants_db),
        docker_gateway=docker_gateway,
        evariste_root=str(root) if root else None,
    )


def apply_branches(session: Session) -> None:
    for repo in session.repos:
        create_sandbox_branch(Path(repo.path), session.branch)
        repo.branch = session.branch


def _bring_up_sandbox_gateway(
    session: Session, home: Path, use_docker: bool,
) -> Optional[Path]:
    """Write + boot the top-level PM compose (sandbox gateway + DB).

    Returns the compose path when docker was activated so the caller
    knows to iterate per-repo overlays; returns ``None`` when docker
    is skipped (``--no-docker`` or no app containers to bring up).
    """
    want_app_docker = use_docker and any(r.compose_file for r in session.repos)
    if not (use_docker and (want_app_docker or session.docker_gateway)):
        return None
    if not docker_available():
        raise SandboxError(
            "Docker is not installed. Install Docker Desktop, or "
            "re-run with --no-docker (branches + local gateway only)."
        )
    compose_path = write_sandbox_compose(
        home=home, session=session, include_gateway=session.docker_gateway,
    )
    run_compose(_compose_argv(
        session.docker_project, [compose_path], None, ["up", "-d"],
    ))
    return compose_path


def _bring_up_repo_compose(
    repo: RepoState, session: Session, home: Path,
) -> None:
    """Deploy one PM-sandboxed repo via its own docker-compose overlay.

    No-ops if the repo has no compose file, or if its compose file
    advertises no parseable services — we warn once and skip. This
    is the per-repo arm of :func:`start_sandbox`'s docker phase.
    """
    if not repo.compose_file:
        return
    compose = Path(repo.compose_file)
    assert_compose_safe(compose)
    services = compose_service_names(compose)
    if not services:
        print(
            f"evariste pm: {repo.name}: compose file has no "
            "services we could parse — skipped docker deploy.",
            file=sys.stderr,
        )
        return
    overlay, env_file = write_repo_overlay(
        home=home, repo=repo, session=session, services=services,
    )
    project = f"{session.docker_project}-{repo.name}"
    run_compose(
        _compose_argv(
            project, [compose, overlay], env_file, ["up", "-d", "--build"],
        ),
        cwd=Path(repo.path),
    )


def start_sandbox(
    session: Session,
    *,
    use_docker: bool,
    llm_api_key: str,
    llm_provider: str,
) -> None:
    """Boot a PM sandbox: config → repo wiring → docker → gateway.

    Was one 74-LoC body with cyclomatic complexity 33.8 (the highest
    in productmanager.py according to ``evariste audit``). Split into
    two phase-helpers above so this function reads as a four-step
    pipeline.
    """
    home = pm_home()
    tenants_db = Path(session.tenants_db)

    # --- Phase 1: identity & config -------------------------------- #
    tenant_id, api_key = mint_local_tenant(tenants_db, session.handle)
    session.tenant_id = tenant_id
    session.api_key = api_key
    write_sandbox_config(
        api_key=api_key,
        server_url=session.gateway_url,
        llm_api_key=llm_api_key,
        llm_provider=llm_provider,
    )

    # --- Phase 2: Cursor / MCP wiring ------------------------------ #
    wrapper = write_mcp_wrapper(resolve_mcp_bin())
    write_cursor_command()
    write_code_workspace(session)
    for repo in session.repos:
        wire_repo_mcp(Path(repo.path), wrapper)

    # --- Phase 3: docker (compose + per-repo overlays) ------------- #
    if _bring_up_sandbox_gateway(session, home, use_docker) is not None:
        for repo in session.repos:
            _bring_up_repo_compose(repo, session, home)

    # --- Phase 4: local gateway (if not dockerised) + health ------- #
    if not session.docker_gateway:
        session.gateway_pid = start_local_gateway(
            tenants_db=tenants_db, port=session.gateway_port,
        )
    save_session(session)
    wait_http(f"{session.gateway_http}/v1/health")


def stop_sandbox(session: Optional[Session] = None) -> None:
    session = session or load_session()
    if session is None:
        raise SandboxError("no product-manager session — nothing to stop")
    stop_local_gateway(session.gateway_pid)
    session.gateway_pid = None
    if docker_available() and session.docker_project:
        try:
            bin = compose_bin()
            compose_path = pm_home() / COMPOSE_FILENAME
            files = [compose_path] if compose_path.is_file() else []
            argv = [*bin, "-p", session.docker_project]
            for f in files:
                argv.extend(["-f", str(f)])
            argv += ["down"]
            subprocess.run(argv, check=False, capture_output=True)
            for repo in session.repos:
                subprocess.run(
                    [*bin, "-p", f"{session.docker_project}-{repo.name}", "down"],
                    check=False, capture_output=True,
                )
        except SandboxError:
            pass
    for repo in session.repos:
        _restore_mcp_json(Path(repo.path))
    save_session(session)


def sandbox_child_env(session: Session) -> Dict[str, str]:
    """Environment for a command run inside the sandbox.

    Production DSNs cannot leak in: we drop every DB-related key,
    then (if Docker Postgres is up) inject the **local** URL.
    """
    env = scrub_db_env(dict(os.environ))
    env["EVARISTE_PM_SANDBOX"] = "1"
    env["EVARISTE_CONFIG"] = str(sandbox_config_path())
    if session.database_url_host:
        env["DATABASE_URL"] = session.database_url_host
        env["PGHOST"] = "127.0.0.1"
        env["PGPORT"] = str(session.db_port)
        env["PGUSER"] = "evariste"
        env["PGPASSWORD"] = session.db_password
        env["PGDATABASE"] = "sandbox"
    return env


def run_in_repo(
    session: Session,
    repo_name: str,
    command: str | Sequence[str],
) -> int:
    if isinstance(command, (list, tuple)):
        argv = [str(x) for x in command]
        display = " ".join(shlex.quote(a) for a in argv)
        cmd_for_policy = " ".join(argv)
    else:
        argv = None
        display = command
        cmd_for_policy = command
    reason = forbidden_command(cmd_for_policy)
    if reason:
        raise SandboxError(reason)
    repo = session.repo_by_name(repo_name)
    env = sandbox_child_env(session)
    print(f"evariste pm: {repo.name} $ {display}", file=sys.stderr)
    try:
        if argv is not None:
            proc = subprocess.run(argv, cwd=repo.path, env=env)
        else:
            proc = subprocess.run(command, shell=True, cwd=repo.path, env=env)
    except FileNotFoundError as e:
        raise SandboxError(f"command not found: {e.filename or display}") from e
    return proc.returncode


def format_status(session: Session) -> str:
    lines = [
        f"product-manager sandbox  handle={session.handle}",
        f"  branch     : {session.branch}",
        f"  gateway    : {session.gateway_http}  (local, not production)",
        f"  tenants db : {session.tenants_db}",
        f"  tenant     : {session.tenant_id or '(pending)'}",
        "  llm        : BYOK (your key, stored locally — Évariste ships none)",
        f"  database   : 127.0.0.1:{session.db_port}  (docker postgres, local)",
        "  repos      :",
    ]
    for r in session.repos:
        extra = "  docker-compose" if r.compose_file else ""
        lines.append(f"    - {r.name}: {r.path}  [{r.branch}]{extra}")
    lines.append(
        "  next       : `evariste productmanager diff`  "
        "or  `evariste productmanager run --repo NAME -- <cmd>`"
    )
    ws = pm_home() / f"evariste-pm-{session.handle}.code-workspace"
    if ws.is_file():
        lines.append(f"  workspace  : {ws}")
    return "\n".join(lines)


def format_diffs(session: Session, repo_name: Optional[str] = None) -> str:
    targets = [session.repo_by_name(repo_name)] if repo_name else session.repos
    chunks: List[str] = []
    for r in targets:
        mods = repo_modifications(Path(r.path))
        chunks.append(f"## {r.name}  ({r.path})")
        chunks.append(f"branch: {r.branch}")
        chunks.append(mods["status"] or "(clean status)")
        if mods["stat"].strip():
            chunks.append(mods["stat"])
        if mods["diff"].strip():
            chunks.append(mods["diff"])
        else:
            chunks.append("(no unstaged/uncommitted diff against HEAD)")
        chunks.append("")
    return "\n".join(chunks).rstrip() + "\n"


# --------------------------------------------------------------------------- #
# Interactive questions                                                       #
# --------------------------------------------------------------------------- #

AskFn = Callable[[str], str]

LLM_PROVIDERS = ("openai", "anthropic", "gemini")

BYOK_ERROR = (
    "Bring your own key. Évariste never ships an LLM API key. "
    "Pass --llm-api-key sk-… or set OPENAI_API_KEY / ANTHROPIC_API_KEY "
    "/ GOOGLE_API_KEY."
)


@dataclass
class InterviewAnswers:
    handle: str
    repos: List[str]
    branch: str
    llm_provider: str
    llm_api_key: str


def infer_llm_provider(key: str, explicit: Optional[str] = None) -> str:
    if explicit:
        p = explicit.strip().lower()
        if p in ("google", "google-ai"):
            p = "gemini"
        if p not in LLM_PROVIDERS:
            raise SandboxError(
                "llm provider must be openai, anthropic, or gemini "
                f"(got {explicit!r})"
            )
        return p
    k = (key or "").strip()
    if k.startswith("sk-ant-"):
        return "anthropic"
    if k.startswith("AIza"):
        return "gemini"
    return "openai"


def llm_key_from_env(provider: Optional[str] = None) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(provider, key)`` from the user's environment, or Nones.

    Order when ``provider`` is unset: OpenAI, Anthropic, Gemini.
    """
    candidates = [
        ("openai", os.getenv("OPENAI_API_KEY")),
        ("anthropic", os.getenv("ANTHROPIC_API_KEY")),
        ("gemini", os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")),
    ]
    if provider:
        want = infer_llm_provider("", explicit=provider)
        for name, val in candidates:
            if name == want and val:
                return name, val
        return want, None
    for name, val in candidates:
        if val:
            return name, val
    return None, None


def resolve_own_llm_key(
    *,
    provided_key: Optional[str],
    provided_provider: Optional[str],
    yes: bool,
    ask: AskFn,
    secret_ask: AskFn,
) -> Tuple[str, str]:
    """Require a user-owned LLM key. Évariste does not bundle one."""
    key = (provided_key or "").strip()
    if not key:
        env_prov, env_key = llm_key_from_env(provided_provider)
        if env_key:
            key = env_key.strip()
            if yes:
                return infer_llm_provider(key, provided_provider or env_prov), key
    if key:
        return infer_llm_provider(key, provided_provider), key
    if yes:
        raise SandboxError(BYOK_ERROR)
    print(
        "Évariste does not ship an LLM API key — bring your own "
        "(OpenAI, Anthropic, or Gemini).",
        file=sys.stderr,
    )
    provider = _ask(
        "Which LLM provider? openai / anthropic / gemini",
        "openai",
        ask,
    )
    key = secret_ask(
        "Paste YOUR LLM API key (hidden). We never ship one"
    ).strip()
    if len(key) < 16:
        raise SandboxError(
            "that does not look like an API key. Bring your own key "
            "(OpenAI sk-…, Anthropic sk-ant-…, or Gemini)."
        )
    return infer_llm_provider(key, provided_provider or provider), key


def _ask(prompt: str, default: Optional[str], ask: AskFn) -> str:
    suffix = f" [{default}]" if default else ""
    raw = ask(f"{prompt}{suffix}: ").strip()
    return raw or (default or "")


def interview(
    *,
    handle: Optional[str],
    repos: List[str],
    branch: Optional[str],
    yes: bool,
    ask: AskFn = input,
    secret_ask: Optional[AskFn] = None,
    llm_api_key: Optional[str] = None,
    llm_provider: Optional[str] = None,
) -> InterviewAnswers:
    """Ask the few questions a product manager needs to answer.

    ``--yes`` plus flags skips prompts (scripts / Cursor command).
    The LLM key is always required — Évariste never ships one.
    """
    default_handle = slugify_handle(
        handle or os.environ.get("USER") or os.environ.get("USERNAME") or "pm"
    )
    if yes:
        handle = slugify_handle(handle or default_handle)
    else:
        handle = slugify_handle(_ask(
            "What should we call you? (used in the git branch name)",
            default_handle, ask,
        ))

    if not repos:
        if yes:
            raise SandboxError("--yes requires at least one --repo")
        cwd_hint = str(Path.cwd())
        raw = _ask(
            "Which repos? Comma-separated paths "
            "(example: ~/Desktop/webapp)",
            cwd_hint if is_git_repo(Path.cwd()) else None,
            ask,
        )
        repos = [p.strip() for p in raw.split(",") if p.strip()]
    if not repos:
        raise SandboxError("need at least one repo path")

    default_branch = branch or default_branch_name(handle)
    if yes:
        branch = branch or default_branch
    else:
        branch = _ask("Sandbox branch name", default_branch, ask)

    provider, key = resolve_own_llm_key(
        provided_key=llm_api_key,
        provided_provider=llm_provider,
        yes=yes,
        ask=ask,
        secret_ask=secret_ask or (lambda p: getpass.getpass(p + ": ")),
    )
    return InterviewAnswers(
        handle=handle,
        repos=repos,
        branch=branch,
        llm_provider=provider,
        llm_api_key=key,
    )


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #

def productmanager_main(argv: Optional[List[str]] = None) -> int:
    # Entry point reached only via ``evariste chat pm <subcmd>`` since
    # the Oct 2026 fold.  prog= still reads "evariste chat pm" so
    # --help shows the exact invocation users should type.
    parser = argparse.ArgumentParser(
        prog="evariste chat pm",
        description=(
            "Product-manager sandbox: isolated git branches, local Docker "
            "deploys, never a production database. Bring your own LLM "
            "API key — Évariste never ships one."
        ),
    )
    sub = parser.add_subparsers(dest="cmd")

    p_start = sub.add_parser(
        "start",
        help="Ask a few questions, create branches, deploy Docker locally.",
    )
    p_start.add_argument("--handle", help="Your name/handle for branch names.")
    p_start.add_argument(
        "--repo", action="append", default=[], dest="repos",
        help="Repo path (repeatable). Example: --repo ~/Desktop/webapp",
    )
    p_start.add_argument("--branch", help="Override branch (must start with pm/).")
    p_start.add_argument(
        "--yes", "-y", action="store_true",
        help="Do not prompt; require --handle and --repo.",
    )
    p_start.add_argument(
        "--no-docker", action="store_true",
        help="Skip Docker (still creates branches + a local gateway).",
    )
    p_start.add_argument(
        "--docker-gateway", action="store_true",
        help="Also run the Évariste gateway itself in Docker.",
    )
    p_start.add_argument("--evariste-root", help="Évariste checkout (for Docker gateway).")
    p_start.add_argument("--gateway-port", type=int, default=18080)
    p_start.add_argument("--db-port", type=int, default=15432)
    p_start.add_argument(
        "--llm-api-key",
        help=(
            "Your LLM API key (OpenAI / Anthropic / Gemini). "
            "Required: Évariste never ships one. If omitted, prompts "
            "hidden, or reads OPENAI_API_KEY / ANTHROPIC_API_KEY / "
            "GOOGLE_API_KEY."
        ),
    )
    p_start.add_argument(
        "--llm-provider",
        choices=LLM_PROVIDERS,
        help="LLM provider for the key. Inferred from the key prefix if omitted.",
    )

    sub.add_parser("status", help="Show the current sandbox.")
    p_diff = sub.add_parser(
        "diff", help="Show git modifications across sandbox repos.",
    )
    p_diff.add_argument("--repo", dest="repo_name", help="Limit to one repo name.")

    p_run = sub.add_parser(
        "run",
        help="Run a command in a sandbox repo (prod DB env stripped).",
    )
    p_run.add_argument("--repo", dest="repo_name", help="Repo name (default: the only one).")
    p_run.add_argument(
        "command", nargs=argparse.REMAINDER,
        help="Command after `--`, e.g. `run --repo webapp -- npm test`.",
    )

    sub.add_parser("stop", help="Stop local Docker / gateway. Branches stay.")

    args = parser.parse_args(argv)
    cmd = args.cmd or "start"
    try:
        if cmd == "start":
            return _cmd_start(args)
        if cmd == "status":
            return _cmd_status()
        if cmd == "diff":
            return _cmd_diff(args.repo_name)
        if cmd == "run":
            return _cmd_run(args)
        if cmd == "stop":
            stop_sandbox()
            print("evariste pm: sandbox stopped. Branches are unchanged.")
            return 0
        parser.print_help()
        return 2
    except SandboxError as e:
        print(f"evariste productmanager: {e}", file=sys.stderr)
        return 2


def _cmd_start(args: argparse.Namespace) -> int:
    print(
        "Évariste product-manager sandbox\n"
        "  • bring your own LLM API key (we never ship one)\n"
        "  • creates a pm/… git branch in each repo\n"
        "  • deploys those apps with Docker on this machine\n"
        "  • uses a local Postgres — never the production database\n"
        "  • runs a local Évariste gateway (isolated SQLite)\n",
        file=sys.stderr,
    )
    if args.yes and not args.repos:
        raise SandboxError("--yes requires at least one --repo")
    answers = interview(
        handle=args.handle,
        repos=list(args.repos or []),
        branch=args.branch,
        yes=args.yes,
        llm_api_key=getattr(args, "llm_api_key", None),
        llm_provider=getattr(args, "llm_provider", None),
    )
    handle, repos, branch = answers.handle, answers.repos, answers.branch
    if not args.no_docker:
        confirm = "y" if args.yes else _ask(
            "Deploy with Docker locally (local DB only, never production)?",
            "Y",
            input,
        )
        use_docker = confirm.lower() not in ("n", "no")
    else:
        use_docker = False

    session = build_session(
        handle=handle,
        repo_paths=repos,
        branch=branch,
        gateway_port=args.gateway_port,
        db_port=args.db_port,
        docker_gateway=bool(args.docker_gateway),
        evariste_root=args.evariste_root,
    )
    apply_branches(session)
    start_sandbox(
        session,
        use_docker=use_docker,
        llm_api_key=answers.llm_api_key,
        llm_provider=answers.llm_provider,
    )
    print(format_status(session))
    print(
        "\nOpen the workspace in Cursor, restart MCP, then:\n"
        "  evariste productmanager diff\n"
        "  evariste chat --productmanager\n"
        "Slash command in Cursor: /productmanager\n",
        file=sys.stderr,
    )
    return 0


def _cmd_status() -> int:
    session = load_session()
    if session is None:
        print("no sandbox session. Run `evariste productmanager start`.")
        return 1
    print(format_status(session))
    return 0


def _cmd_diff(repo_name: Optional[str]) -> int:
    session = load_session()
    if session is None:
        raise SandboxError("no sandbox session — run start first")
    print(format_diffs(session, repo_name), end="")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    session = load_session()
    if session is None:
        raise SandboxError("no sandbox session — run start first")
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise SandboxError("pass a command after `--`, e.g. `-- pytest -q`")
    repo_name = args.repo_name
    if not repo_name:
        if len(session.repos) == 1:
            repo_name = session.repos[0].name
        else:
            raise SandboxError("pass --repo NAME")
    return run_in_repo(session, repo_name, command)
