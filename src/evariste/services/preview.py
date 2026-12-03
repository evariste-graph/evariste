"""Run the edited apps on localhost and proxy them through the gateway.

A chat turn writes into the persistent checkout. Vite / Angular /
``dotnet watch`` then pick the files up (poll on the Fly machine,
native watch on a laptop). The dashboard iframes
``/user/projects/{id}/live/``.

Processes are in-memory on this Fly machine. A restart forgets
PIDs; the next Start button launches them again against the same
checkout.
"""
from __future__ import annotations

import json
import logging
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

log = logging.getLogger(__name__)

_LOCK = threading.Lock()
_SESSIONS: Dict[Tuple[str, str], "PreviewSession"] = {}
# Why the last preview of a project stopped, one line per repo.
_FAILURES: Dict[Tuple[str, str], List[str]] = {}
# Projects whose preview was started in this server boot; used to auto-resume
# previews killed by a deploy (container restart) exactly once per boot.
_STARTED_THIS_BOOT: set[Tuple[str, str]] = set()
_NEXT_PORT = 19000
# Ports claimed for a Live app from pick until that app is stopped. Angular
# binds only after a long compile — without this, a second launch can grab
# the same port and die with "Port N is already in use".
_RESERVED_PORTS: Set[int] = set()


def _active_marker(tenant_id: str, project_id: str) -> Path:
    from evariste.services.repo_workspace import project_dir

    return project_dir(tenant_id, project_id) / ".evariste-preview-active.json"


def _mark_active(tenant_id: str, project_id: str) -> None:
    _STARTED_THIS_BOOT.add((tenant_id, project_id))
    try:
        marker = _active_marker(tenant_id, project_id)
        if marker.parent.is_dir():
            marker.write_text(
                json.dumps({"tenant_id": tenant_id, "project_id": project_id}),
                encoding="utf-8",
            )
    except OSError:
        pass


def _clear_active(tenant_id: str, project_id: str) -> None:
    try:
        marker = _active_marker(tenant_id, project_id)
        if marker.is_file():
            marker.unlink()
    except OSError:
        pass


def resume_if_killed_by_deploy(
    store: Any,
    tenant_id: str,
    project_id: str,
) -> Optional["PreviewSession"]:
    """If a deploy restarted the server while this project's Live preview was
    running, relaunch it automatically on first access."""
    key = (tenant_id, project_id)
    with _LOCK:
        if key in _STARTED_THIS_BOOT:
            return _SESSIONS.get(key)
        marker = _active_marker(tenant_id, project_id)
        if not marker.is_file():
            return None
        _STARTED_THIS_BOOT.add(key)
    try:
        from evariste.services.project_graph import graph_with_memory
        from evariste.services.repo_workspace import ensure_workspace
        from evariste.services.views import start_live

        ws = ensure_workspace(tenant_id=tenant_id, project_id=project_id, store=store)
        if ws is None:
            return None
        graph, *_ = graph_with_memory(store, tenant_id, project_id)
        start_live(ws, store, tenant_id, project_id, graph)
        return current(tenant_id, project_id)
    except Exception:
        log.warning("auto-resume preview after deploy failed for %s", project_id, exc_info=True)
        return None


# Flutter apps run as their web build, shown in a phone frame: Flutter's dev
# server needs websockets and minute-long first compiles the Live proxy does
# not carry, so they are built, then served.
MOBILE_KINDS = ("flutter",)
# Expo apps run natively: Metro on the server behind Expo's tunnel, opened
# in Expo Go on a phone (QR code) or in the iOS Simulator (``evariste sim``).
NATIVE_KINDS = ("expo",)
FRONTEND_KINDS = ("angular", "vite", "node") + MOBILE_KINDS
# Where the frontends' API calls arrive: ``{public_base}_api/{port}/{path}``.
API_SEGMENT = "_api"


@dataclass
class PreviewService:
    repo: str
    kind: str
    port: int
    pid: int
    cwd: str
    cmd: List[str]
    # Frontends: the public path the dev server serves under; the proxy
    # forwards with it, since the server was started with it.
    base: str = ""
    # Backends: the routes the graph found in this repo ("GET /users/{id}"),
    # and the ports its own config runs it on locally.
    routes: List[str] = field(default_factory=list)
    ports: List[int] = field(default_factory=list)
    # The branch and commit the app was started from. Dev servers reload
    # edits, so a later commit on the same branch shows too.
    branch: str = ""
    sha: str = ""
    # When the app's last commit was made: the most recently worked-on
    # frontend is the one Live opens on.
    touched: int = 0
    # An Expo app's ``exp://`` address, once its tunnel answered.
    tunnel: str = ""

    @property
    def frontend(self) -> bool:
        return self.kind in FRONTEND_KINDS

    @property
    def native(self) -> bool:
        return self.kind in NATIVE_KINDS

    @property
    def device(self) -> Optional[str]:
        return "phone" if self.kind in MOBILE_KINDS + NATIVE_KINDS else None

    @property
    def upstream_base(self) -> str:
        """Vite and Angular were started with ``base`` and serve under it; a
        plain ``npm start`` server serves at its root."""
        return self.base if self.kind in ("angular", "vite") else "/"

    @property
    def slug(self) -> str:
        return slug_of(self.repo)


@dataclass
class PreviewSession:
    tenant_id: str
    project_id: str
    public_base: str
    auth_token: str = ""
    services: List[PreviewService] = field(default_factory=list)
    processes: List[subprocess.Popen] = field(default_factory=list)
    # The environment each app was launched with, by repo: a mobile app is
    # relaunched (rebuilt) with it when changes land.
    envs: Dict[str, Dict[str, str]] = field(default_factory=dict)
    # Language → version from Environment → Runtimes (shared ensure paths).
    runtime_versions: Dict[str, str] = field(default_factory=dict)

    @property
    def frontends(self) -> List[PreviewService]:
        return [s for s in self.services if s.frontend]

    @property
    def backends(self) -> List[PreviewService]:
        return [s for s in self.services if not s.frontend and not s.native]

    @property
    def frontend_port(self) -> Optional[int]:
        fronts = self.frontends
        if fronts:
            return fronts[0].port
        return self.services[0].port if self.services else None


def _git_out(path: Path, args: List[str]) -> str:
    try:
        proc = subprocess.run(["git", *args], cwd=str(path), capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""
    return proc.stdout.strip() if proc.returncode == 0 else ""


def slug_of(repo: str) -> str:
    return re.sub(r"[^a-z0-9-]+", "-", repo.split("/")[-1].lower()).strip("-") or "app"


def routes_by_repo(graph) -> Dict[str, List[str]]:
    """Every endpoint the scan found, grouped by its repo: ``GET /users/{id}``."""
    out: Dict[str, List[str]] = {}
    for node in getattr(graph, "nodes", {}).values():
        if node.kind == "endpoint" and getattr(node, "route", None) and getattr(node, "repo", None):
            out.setdefault(node.repo, []).append(node.route)
    return out


def current(tenant_id: str, project_id: str) -> Optional[PreviewSession]:
    """The running preview, or ``None`` once every process has exited.

    A dev server that crashed on start (missing dependencies, bad
    config) must not leave a link to nothing; its last log line is
    kept for :func:`failures`.
    """
    key = (tenant_id, project_id)
    with _LOCK:
        session = _SESSIONS.get(key)
    if session is None:
        return None
    # Leaders may exit while children (MSBuild / ``dotnet watch`` workers)
    # still build — keep the session until the whole process group is gone.
    if any(proc.poll() is None for proc in session.processes):
        return session
    if any(_pid_alive(svc.pid) for svc in session.services):
        return session
    with _LOCK:
        _SESSIONS.pop(key, None)
        _FAILURES[key] = [
            f"{svc.repo}: {_last_line(Path(svc.cwd) / '.evariste-preview' / 'preview.log')}"
            for svc in session.services
        ]
    return None


def failures(tenant_id: str, project_id: str) -> List[str]:
    with _LOCK:
        return list(_FAILURES.get((tenant_id, project_id), []))


def listening(port: int) -> bool:
    """Whether the dev server accepts connections yet. Its process is up
    long before that: Angular compiles first, for minutes on a big app."""
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def last_log_line(svc: PreviewService) -> str:
    return _last_line(Path(svc.cwd) / ".evariste-preview" / "preview.log")


# Compile / start failures that leave the process alive but not ready
# (``dotnet watch`` waiting for a file change, webpack "Failed to compile", …).
_ERROR_LINE = re.compile(
    r"(error CS\d+|error TS\d+|:\s*error\s|Failed to compile|Build FAILED|"
    r"Compilation failed|npm ERR!|ERROR in\s|Unable to (?:start|bind|load))",
    re.I,
)
_SUCCESS_LINE = re.compile(
    r"(Build succeeded|Compiled successfully|Application started|now listening|"
    r"Local:\s+https?://|ready in\s+\d)",
    re.I,
)
_WAITING_RESTART = "Waiting for a file to change before restarting"


def start_failure(svc: PreviewService) -> Optional[str]:
    """Why a still-alive app is stuck not-ready: a compile/start failure, else None.

    ``dotnet watch`` (and similar) keep the process up after a build error and
    print that they are waiting for a file change — that must not look like
    "starting…". Returns a short multi-line summary of the error.
    """
    lines = log_tail(svc, n=150)
    if not lines:
        return None
    err_idxs = [i for i, ln in enumerate(lines) if _ERROR_LINE.search(ln)]
    waiting = any(_WAITING_RESTART in ln for ln in lines)
    if not err_idxs and not waiting:
        return None
    last_err = err_idxs[-1] if err_idxs else -1
    after = lines[last_err + 1:] if last_err >= 0 else lines
    if any(_SUCCESS_LINE.search(ln) for ln in after):
        return None
    # Waiting with no prior error line: still treat as failed (watch idle after
    # a build that only printed "error:" variants we might have missed).
    if not err_idxs and waiting:
        return lines[-1][:240]
    if not waiting and last_err < 0:
        return None
    # Need a hard error, or the watch-idle marker after one.
    if not waiting and not err_idxs:
        return None
    pick = [lines[i] for i in err_idxs[-5:]]
    if waiting and pick and _WAITING_RESTART not in pick[-1]:
        pick.append(next(ln for ln in reversed(lines) if _WAITING_RESTART in ln))
    return "\n".join(pick)[:600]


def log_path_for(svc: PreviewService) -> Path:
    return Path(svc.cwd) / ".evariste-preview" / "preview.log"


def append_usage_log(svc: PreviewService, line: str) -> None:
    """Append one runtime/usage event to a service's preview log."""
    try:
        path = log_path_for(svc)
        path.parent.mkdir(exist_ok=True)
        with path.open("ab") as f:
            f.write((line.rstrip("\r\n") + "\n").encode("utf-8", errors="replace"))
    except OSError:
        pass


def _last_line(log_path: Path) -> str:
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "exited"
    for line in reversed(lines):
        line = line.strip()
        if line and not line.startswith("at "):
            return line[:240]
    return "exited"


def log_tail(svc: PreviewService, *, n: int = 80) -> List[str]:
    """Last ``n`` non-empty lines of this app's preview log."""
    try:
        lines = log_path_for(svc).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    out = [ln.rstrip() for ln in lines if ln.strip()]
    return out[-n:]


def log_since(svc: PreviewService, offset: int) -> Tuple[List[str], int]:
    """New log lines after byte ``offset``; returns (lines, new_offset)."""
    path = log_path_for(svc)
    try:
        size = path.stat().st_size
    except OSError:
        return [], offset
    if size < offset:
        offset = 0  # truncated / rotated
    if size == offset:
        return [], offset
    try:
        with path.open("rb") as f:
            f.seek(offset)
            raw = f.read()
    except OSError:
        return [], offset
    text = raw.decode("utf-8", errors="replace")
    # Keep a partial trailing line for the next read by not advancing past it.
    if not text.endswith(("\n", "\r")) and "\n" in text:
        keep = text.rfind("\n") + 1
        text, raw = text[:keep], raw[:keep]
    lines = [ln.rstrip("\r") for ln in text.splitlines() if ln.strip()]
    return lines, offset + len(raw)


def by_live_cookie(project_id: str, cookie: str) -> Optional[PreviewSession]:
    """Resolve an iframe cookie to the running preview for this project.

    Document requests (iframe ``src``, Vite's JS/CSS) cannot send
    ``Authorization``. Start-preview sets an HttpOnly cookie whose
    value is this session's ``auth_token``.
    """
    if not cookie:
        return None
    with _LOCK:
        for (tid, pid), session in _SESSIONS.items():
            if pid == project_id and session.auth_token and session.auth_token == cookie:
                return session
    return None


def stop(tenant_id: str, project_id: str) -> None:
    _clear_active(tenant_id, project_id)
    with _LOCK:
        session = _SESSIONS.pop((tenant_id, project_id), None)
    if session is None:
        return
    # Each app runs in its own process group (``start_new_session``):
    # ``dotnet watch`` and ``npm exec`` leave their real servers running
    # if only the parent is signalled, so the whole group is.
    for proc in session.processes:
        _signal_group(proc, signal.SIGTERM)
    for proc in session.processes:
        try:
            proc.wait(timeout=4)
        except Exception:
            log.debug("preview wait timed out for pid %s", proc.pid)
        _signal_group(proc, signal.SIGKILL)
    for svc in session.services:
        _release_port(svc.port)


def _kill_strays(root: Path, marker: str) -> List[int]:
    """Kill ``marker`` processes still running inside ``root`` from an earlier
    run (they hold ``obj/`` locks the new build waits on). Linux only."""
    proc_dir = Path("/proc")
    if not proc_dir.is_dir():
        return []
    root_s = str(root.resolve())
    killed: List[int] = []
    for entry in proc_dir.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            cwd = os.readlink(entry / "cwd")
            cmd = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if marker in cmd and (cwd == root_s or cwd.startswith(root_s + os.sep)):
            try:
                os.kill(int(entry.name), signal.SIGKILL)
                killed.append(int(entry.name))
            except OSError:
                pass
    if killed:
        log.info("killed %d leftover %s processes in %s", len(killed), marker, root)
    return killed


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):
        return
    except OSError as exc:
        log.debug("preview signal %s to group %s: %s", sig, proc.pid, exc)


# What a dev server needs to find its tools. Everything else in this
# process (Auth0, GitHub, LLM keys, our own database URL) stays out.
_ENV_KEEP = {"PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "LANG", "TZ", "TMPDIR",
             "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE"}
_ENV_KEEP_PREFIX = ("LC_", "NODE_", "NPM_", "NVM_", "DOTNET_", "NUGET_", "PYTHON", "PIP_",
                    "VIRTUAL_ENV", "UV_", "COREPACK_", "FLUTTER_", "PUB_")


def child_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """A minimal environment plus ``extra`` (the project's test database)."""
    env = {k: v for k, v in os.environ.items()
           if k in _ENV_KEEP or k.startswith(_ENV_KEEP_PREFIX)}
    env.update(extra or {})
    return env


def _spec_for(
    name: str,
    path: Path,
    public_base: str,
    recipes: Optional[Dict[str, Any]] = None,
) -> Optional["_Spec"]:
    """Hardcoded recipe for this repo when present; else ``detect``."""
    if recipes and name in recipes:
        from evariste.services.preview_recipes import Recipe, to_spec
        raw = recipes[name]
        recipe = raw if hasattr(raw, "cmd") else Recipe.from_dict(raw)
        if recipe is not None:
            return to_spec(recipe, public_base)
    return detect(path, public_base)


def start(
    *,
    tenant_id: str,
    project_id: str,
    repos: List[Tuple[str, Path]],
    public_base: str,
    env: Optional[Dict[str, str]] = None,
    routes: Optional[Dict[str, List[str]]] = None,
    branches: Optional[Dict[str, str]] = None,
    recipes: Optional[Dict[str, Any]] = None,
    repo_env: Optional[Dict[str, Dict[str, str]]] = None,
    runtime_versions: Optional[Dict[str, str]] = None,
) -> PreviewSession:
    """Launch one process per app (recipe, else detect). Idempotent: all up → return it.

    If Live is already running but only some apps were started (a newbie
    pressed Run on the frontend alone), start the missing ones instead of
    returning early — otherwise the iframe loads and every ``/_api/0/…``
    call 502s with "no backend in this preview serves …" (issue
    EVARISTE-API-5).

    With several frontends each is served under ``{public_base}{slug}/``;
    a single one keeps ``public_base``. ``routes`` (repo → the routes the
    graph found in it) lets the proxy send each API call to the backend
    that serves it. ``env`` is added to a minimal environment; the
    server's own variables are never passed down. ``repo_env`` adds one
    repo's own on top (the test databases bound to it). ``recipes`` are
    per-repo hardcoded launch commands (Cursor-inferred + URL-tested)."""
    base_root = public_base if public_base.endswith("/") else public_base + "/"
    found = [(name, path, _spec_for(name, path, base_root, recipes)) for name, path in repos]
    wanted = [name for name, _path, spec in found if spec is not None]

    existing = current(tenant_id, project_id)
    if existing is not None and existing.services:
        alive = [s for s in existing.services if _pid_alive(s.pid)]
        running = {s.repo for s in alive}
        # Restart only what died or was never started. Stopping every app
        # because one crashed used to relaunch the whole preview.
        dead = [s.repo for s in existing.services if s.repo not in running]
        missing = [n for n in wanted if n not in {s.repo for s in existing.services}]
        to_run = list(dict.fromkeys([*dead, *missing]))
        if not to_run:
            return existing
        run(
            tenant_id=tenant_id, project_id=project_id, repos=repos,
            only=to_run, public_base=public_base, env=env,
            routes=routes, branches=branches, recipes=recipes, repo_env=repo_env,
            runtime_versions=runtime_versions,
        )
        return current(tenant_id, project_id) or existing
    with _LOCK:
        _FAILURES.pop((tenant_id, project_id), None)
    session = PreviewSession(
        tenant_id=tenant_id,
        project_id=project_id,
        public_base=public_base,
        auth_token=secrets.token_urlsafe(32),
        runtime_versions=dict(runtime_versions or {}),
    )
    # What the repos commit for development, shared by every app (a backend
    # verifies the tokens of the frontend's auth key); the team's own wins.
    from evariste.services import live_urls as _lu
    from evariste.services.environment import repo_default_env

    committed: Dict[str, str] = {}
    repo_defaults: Dict[str, Dict[str, str]] = {}
    for _name, path in repos:
        defs = repo_default_env(path)
        repo_defaults[_name] = defs
        committed.update(defs)
        committed.update(declared_env(path))
    env = {**committed, **(env or {})}
    many_fronts = sum(1 for _n, _p, s in found if s is not None and s.kind in FRONTEND_KINDS) > 1
    # Point URL env vars at sibling Live processes (prod/localhost → Live port or /p/hash/slug/).
    _ports = _lu.planned_ports(
        project_id,
        [(n, s) for n, _p, s in found if s is not None],
        recipes,
    )
    abs_root = f"{_lu.public_origin()}{base_root}" if _lu.public_origin() and base_root.startswith("/") else base_root
    _svc_plan = _lu.plan_services(
        [
            {
                "repo": n,
                "kind": s.kind,
                "role": "frontend" if s.kind in FRONTEND_KINDS else "backend",
                "dev_ports": declared_ports(_p),
            }
            for n, _p, s in found if s is not None
        ],
        ports=_ports,
        public_root=abs_root,
        many_fronts=many_fronts,
    )
    _lu.attach_hosts(_svc_plan, env)
    # Launch frontends first so the UI dev server starts compiling immediately
    # before heavy backend restores (NuGet / pip) contend for disk and CPU.
    ordered_found = sorted(
        found,
        key=lambda item: (item[2] is None or item[2].kind not in FRONTEND_KINDS),
    )
    for name, path, spec in ordered_found:
        if spec is None:
            continue
        base = ""
        if spec.kind in FRONTEND_KINDS:
            base = f"{base_root}{slug_of(name)}/" if many_fronts else base_root
            # Recipes already bake ``{base}``; only re-detect when no recipe.
            if not (recipes and name in recipes):
                spec = detect(path, base) or spec
            else:
                spec = _spec_for(name, path, base, recipes) or spec
        merged = {**repo_defaults.get(name, {}), **env, **(repo_env or {}).get(name, {})}
        merged = _lu.rewrite_env(merged, _svc_plan, for_repo=name)
        svc = _launch(session, name, path, spec, base, merged,
                      routes=list((routes or {}).get(name, [])),
                      branch=(branches or {}).get(name),
                      port=_ports.get(name))
        if svc is not None:
            session.services.append(svc)
    # Frontends first, the latest worked-on first: it is what Live shows.
    session.services.sort(key=lambda s: (not s.frontend, -s.touched))
    with _LOCK:
        _SESSIONS[(tenant_id, project_id)] = session
    if session.services:
        _mark_active(tenant_id, project_id)
    return session


def running_projects(tenant_id: str) -> List[str]:
    """The account's projects with a live preview up."""
    with _LOCK:
        keys = [k for k in _SESSIONS if k[0] == tenant_id]
    return [p for t, p in keys if current(t, p) is not None]


def run(
    *,
    tenant_id: str,
    project_id: str,
    repos: List[Tuple[str, Path]],
    only: List[str],
    public_base: str,
    env: Optional[Dict[str, str]] = None,
    routes: Optional[Dict[str, List[str]]] = None,
    branches: Optional[Dict[str, str]] = None,
    recipes: Optional[Dict[str, Any]] = None,
    repo_env: Optional[Dict[str, Dict[str, str]]] = None,
    runtime_versions: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Start the apps of the ``only`` repos, or restart them if they run,
    leaving the preview's other apps as they are. A preview that is not
    running starts with just these. ``repos`` is every repo Live reads, so
    a frontend gets the same path a full start would give it. Returns one
    line per repo it could not run, saying why."""
    base_root = public_base if public_base.endswith("/") else public_base + "/"
    from evariste.services import live_urls as _lu
    from evariste.services.environment import repo_default_env

    committed: Dict[str, str] = {}
    repo_defaults: Dict[str, Dict[str, str]] = {}
    for _name, path in repos:
        defs = repo_default_env(path)
        repo_defaults[_name] = defs
        committed.update(defs)
        committed.update(declared_env(path))
    env = {**committed, **(env or {})}
    found = {name: (path, _spec_for(name, path, base_root, recipes)) for name, path in repos}
    many_fronts = sum(1 for _p, s in found.values() if s is not None and s.kind in FRONTEND_KINDS) > 1
    _ports = _lu.planned_ports(
        project_id,
        [(n, s) for n, (_p, s) in found.items() if s is not None],
        recipes,
    )
    abs_root = f"{_lu.public_origin()}{base_root}" if _lu.public_origin() and base_root.startswith("/") else base_root
    _svc_plan = _lu.plan_services(
        [
            {
                "repo": n,
                "kind": s.kind,
                "role": "frontend" if s.kind in FRONTEND_KINDS else "backend",
                "dev_ports": declared_ports(_p),
            }
            for n, (_p, s) in found.items() if s is not None
        ],
        ports=_ports,
        public_root=abs_root,
        many_fronts=many_fronts,
    )
    _lu.attach_hosts(_svc_plan, env)
    session = current(tenant_id, project_id)
    if session is None:
        session = PreviewSession(tenant_id=tenant_id, project_id=project_id,
                                 public_base=public_base, auth_token=secrets.token_urlsafe(32),
                                 runtime_versions=dict(runtime_versions or {}))
    elif runtime_versions:
        session.runtime_versions.update(runtime_versions)
    with _LOCK:
        _FAILURES.pop((tenant_id, project_id), None)
    problems: List[str] = []
    for name in only:
        if name not in found:
            problems.append(f"{name}: not in this project's Live view")
            continue
        path, spec = found[name]
        if spec is None:
            problems.append(f"{name}: Évariste found nothing it knows how to run (a Vite, Angular, "
                            "npm start, FastAPI, .NET, Expo or Flutter app)")
            continue
        base = ""
        if spec.kind in FRONTEND_KINDS:
            base = f"{base_root}{slug_of(name)}/" if many_fronts else base_root
            if not (recipes and name in recipes):
                spec = detect(path, base) or spec
            else:
                spec = _spec_for(name, path, base, recipes) or spec
        old = next((s for s in session.services if s.repo == name), None)
        if old is not None:
            _end(session, old)
            session.services.remove(old)
        merged = {**repo_defaults.get(name, {}), **env, **(repo_env or {}).get(name, {})}
        merged = _lu.rewrite_env(merged, _svc_plan, for_repo=name)
        svc = _launch(session, name, path, spec, base, merged,
                      routes=list((routes or {}).get(name, [])),
                      branch=(branches or {}).get(name),
                      port=(old.port if old is not None else None) or _ports.get(name))
        if svc is None:
            problems.append(f"{name}: the {spec.kind} tools are not installed on this server")
            continue
        session.services.append(svc)
    session.services.sort(key=lambda s: (not s.frontend, -s.touched))
    with _LOCK:
        _SESSIONS[(tenant_id, project_id)] = session
    if session.services:
        _mark_active(tenant_id, project_id)
    return problems


def stop_apps(tenant_id: str, project_id: str, repos: List[str]) -> None:
    """Stop these repos' apps; the preview ends with its last app."""
    session = current(tenant_id, project_id)
    if session is None:
        return
    for svc in [s for s in session.services if s.repo in repos]:
        _end(session, svc)
        session.services.remove(svc)
    if not session.services:
        stop(tenant_id, project_id)


def _end(session: PreviewSession, svc: PreviewService) -> None:
    """Stop one app's process group (see :func:`stop`)."""
    for proc in [p for p in session.processes if p.pid == svc.pid]:
        _signal_group(proc, signal.SIGTERM)
        try:
            proc.wait(timeout=4)
        except Exception:
            log.debug("preview wait timed out for pid %s", proc.pid)
        _signal_group(proc, signal.SIGKILL)
        if proc in session.processes:
            session.processes.remove(proc)
    _release_port(svc.port)


def _launch(session: PreviewSession, name: str, path: Path, spec: "_Spec", base: str,
            env: Dict[str, str], *, routes: List[str], branch: Optional[str],
            port: Optional[int] = None) -> Optional[PreviewService]:
    """Start one app's process on its fixed port; None when its binary is missing."""
    if spec.kind in MOBILE_KINDS:
        prepare_mobile(path, spec.kind)
    if spec.kind in NATIVE_KINDS:
        _drop_web_config(path)
    if spec.kind == "dotnet":
        _kill_strays(path, "dotnet")
    if spec.kind in ("angular", "vite", "node"):
        # Leftover dev servers in this checkout (evict before port reservation).
        _kill_strays(path, "ng serve")
        _kill_strays(path, "vite")
    if spec.kind == "python":
        _kill_strays(path, "uvicorn")
    if spec.kind == "expo":
        _kill_strays(path, "expo")
    pinned = port or spec.port
    if pinned:
        _evict_port(int(pinned))
        port = int(pinned) if _reserve_port(int(pinned)) else _alloc_port()
    else:
        port = _alloc_port()
    cmd = with_install(path, spec.cmd_for(port, base=base or "/"))
    log_dir = path / ".evariste-preview"
    log_dir.mkdir(exist_ok=True)
    log_file = open(log_dir / "preview.log", "wb", buffering=0)
    proc_env = child_env(env)
    lang = {"dotnet": "dotnet", "python": "python", "flutter": "flutter",
            "vite": "node", "angular": "node", "expo": "node", "node": "node"}.get(spec.kind)
    if lang:
        try:
            from evariste.services import runtimes as rt
            ver = (session.runtime_versions.get(lang)
                   or rt.detect_in([path]).get(lang)
                   or rt.LANGUAGES[lang]["default"])
            _, sdk_env = rt.ensure(lang, ver)
            proc_env = rt.merge_env(proc_env, sdk_env)
        except Exception as exc:
            log.warning("runtime ensure %s failed for %s: %s", lang, name, exc)
    proc_env["PORT"] = str(port)
    proc_env["PYTHONUNBUFFERED"] = "1"
    proc_env["ASPNETCORE_URLS"] = f"http://127.0.0.1:{port}"
    proc_env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
    proc_env["DOTNET_NOLOGO"] = "1"
    # A reused MSBuild node outlives the app that started it and serves the
    # next app's build; stopping that first app kills the node mid-build and
    # the other one waits forever at "Determining projects to restore".
    proc_env["MSBUILDDISABLENODEREUSE"] = "1"
    proc_env["DOTNET_CLI_USE_MSBUILD_SERVER"] = "0"
    proc_env.setdefault("DOTNET_gcServer", "0")
    proc_env.setdefault("DOTNET_GCHeapHardLimitPercent", "20")
    if spec.kind in ("angular", "vite", "node", "expo"):
        proc_env.setdefault("NODE_OPTIONS", "--max-old-space-size=768")
    # On the data volume, so a deploy does not wipe every restored package.
    proc_env.setdefault("NUGET_PACKAGES", str(tools_dir() / "nuget"))
    # The app is seen in Live, never in a tab of the machine's browser:
    # ``BROWSER`` for Node tools, the other for a launch profile's
    # ``launchBrowser`` (Swagger) under ``dotnet watch``.
    proc_env["BROWSER"] = "none"
    proc_env["DOTNET_WATCH_SUPPRESS_LAUNCH_BROWSER"] = "1"
    if spec.kind in MOBILE_KINDS:
        # Read by the app config Évariste writes: the web build's paths
        # start with the Live path the proxy serves it under.
        proc_env["EVARISTE_BASE_URL"] = base.rstrip("/")
        proc_env["CI"] = "1"  # no prompts: nobody answers them
    if spec.kind in MOBILE_KINDS + NATIVE_KINDS:
        proc_env["EXPO_NO_TELEMETRY"] = "1"
    # No ``CI`` for Metro: it would stop watching, and edits would not
    # reach the phone. Without a terminal it asks nothing anyway.
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(path if spec.cwd is None else path / spec.cwd),
            env=proc_env,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        log.warning("preview binary missing for %s: %s", name, exc)
        log_file.close()
        _release_port(port)
        return None
    except Exception:
        log_file.close()
        _release_port(port)
        raise
    # Installs and builds yield the shared CPUs to the server answering the UI.
    try:
        os.setpriority(os.PRIO_PGRP, proc.pid, 10)
    except (OSError, AttributeError):
        pass
    session.processes.append(proc)
    session.envs[name] = dict(env)
    # Port stays in ``_RESERVED_PORTS`` until ``_end`` / ``stop`` — Angular
    # only binds after compile, so the reservation must outlive spawn.
    return PreviewService(
        repo=name,
        kind=spec.kind,
        port=port,
        pid=proc.pid,
        cwd=str(path),
        cmd=cmd,
        base=base,
        routes=routes,
        ports=declared_ports(path),
        branch=branch or _git_out(path, ["rev-parse", "--abbrev-ref", "HEAD"]),
        sha=_git_out(path, ["rev-parse", "HEAD"]),
        touched=int(_git_out(path, ["log", "-1", "--format=%ct"]) or 0),
    )


_DEP_FILES = frozenset({
    "package.json", "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
    "requirements.txt", "pyproject.toml", "uv.lock", "poetry.lock", "pubspec.yaml",
})
_CONFIG_FILES = frozenset({
    "vite.config.ts", "vite.config.js", "vite.config.mts", "vite.config.mjs",
    "tsconfig.json", "angular.json", "app.json", "app.config.js", "app.config.ts",
})


def _needs_reinstall(files: List[str]) -> bool:
    return any(Path(f).name in _DEP_FILES for f in files)


def _needs_restart(files: List[str]) -> bool:
    return any(
        Path(f).name in _DEP_FILES
        or Path(f).name in _CONFIG_FILES
        or Path(f).name.startswith(".env")
        for f in files
    )


def _clear_install_markers(root: Path) -> None:
    """Drop install markers so ``with_install`` / ``_with_python_env`` runs
    ``npm install`` or ``pip install`` on the relaunched process."""
    modules = root / "node_modules"
    if modules.is_dir():
        for mark in _INSTALL_MARKS:
            try:
                (modules / mark).unlink(missing_ok=True)
            except OSError:
                pass
    try:
        (root / _OWN_VENV / _VENV_READY).unlink(missing_ok=True)
    except OSError:
        pass


def _replace_service(
    session: PreviewSession, old: PreviewService, fresh: PreviewService,
) -> None:
    """Swap ``old`` for ``fresh`` in ``session.services``.

    ``_launch`` calls ``_evict_port(svc.port)`` which removes ``old`` from
    ``session.services`` before returning ``fresh``; a concurrent ``stop`` /
    ``stop_repos`` can also shrink ``session.services``. Replacing by identity
    or repo name (and appending when ``old`` was already removed) avoids both
    ``IndexError`` and overwriting a sibling service's slot.
    """
    with _LOCK:
        for idx, existing in enumerate(session.services):
            if existing is old or existing.repo == fresh.repo:
                session.services[idx] = fresh
                return
        session.services.append(fresh)


def sync_after_edit(
    tenant_id: str,
    project_id: str,
    *,
    changed_files: Optional[Dict[str, List[str]]] = None,
    routes: Optional[Dict[str, List[str]]] = None,
    branches: Optional[Dict[str, str]] = None,
    env: Optional[Dict[str, str]] = None,
) -> int:
    """Refresh a running preview after chat edits land.

    - Pure source edits on a hot-reload dev server (``uvicorn --reload``,
      ``vite``, ``ng serve``, ``dotnet watch``): keep the process running
      so it hot-reloads in place; only refresh ``routes``, ``sha``,
      ``branch``, and ``touched``.
    - Dependency changes (``package.json``, ``pyproject.toml``,
      ``requirements.txt``), build-config / ``.env`` changes, mobile web
      builds, or a crashed process: clear install markers if dependencies
      changed and relaunch only the affected repo on its same port.
    """
    session = current(tenant_id, project_id)
    if session is None:
        return 0
    changed = changed_files or {}
    restarted = 0
    for svc in list(session.services):
        if current(tenant_id, project_id) is not session:
            break
        path = Path(svc.cwd)
        repo_files = changed.get(svc.repo) or []
        if routes is not None and svc.repo in routes:
            svc.routes = list(routes[svc.repo])
        if branches is not None and branches.get(svc.repo):
            svc.branch = branches[svc.repo]
        sha = _git_out(path, ["rev-parse", "HEAD"])
        if sha:
            svc.sha = sha
        touched = int(_git_out(path, ["log", "-1", "--format=%ct"]) or 0)
        if touched:
            svc.touched = touched
        alive = _pid_alive(svc.pid)
        reinstall = _needs_reinstall(repo_files)
        restart = (
            not alive
            or (svc.kind in MOBILE_KINDS and bool(repo_files))
            or _needs_restart(repo_files)
        )
        if not restart:
            continue
        if reinstall:
            _clear_install_markers(path)
        _end(session, svc)
        spec = detect(path, svc.base)
        if spec is None:
            continue
        merged_env = {**session.envs.get(svc.repo, {}), **(env or {})}
        fresh = _launch(
            session, svc.repo, path, spec, svc.base, merged_env,
            routes=svc.routes, branch=svc.branch, port=svc.port,
        )
        if fresh is not None:
            _replace_service(session, svc, fresh)
            restarted += 1
    session.services.sort(key=lambda s: (not s.frontend, -s.touched))
    return restarted


def reapply_env(
    tenant_id: str,
    project_id: str,
    env: Optional[Dict[str, str]],
    recipes: Optional[Dict[str, Any]] = None,
) -> int:
    """Relaunch every Live process with a new env (same ports).

    Child processes only see env at spawn time — sealing credentials after
    Start would otherwise leave the old ConnectionStrings in memory.
    """
    session = current(tenant_id, project_id)
    if session is None or not session.services:
        return 0
    from evariste.services import live_urls as _lu
    from evariste.services.environment import repo_default_env

    raw_base = session.public_base or ""
    abs_root = f"{_lu.public_origin()}{raw_base}" if _lu.public_origin() and raw_base.startswith("/") else raw_base
    _svc_plan = _lu.services_for_session(session.services, public_root=abs_root)
    bag = dict(env or {})
    for svc in session.services:
        bag.update(repo_default_env(Path(svc.cwd)))
        bag.update(declared_env(Path(svc.cwd)))
    _lu.attach_hosts(_svc_plan, bag)
    restarted = 0
    for svc in list(session.services):
        if current(tenant_id, project_id) is not session:
            break
        path = Path(svc.cwd)
        _end(session, svc)
        spec = _spec_for(svc.repo, path, svc.base or "/", recipes) or detect(path, svc.base)
        if spec is None:
            continue
        committed = {**repo_default_env(path), **declared_env(path)}
        merged = {**committed, **(env or {})}
        merged = _lu.rewrite_env(merged, _svc_plan, for_repo=svc.repo)
        fresh = _launch(
            session, svc.repo, path, spec, svc.base, merged,
            routes=svc.routes, branch=svc.branch, port=svc.port,
        )
        if fresh is not None:
            _replace_service(session, svc, fresh)
            restarted += 1
    session.services.sort(key=lambda s: (not s.frontend, -s.touched))
    return restarted


def rebuild_mobile(tenant_id: str, project_id: str,
                   recipes: Optional[Dict[str, Any]] = None) -> int:
    """Rebuild the running preview's mobile apps, which serve a build and
    do not reload edits. Each keeps its port, so its Live URL holds.
    Returns how many were relaunched."""
    session = current(tenant_id, project_id)
    if session is None:
        return 0
    done = 0
    for svc in list(session.services):
        if current(tenant_id, project_id) is not session:
            break
        if svc.kind not in MOBILE_KINDS:
            continue
        _end(session, svc)
        path = Path(svc.cwd)
        spec = _spec_for(svc.repo, path, svc.base or "/", recipes) or detect(path, svc.base)
        if spec is None:
            continue
        fresh = _launch(session, svc.repo, path, spec, svc.base, session.envs.get(svc.repo, {}),
                        routes=svc.routes, branch=svc.branch, port=svc.port)
        if fresh is not None:
            _replace_service(session, svc, fresh)
            done += 1
    return done


@dataclass
class _Spec:
    kind: str
    cmd_template: List[str]
    cwd: Optional[str] = None
    port: Optional[int] = None

    def cmd_for(self, port: int, base: str = "") -> List[str]:
        """Fill ``{port}`` and ``{base}``. ``base`` is the Live path this
        frontend is served under (root or ``…/slug/`` when several frontends)."""
        pub = base if not base or base.endswith("/") else base + "/"
        out = []
        for bit in self.cmd_template:
            out.append(bit.replace("{port}", str(port)).replace("{base}", pub or "/"))
        return out


def detect(root: Path, public_base: str) -> Optional[_Spec]:
    """Pick a hot-reload command for this checkout.

    Frontend templates keep the literal ``{base}`` placeholder; :meth:`_Spec.cmd_for`
    (and recipe launch) fill the real Live path so one recipe works for a
    single-app ``/p/{hash}/`` or a multi-app ``/p/{hash}/{slug}/``.
    """
    if (root / "angular.json").is_file() and shutil.which("npx"):
        return _Spec(
            kind="angular",
            cmd_template=[
                "npx", "ng", "serve",
                "--host", "127.0.0.1",
                "--port", "{port}",
                "--poll", "2000",
                "--disable-host-check",
                "--serve-path", "{base}",
            ],
        )
    pkg_path = root / "package.json"
    if pkg_path.is_file() and shutil.which("npx"):
        try:
            pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            log.warning("preview: invalid package.json in %s: %s", root, exc)
            pkg = {}
        deps = {
            **(pkg.get("dependencies") or {}),
            **(pkg.get("devDependencies") or {}),
        }
        if "expo" in deps:
            return _Spec(kind="expo", cmd_template=_expo_cmd())
        if "vite" in deps:
            return _Spec(
                kind="vite",
                cmd_template=[
                    "npx", "vite",
                    "--host", "127.0.0.1",
                    "--port", "{port}",
                    "--base", "{base}",
                ],
            )
        if "start" in (pkg.get("scripts") or {}):
            return _Spec(
                kind="node",
                cmd_template=["npm", "run", "start", "--", "--port", "{port}"],
            )
    if _is_flutter_app(root) and shutil.which("git"):
        return _Spec(kind="flutter", cmd_template=_flutter_cmd())
    asgi = _fastapi_app(root)
    python = _repo_python(root)
    if asgi and python:
        app_dir = ["--app-dir", "src"] if (root / "src").is_dir() else []
        return _Spec(
            kind="python",
            cmd_template=[python, "-m", "uvicorn", asgi, *app_dir,
                          "--host", "127.0.0.1", "--port", "{port}", "--reload"],
        )
    if asgi:
        setup = _with_python_env(root, asgi)
        if setup is not None:
            return _Spec(kind="python", cmd_template=setup)
    web = _web_csproj(root)
    if web is not None:
        # ``dotnet`` comes from Environment → Runtimes via ensure() on PATH.
        return _Spec(
            kind="dotnet",
            cmd_template=[
                "dotnet", "watch", "run",
                "--no-launch-profile",
                "--project", str(web),
                "--urls", "http://127.0.0.1:{port}",
            ],
        )
    return None


# --------------------------------------------------------------------------- #
# Mobile apps: Expo natively (Expo Go), Flutter as its web build              #
# --------------------------------------------------------------------------- #

MOBILE_OUT = ".evariste-preview/web"
# Older Évariste wrote this app config for Expo's web build; a native run
# removes it so the app's own config is the one Metro reads.
_EXPO_CONFIG_MARK = "// Written by Évariste Live"
# Expo's ngrok tunnel needs it; installed beside the app, never saved. (The
# default ``--tunnel`` of recent SDKs wants an Expo login; ngrok does not.)
_EXPO_NGROK = "@expo/ngrok@^4.1.0"
_FLUTTER_REPO = "https://github.com/flutter/flutter.git"


def _serve_cmd(folder: str) -> str:
    return shlex.join([sys.executable, "-m", "evariste.services.spa_serve", folder, "{port}"])


def _expo_cmd() -> List[str]:
    script = (
        f"{{ [ -d node_modules/@expo/ngrok ] || npm install --no-save --no-audit --no-fund {_EXPO_NGROK}; }} && "
        "exec npx expo start --tunnel ngrok --go --port {port}"
    )
    return ["sh", "-c", script]


def _drop_web_config(root: Path) -> None:
    own = root / "app.config.js"
    try:
        if own.is_file() and own.read_text(encoding="utf-8", errors="replace").startswith(_EXPO_CONFIG_MARK):
            own.unlink()
    except OSError:
        log.warning("could not remove %s", own, exc_info=True)


def native_url(svc: PreviewService) -> Optional[str]:
    """The ``exp://`` address Expo Go opens, once the tunnel is up.

    Without a terminal Expo prints no URL; Metro's manifest names the host
    it is reached at, the tunnel's once it is connected."""
    if not svc.native:
        return None
    if svc.tunnel:
        return svc.tunnel
    import httpx

    try:
        manifest = httpx.get(f"http://127.0.0.1:{svc.port}/", timeout=2.0, headers={
            "expo-platform": "ios", "accept": "application/expo+json,application/json"}).json()
    except (httpx.HTTPError, ValueError):
        return None
    extra = (manifest.get("extra") if isinstance(manifest, dict) else None) or {}
    host = ((extra.get("expoClient") or {}).get("hostUri")
            or (extra.get("expoGo") or {}).get("debuggerHost") or "")
    if not host.split(":")[0].endswith(".exp.direct"):
        return None  # still the machine's own address: the tunnel is not up
    svc.tunnel = f"exp://{host}"
    return svc.tunnel


def expo_sdk(root: Path) -> Optional[str]:
    """The app's Expo SDK, ``58.0.0``: the Expo Go build the simulator needs."""
    try:
        pkg = json.loads((root / "package.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    spec = str({**(pkg.get("devDependencies") or {}), **(pkg.get("dependencies") or {})}.get("expo") or "")
    major = re.search(r"\d+", spec)
    return f"{major.group(0)}.0.0" if major else None


def tools_dir() -> Path:
    """Where Évariste keeps SDKs it fetches (Flutter): the data volume on
    the server, the user's Évariste folder elsewhere."""
    override = os.environ.get("EVARISTE_TOOLS_DIR")
    if override:
        return Path(override)
    data = Path("/data")
    if data.is_dir() and os.access(data, os.W_OK):
        return data / "tools"
    return Path.home() / ".evariste" / "tools"


def ensure_dotnet(version: str = "8.0") -> Tuple[str, Path, Dict[str, str]]:
    """``(dotnet, path to dotnet-ef, env)`` for a channel under ``tools_dir/dotnet/{ver}``."""
    from evariste.services import runtimes as rt
    root, env = rt.ensure("dotnet", version)
    ef = rt.dotnet_ef_path(version)
    return str(root / "dotnet"), ef, env


def _dotnet_cmd(web: Path, version: str = "8.0") -> List[str]:
    """Run ``dotnet watch run`` with the project's chosen .NET channel."""
    try:
        ensure_dotnet(version)
    except RuntimeError:
        pass  # script below still self-heals on first Live start
    sdk = tools_dir() / "dotnet" / version
    proj = shlex.quote(str(web))
    sdk_q = shlex.quote(str(sdk))
    bin_q = shlex.quote(str(sdk / "dotnet"))
    channel_q = shlex.quote(version)
    script = (
        f"D={bin_q}; "
        f'if [ ! -x "$D" ]; then echo "Fetching the .NET {version} SDK (first run only)…"; '
        f"mkdir -p {sdk_q} && "
        f"curl -fsSL https://dot.net/v1/dotnet-install.sh | bash -s -- --channel {channel_q} --install-dir {sdk_q} || exit 1; fi; "
        f'export DOTNET_ROOT={sdk_q}; '
        f'exec "$D" watch run --no-launch-profile --project {proj} --urls http://127.0.0.1:{{port}}'
    )
    return ["sh", "-c", script]


def _flutter_cmd() -> List[str]:
    sdk = tools_dir() / "flutter"
    script = (
        # The machine's Flutter, else a stable SDK fetched once (~1 GB).
        f'F=$(command -v flutter || echo {shlex.quote(str(sdk / "bin" / "flutter"))}); '
        f'if [ ! -x "$F" ]; then echo "Fetching the Flutter SDK (first run only)…"; '
        f"mkdir -p {shlex.quote(str(sdk.parent))} && "
        f"git clone --depth 1 -b stable {_FLUTTER_REPO} {shlex.quote(str(sdk))} || exit 1; fi; "
        '"$F" config --no-analytics >/dev/null 2>&1; '
        '[ -d web ] || "$F" create --platforms=web . >/dev/null || exit 1; '
        '"$F" pub get && "$F" build web --release --base-href / && '
        f"exec {_serve_cmd('build/web')}"
    )
    return ["sh", "-c", script]


def _is_flutter_app(root: Path) -> bool:
    pubspec = root / "pubspec.yaml"
    if not pubspec.is_file():
        return False
    text = pubspec.read_text(encoding="utf-8", errors="replace")
    return bool(re.search(r"^\s+sdk:\s*flutter\s*$", text, re.M))


def prepare_mobile(root: Path, kind: str) -> None:
    """Files a mobile app's web build needs that its repo does not carry,
    each listed in ``.git/info/exclude`` so it never reads as a change."""
    local: List[str] = []
    if kind == "flutter" and not (root / "web").is_dir():
        local.append("web/")
    exclude = root / ".git" / "info" / "exclude"
    if not local or not (root / ".git").is_dir():
        return
    try:
        exclude.parent.mkdir(parents=True, exist_ok=True)
        have = exclude.read_text(encoding="utf-8") if exclude.exists() else ""
        missing = [p for p in local if p not in have.splitlines()]
        if missing:
            exclude.write_text(have.rstrip("\n") + ("\n" if have else "") + "\n".join(missing) + "\n",
                               encoding="utf-8")
    except OSError:
        log.warning("could not write %s", exclude, exc_info=True)


# Written by npm, pnpm and yarn once an install finishes. A ``node_modules``
# without one is what an install cut short (a restart) leaves behind.
_INSTALL_MARKS = (".package-lock.json", ".modules.yaml", ".yarn-integrity", ".yarn-state.yml")


def _installed(modules: Path) -> bool:
    return any((modules / mark).is_file() for mark in _INSTALL_MARKS)


def with_install(root: Path, cmd: List[str]) -> List[str]:
    """Prefix a Node dev server with a dependency install when needed.

    A fresh checkout has no ``node_modules``; ``npx vite`` would then
    fetch a bare vite that cannot load the project's config. The
    install runs inside the same process so start stays non-blocking.
    """
    if not (root / "package.json").is_file() or _installed(root / "node_modules"):
        return cmd
    install = "npm ci" if (root / "package-lock.json").is_file() else "npm install"
    # Older apps often pin peers npm 7+ refuses (Angular 13 with a newer
    # google-maps); the second try accepts them as npm 6 did.
    return ["sh", "-c", f"({install} --no-audit --no-fund || npm install --no-audit --no-fund "
                        f"--legacy-peer-deps) && exec {shlex.join(cmd)}"]


def declared_env(root: Path) -> Dict[str, str]:
    """Development variables the repo itself commits under ``pyproject.toml``'s
    ``[tool.evariste.env]``. Secrets live in ignored ``.env`` files, never here."""
    cfg = root / "pyproject.toml"
    if not cfg.is_file():
        return {}
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - Python 3.10
        import tomli as tomllib  # type: ignore[no-redef]
    try:
        tool = tomllib.loads(cfg.read_text(encoding="utf-8")).get("tool") or {}
        table = (tool.get("evariste") or {}).get("env") or {}
    except (tomllib.TOMLDecodeError, UnicodeDecodeError):
        return {}
    return {str(k): str(v) for k, v in table.items()
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(k)) and isinstance(v, (str, int, float))}


def declared_ports(root: Path) -> List[int]:
    """The localhost ports an app's own config runs it on (ASP.NET
    ``launchSettings.json``), which its frontends tend to call."""
    ports: List[int] = []
    for settings in root.glob("**/Properties/launchSettings.json"):
        if any(part in _WALK_SKIP for part in settings.parts):
            continue
        text = settings.read_text(encoding="utf-8", errors="replace")
        ports += [int(p) for p in re.findall(r"https?://(?:localhost|127\.0\.0\.1):(\d+)", text)]
    if "login" in root.name.lower():
        ports.append(5100)
    return sorted(set(ports))


def _route_score(template: str, path: str) -> int:
    """How well ``path`` matches a route ("GET /users/{id}"): the number of
    literal segments that match, or -1. ``{x}`` takes one segment, a
    ``{*rest}`` / ``{**rest}`` the remainder. ASP.NET routes ignore case."""
    route = template.split(" ", 1)[-1]
    if "://" in route:
        return -1
    want = [s for s in route.strip("/").split("/") if s]
    have = [s for s in path.split("?", 1)[0].strip("/").split("/") if s]
    score = 0
    for i, seg in enumerate(want):
        if seg.startswith("{*") or seg.startswith("{**"):
            return score
        if i >= len(have):
            return -1
        if seg.startswith("{") and seg.endswith("}"):
            continue
        if seg.lower() != have[i].lower():
            return -1
        score += 1
    return score if len(have) == len(want) else -1


def resolve_backend(session: PreviewSession, port: int, path: str) -> Tuple[Optional[PreviewService], str]:
    """Single-pass backend + upstream path resolution for ``path``."""
    backs = session.backends
    stripped = path[4:] if path.startswith("/api/") else None

    def _fallback(svc: PreviewService) -> Tuple[PreviewService, str]:
        # Frontends often call ``/api/auth/login`` while FastAPI mounts
        # ``/auth/login`` (no ``/api`` prefix). Strip when routes say so.
        if stripped and svc.routes and not any(
            r.endswith("/api") or "/api/" in r for r in svc.routes
        ):
            return svc, stripped
        return svc, path

    # Explicit port in ``/_api/{port}/…`` (Live port or declared dev port) wins first
    # so two backends with overlapping route names (e.g. /Companies) never collide.
    if port:
        by_port = [s for s in backs if s.port == port or port in s.ports]
        if len(by_port) == 1:
            return _fallback(by_port[0])

    best_svc: Optional[PreviewService] = None
    best_score = -1
    best_path = path
    for s in backs:
        for r in s.routes:
            sc = _route_score(r, path)
            if sc > best_score:
                best_score, best_svc, best_path = sc, s, path
            if stripped is not None:
                sc_s = _route_score(r, stripped)
                if sc_s > best_score:
                    best_score, best_svc, best_path = sc_s, s, stripped
    if best_svc is not None:
        return best_svc, best_path
    for s in backs:
        if port and (s.port == port or port in s.ports):
            return _fallback(s)

    if len(backs) == 1:
        return _fallback(backs[0])
    # Partial Live / unscanned graph: no routes on any backend yet, but the
    # shim still sends ``/_api/0/…``. Prefer one alive process over a 502.
    if backs and not any(s.routes for s in backs):
        alive = [s for s in backs if _pid_alive(s.pid)] or backs
        return _fallback(alive[0])
    return None, path


def pick_backend(session: PreviewSession, port: int, path: str) -> Optional[PreviewService]:
    """The backend for an API call the app made to ``localhost:{port}{path}``."""
    return resolve_backend(session, port, path)[0]


def pick_frontend(session: PreviewSession, path: str) -> Tuple[Optional[PreviewService], str]:
    """The frontend a ``/live/…`` path belongs to and the rest of the path.
    With several frontends the first segment is the app's slug; anything
    else goes to one already listening (a finished compile beats one still
    building), then any alive pid, then the first listed."""
    fronts = session.frontends
    if len(fronts) > 1:
        head, _, rest = path.partition("/")
        for svc in fronts:
            if svc.slug == head:
                return svc, rest
    alive = [s for s in fronts if _pid_alive(s.pid)] or fronts
    ready = [s for s in alive if listening(s.port)]
    pick = ready or alive
    return (pick[0] if pick else None), path


def api_shim(api_base: str, routes: List[str]) -> str:
    """A script for the previewed page: API calls go to this preview's
    backends, not to localhost (nothing there for the viewer) nor to the
    app's production URLs. A localhost URL always goes through the proxy;
    a remote one only when its path is a route of one of the backends, so
    payment pages, maps and CDNs are left alone.

    Also presents the app under a virtual ``/`` basename: React Router and
    friends see ``location.pathname === '/'`` while the browser stays on
    ``/p/{hash}/…``. Without that, SPAs that never set ``basename`` paint a
    blank screen under the permanent Live path (Acme).
    """
    patterns = sorted({_route_regex(r) for r in routes if "://" not in r})
    live = api_base.rsplit(API_SEGMENT, 1)[0]
    return (
        "<script>(function(){"
        f"var API={json.dumps(api_base)};var LIVE={json.dumps(live)};"
        "globalThis.__EVARISTE_LIVE__=LIVE;"
        f"var R={json.dumps(patterns)}.map(function(p){{return new RegExp(p,'i')}});"
        "function ours(p){for(var i=0;i<R.length;i++)if(R[i].test(p))return true;return false}"
        # App path ↔ browser path under LIVE.
        "function strip(p){if(p.indexOf(LIVE)!==0)return p;"
        "var r='/'+p.slice(LIVE.length);return r==='//'?'/':r.replace(/\\/+/g,'/')||'/';}"
        "function full(u){try{var x=new URL(u,location.href)}catch(e){return u}"
        "if(x.origin!==location.origin)return u;"
        "if(x.pathname.indexOf(LIVE)===0)return x.pathname+x.search+x.hash;"
        "return LIVE.replace(/\\/?$/,'/')+x.pathname.replace(/^\\//,'')+x.search+x.hash}"
        "var LP=typeof Proxy==='function'?new Proxy({},{"
        "get:function(_,k){var t=window.location;"
        "if(k==='pathname')return strip(t.pathname);"
        "if(k==='href')return t.origin+strip(t.pathname)+t.search+t.hash;"
        "if(k==='assign')return function(u){return t.assign(full(String(u)))};"
        "if(k==='replace')return function(u){return t.replace(full(String(u)))};"
        "var v=t[k];return typeof v==='function'?v.bind(t):v},"
        "set:function(_,k,v){var t=window.location;"
        "if(k==='href'){t.href=full(String(v));return true}"
        "if(k==='pathname'){t.pathname=full(String(v));return true}"
        "t[k]=v;return true}}):window.location;"
        "globalThis.__ev_loc__=LP;"
        "globalThis.__ev_loc=function(x){return(x===window.location||x===document.location)?LP:x};"
        "function to(u){try{var x=new URL(u,location.href)}catch(e){return u}"
        # ``fetch('/api/x')`` meant the app's own server (its dev proxy);
        # here that origin is Évariste, so it goes to the preview's backend.
        # Use the real (unstripped) pathname for routing to backends.
        "var real=x.pathname;"
        "if(x.origin===location.origin){"
        "if(real.indexOf(LIVE)===0||real.indexOf('/_api/')!==-1||real.indexOf('/p/')===0)return u;"
        "return API+'/0'+real+x.search}"
        "var local=/^(localhost|127\\.0\\.0\\.1)$/.test(x.hostname);"
        "if(!local&&!ours(x.pathname))return u;"
        "var port=local?(x.port||'80'):(/login/i.test(x.hostname)?'5100':'0');"
        "return API+'/'+port+x.pathname+x.search}"
        "var f=window.fetch;if(f)window.fetch=function(i,o){"
        "if(typeof i==='string'||i instanceof URL)return f.call(this,to(String(i)),o);"
        "return f.call(this,new Request(to(i.url),i),o)};"
        "var open=XMLHttpRequest.prototype.open;"
        "XMLHttpRequest.prototype.open=function(m,u){arguments[1]=to(String(u));return open.apply(this,arguments)};"
        "var _ps=history.pushState.bind(history),_rs=history.replaceState.bind(history);"
        "history.pushState=function(s,t,u){if(u==null)return _ps(s,t,u);var target=full(String(u));return _ps(s,t,target)};"
        "history.replaceState=function(s,t,u){if(u==null)return _rs(s,t,u);var target=full(String(u));"
        "if(target===location.pathname+location.search+location.hash)return;return _rs(s,t,target)};"
        "var _as=Location.prototype.assign,_rp=Location.prototype.replace;"
        "Location.prototype.assign=function(u){return _as.call(this,full(String(u)))};"
        "Location.prototype.replace=function(u){return _rp.call(this,full(String(u)))};"
        # React Router reads pathname; strip LIVE so routes match ``/``, ``/login``.
        "try{var d=Object.getOwnPropertyDescriptor(Location.prototype,'pathname');"
        "if(d&&d.get&&d.configurable){Object.defineProperty(Location.prototype,'pathname',{"
        "configurable:true,enumerable:true,get:function(){return strip(d.get.call(this))}})}}"
        "catch(e){}"
        "document.addEventListener('click',function(e){"
        "if(e.defaultPrevented||e.button!==0||e.metaKey||e.ctrlKey||e.shiftKey||e.altKey)return;"
        "var a=e.target&&e.target.closest&&e.target.closest('a[href]');if(!a)return;"
        "if(a.target&&a.target!=='_self')return;"
        "var h=a.getAttribute('href');if(!h||h[0]==='#'||/^(mailto|tel|javascript):/i.test(h))return;"
        "var n=full(h);if(n===h||n===a.href)return;"
        "e.preventDefault();location.assign(n)},false);"
        # ``../../assets/x.png`` works at a site's root, where the climb stops
        # at ``/``; under the proxy path it climbs out of the app. From the
        # app's base it is what the app meant.
        "var UP=/^(\\.\\.\\/)+/;"
        "function fix(el){var s=el.getAttribute&&el.getAttribute('src');if(!s)return;"
        "if(UP.test(s))return el.setAttribute('src',document.baseURI.replace(/[^/]*$/,'')+s.replace(UP,''));"
        # ``<img src="/uploads/x.png">``: a file the app's backend serves.
        "if(s[0]==='/'&&s[1]!=='/'&&s.indexOf(LIVE)!==0)el.setAttribute('src',API+'/0'+s)}"
        "new MutationObserver(function(ms){ms.forEach(function(m){"
        "if(m.type==='attributes')return fix(m.target);"
        "m.addedNodes.forEach(function(n){if(n.nodeType!==1)return;fix(n);"
        "n.querySelectorAll('[src^=\"../\"],[src^=\"/\"]').forEach(fix)})})})"
        ".observe(document.documentElement,{subtree:true,childList:true,attributes:true,attributeFilter:['src']});"
        # Blank-screen & uncaught runtime error guard: never leave a silent white box.
        "var __ev_errs=[];"
        "function __ev_rec(msg){if(!msg)return;var s=String(msg).slice(0,500);"
        "if(__ev_errs.indexOf(s)===-1&&__ev_errs.length<6)__ev_errs.push(s);"
        "try{if(window.parent&&window.parent!==window)"
        "window.parent.postMessage({type:'evariste-preview-client-error',live:LIVE,errors:__ev_errs.slice()},location.origin)}catch(e){}}"
        "window.addEventListener('error',function(e){"
        "var m=(e&&e.message)||(e&&e.target&&(e.target.src||e.target.href)?('Failed to load '+(e.target.src||e.target.href)):'');"
        "__ev_rec(m)},true);"
        "window.addEventListener('unhandledrejection',function(e){"
        "var r=e&&e.reason;__ev_rec((r&&r.message)||r)},true);"
        "function __ev_has_ui(){"
        "var b=document.body;if(!b)return false;"
        "var clones=b.cloneNode(true);var g=clones.querySelector('#__ev_blank_guard');if(g)g.remove();"
        "if((clones.innerText||'').replace(/\\s+/g,'').length>0)return true;"
        "return !!b.querySelector('canvas,svg,img,video,iframe,input,button')}"
        "function __ev_show_guard(force){"
        "if(__ev_has_ui()){var old=document.getElementById('__ev_blank_guard');if(old)old.remove();return}"
        "if(!force&&__ev_errs.length===0)return;"
        "var box=document.getElementById('__ev_blank_guard');"
        "if(!box){box=document.createElement('div');box.id='__ev_blank_guard';"
        "box.setAttribute('style','position:fixed;inset:16px;z-index:2147483647;max-width:680px;margin:auto;height:fit-content;"
        "background:#111318;color:#f3f4f6;border:1px solid #ef4444;border-radius:10px;padding:16px 18px;"
        "font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;box-shadow:0 12px 32px rgba(0,0,0,.35)');"
        "(document.body||document.documentElement).appendChild(box)}"
        "var rows=__ev_errs.length?__ev_errs:['The app returned HTTP 200 but mounted no visible UI after 4s.'];"
        "box.innerHTML='';"
        "var h=document.createElement('div');h.setAttribute('style','display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;color:#fca5a5;font-weight:600');"
        "h.textContent='Live preview failed to render in browser';box.appendChild(h);"
        "rows.forEach(function(r){var p=document.createElement('div');p.setAttribute('style','margin:4px 0;word-break:break-word;color:#e5e7eb');p.textContent=r;box.appendChild(p)});"
        "var act=document.createElement('div');act.setAttribute('style','margin-top:12px;display:flex;gap:8px');"
        "var b1=document.createElement('button');b1.textContent='Reload';b1.setAttribute('style','padding:4px 10px;border-radius:6px;border:1px solid #4b5563;background:#1f2937;color:#fff;cursor:pointer');b1.onclick=function(){location.reload()};"
        "var b2=document.createElement('button');b2.textContent='Dismiss';b2.setAttribute('style','padding:4px 10px;border-radius:6px;border:1px solid #374151;background:transparent;color:#9ca3af;cursor:pointer');b2.onclick=function(){box.remove()};"
        "act.appendChild(b1);act.appendChild(b2);box.appendChild(act)}"
        "window.addEventListener('DOMContentLoaded',function(){"
        "setTimeout(function(){__ev_show_guard(false)},1500);"
        "setTimeout(function(){__ev_show_guard(true)},4500);"
        "if(document.body){new MutationObserver(function(){if(__ev_has_ui()){var g=document.getElementById('__ev_blank_guard');if(g)g.remove()}}).observe(document.body,{subtree:true,childList:true})}});"
        "})();</script>"
    )


_JS_LOC_RE = re.compile(
    r"(?<![.\w$])(window\.location|document\.location|location)\.(pathname|href|assign|replace)\b"
)
_VITE_DEP_URL_RE = re.compile(r"(/node_modules/\.vite/deps/[^\"'\s?]+\?v=[A-Za-z0-9_]+)(?!&ev=)")


def rewrite_js(js: str) -> str:
    """Route ``location.pathname`` / ``href`` / ``assign`` / ``replace`` in
    previewed JS modules through ``globalThis.__ev_loc`` so routers without a
    ``basename`` (Wouter, React Router, Auth0) see ``/`` while the browser
    stays on ``/p/{hash}/…``. Also busts stale ``immutable`` Vite dep caches."""
    out = _JS_LOC_RE.sub(
        r"(globalThis.__ev_loc?globalThis.__ev_loc(\1):\1).\2",
        js,
    )
    return _VITE_DEP_URL_RE.sub(r"\1&ev=3", out)


def _route_regex(template: str) -> str:
    route = template.split(" ", 1)[-1].strip("/")
    parts = []
    for seg in route.split("/"):
        if seg.startswith("{*") or seg.startswith("{**"):
            parts.append(".*")
            break
        parts.append("[^/]+" if seg.startswith("{") else re.escape(seg))
    return "^/" + "/".join(parts) + "/?$"


_BASE_HREF = re.compile(r'<base\s+href="[^"]*"\s*/?>', re.I)


def rewrite_html(html: str, public_base: str, shim: str) -> str:
    """Point the page's ``<base href>`` at its proxy path and run the shim
    before the app's own scripts."""
    base = f'<base href="{public_base}">'
    html = _BASE_HREF.sub(base, html, count=1) if _BASE_HREF.search(html) else html
    m = re.search(r"<head[^>]*>", html, re.I)
    if m is None:
        return shim + html
    return html[:m.end()] + shim + html[m.end():]


_FASTAPI_APP = re.compile(r"^(\w+)\s*(?::\s*\w+)?\s*=\s*FastAPI\(", re.M)
# ``app = create_app()``: a module-level app built by a factory.
_FACTORY_APP = re.compile(r"^(app|application|api)\s*(?::\s*\w+)?\s*=\s*\w+\(", re.M)


_SKIP_APP_DIRS = {".git", ".venv", "venv", "env", "node_modules", "tests", "test", "dist", "build", "alembic"}


def _match_fastapi(root: Path, rel: str) -> Optional[str]:
    path = root / rel
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    if "FastAPI(" not in text:
        return None
    m = _FASTAPI_APP.search(text) or _FACTORY_APP.search(text)
    return (rel[:-3].replace("/", ".").removeprefix("src.") + ":" + m.group(1)) if m else None


def _fastapi_app(root: Path) -> Optional[str]:
    """``module:app`` for a FastAPI app near the repo root (including ``src/<pkg>/main.py``)."""
    for rel in ("main.py", "app.py", "app/main.py", "src/main.py", "api/main.py", "server/main.py"):
        hit = _match_fastapi(root, rel)
        if hit:
            return hit
    if root.is_dir():
        for pattern in ("src/*/main.py", "src/*/app.py", "*/main.py", "*/app.py"):
            for p in sorted(root.glob(pattern)):
                rel_p = p.relative_to(root)
                if any(part in _SKIP_APP_DIRS or part.startswith(".") for part in rel_p.parts):
                    continue
                hit = _match_fastapi(root, rel_p.as_posix())
                if hit:
                    return hit
    return None


# Évariste's own interpreter for a repo that ships none, beside the preview log
# (``.evariste-preview/`` is excluded from git).
_OWN_VENV = Path(".evariste-preview") / "venv"
_VENV_READY = ".installed"


def _repo_python(root: Path) -> Optional[str]:
    """The repo's own interpreter, so its dependencies are importable."""
    for venv in (".venv", "venv", "env"):
        exe = root / venv / "bin" / "python"
        if exe.is_file():
            return str(exe)
    own = root / _OWN_VENV
    if (own / _VENV_READY).is_file():
        return str(own / "bin" / "python")
    return None


def _python_requirements(root: Path) -> Optional[List[str]]:
    """``pip install`` arguments for the repo's dependencies, or ``None``
    when it declares none Évariste can read."""
    if (root / "requirements.txt").is_file():
        return ["-r", "requirements.txt"]
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return None
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - Python 3.10
        import tomli as tomllib  # type: ignore[no-redef]
    try:
        deps = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("project", {}).get("dependencies")
    except (tomllib.TOMLDecodeError, UnicodeDecodeError):
        return None
    return [str(d) for d in deps] if deps else None


def _with_python_env(root: Path, asgi: str) -> Optional[List[str]]:
    """Create Évariste's interpreter for the repo, install its dependencies
    and run uvicorn, in one process so start stays non-blocking. The ready
    marker is written only after the install, so a failed one runs again."""
    reqs = _python_requirements(root)
    python3 = shutil.which("python3")
    if reqs is None or python3 is None:
        return None
    own = _OWN_VENV.as_posix()
    extra_pkgs = ["uvicorn[standard]"]
    if any("sqlalchemy" in r.lower() or "sqlmodel" in r.lower() for r in reqs):
        extra_pkgs.append("aiosqlite")
    install = shlex.join([f"{own}/bin/pip", "install", "-q", "--disable-pip-version-check",
                          *reqs, *extra_pkgs])
    app_dir = ["--app-dir", "src"] if (root / "src").is_dir() else []
    run = shlex.join([f"{own}/bin/python", "-m", "uvicorn", asgi, *app_dir,
                      "--host", "127.0.0.1", "--port", "{port}", "--reload"])
    return ["sh", "-c", f"{shlex.quote(python3)} -m venv {own} && {install} "
                        f"&& touch {own}/{_VENV_READY} && exec {run}"]


_WALK_SKIP = {
    "node_modules", "bin", "obj", "dist", "build", ".git",
    "frontend-build",
}


def _web_csproj(root: Path) -> Optional[Path]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _WALK_SKIP and not d.startswith(".")]
        for name in filenames:
            if not name.endswith(".csproj"):
                continue
            path = Path(dirpath) / name
            text = path.read_text(encoding="utf-8", errors="replace")
            if "Microsoft.NET.Sdk.Web" in text:
                return path
    return None


def rewrite_location(location: str, public_base: str) -> str:
    """Map localhost 302s onto the Fly proxy path.

    Vite and Angular often redirect to ``http://127.0.0.1:port/…``.
    An embedded preview iframe would follow that and leave the
    dashboard. Keep the host as the proxy prefix.
    """
    parsed = urlparse(location)
    host = (parsed.hostname or "").lower()
    if host not in {"127.0.0.1", "localhost", "::1"}:
        return location
    prefix = public_base if public_base.endswith("/") else public_base + "/"
    if parsed.path.startswith(prefix):
        # A server started with the proxy path already redirects inside it.
        return parsed.path + (f"?{parsed.query}" if parsed.query else "")
    tail = parsed.path.lstrip("/")
    if parsed.query:
        tail = f"{tail}?{parsed.query}"
    return prefix + tail


def _alloc_port() -> int:
    """Next free preview port, reserved until the app that got it stops."""
    global _NEXT_PORT
    with _LOCK:
        for _ in range(200):
            port = _NEXT_PORT
            _NEXT_PORT = 19000 + ((port + 1 - 19000) % 900)
            if port in _RESERVED_PORTS:
                continue
            if not _bindable(port):
                continue
            _RESERVED_PORTS.add(port)
            return port
        raise RuntimeError("no free preview port")


def _reserve_port(port: int) -> bool:
    """Claim ``port`` exclusively. False if another Live app already holds it."""
    with _LOCK:
        if port in _RESERVED_PORTS:
            return False
        if not _bindable(port):
            return False
        _RESERVED_PORTS.add(port)
        return True


def _release_port(port: int) -> None:
    with _LOCK:
        _RESERVED_PORTS.discard(port)


def _bindable(port: int) -> bool:
    """True when nothing is listening on ``127.0.0.1:port`` or ``[::1]:port``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    if socket.has_ipv6:
        try:
            with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock6:
                try:
                    sock6.bind(("::1", port))
                except OSError as exc:
                    # EADDRNOTAVAIL/EAFNOSUPPORT when host lacks IPv6 loopback; only fail if busy.
                    import errno
                    if exc.errno in (errno.EADDRINUSE, errno.EACCES):
                        return False
        except OSError:
            pass
    return True


def _port_free(port: int) -> bool:
    """True when the port is neither reserved nor bound."""
    with _LOCK:
        if port in _RESERVED_PORTS:
            return False
    return _bindable(port)


def _pids_on_port(port: int) -> List[int]:
    """PIDs with a TCP listen socket on IPv4/IPv6 loopback or wildcard ``:{port}``."""
    proc_dir = Path("/proc")
    if not proc_dir.is_dir():
        return []
    # /proc/net/tcp: ``0100007F:4A38`` = 127.0.0.1:19000; state ``0A`` = LISTEN.
    port_hex = f"{port:04X}".lower()
    inodes: Set[str] = set()
    v4_addrs = {"0100007F", "00000000"}
    v6_addrs = {
        "00000000000000000000000000000000",  # ::
        "00000000000000000000000001000000",  # ::1 (little-endian host words)
        "00000000000000000000000000000001",  # ::1 (big-endian fallback)
        "0000000000000000FFFF00000100007F",  # ::ffff:127.0.0.1
    }
    for table, allowed in (("tcp", v4_addrs), ("tcp6", v6_addrs)):
        try:
            lines = (proc_dir / "net" / table).read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if len(parts) < 10:
                continue
            local, state, inode = parts[1], parts[3], parts[9]
            if state != "0A":
                continue
            ip, _, phex = local.partition(":")
            if phex.lower() != port_hex:
                continue
            if ip.upper() in allowed:
                inodes.add(inode)
    if not inodes:
        return []
    pids: List[int] = []
    for entry in proc_dir.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        fd_dir = entry / "fd"
        try:
            for fd in fd_dir.iterdir():
                try:
                    target = os.readlink(fd)
                except OSError:
                    continue
                if target.startswith("socket:[") and target[8:-1] in inodes:
                    pids.append(int(entry.name))
                    break
        except OSError:
            continue
    return pids


def _evict_port(port: int) -> None:
    """Free ``127.0.0.1:port``: stop our Live apps on it, then kill orphans."""
    import time

    for sess in list(_SESSIONS.values()):
        for svc in list(sess.services):
            if svc.port == port:
                _end(sess, svc)
                if svc in sess.services:
                    sess.services.remove(svc)
    if _bindable(port):
        return
    for pid in _pids_on_port(port):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass
    # fuser as a last resort when /proc parsing misses the holder.
    try:
        subprocess.run(
            ["fuser", "-k", f"{port}/tcp"],
            capture_output=True, timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        pass
    for _ in range(10):
        if _bindable(port):
            return
        time.sleep(0.1)
    log.warning("preview port %s still busy after eviction", port)


def _pid_alive(pid: int) -> bool:
    """Whether the preview process (or its ``start_new_session`` group) lives.

    Live launches each app in its own session (``pid == pgid``). ``dotnet
    watch`` / MSBuild often leave the session leader and keep building in
    children — counting only the leader made the UI say ``stopped`` while
    logs still showed ``Determining projects to restore…``.
    """
    # A child that exited stays a zombie until reaped, and a zombie still
    # answers signal 0; reap it here so a truly dead app reads as dead.
    try:
        if os.waitpid(pid, os.WNOHANG)[0] == pid:
            try:
                os.killpg(pid, 0)
                return True
            except OSError:
                return False
    except ChildProcessError:
        pass
    except OSError:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        pass
    try:
        os.killpg(pid, 0)
        return True
    except OSError:
        return False
