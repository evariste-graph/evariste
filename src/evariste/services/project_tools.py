"""The chat's project tools, the same for every model: databases, secrets, shell.

Native turns get :data:`PROJECT_TOOL_SPECS` beside the file tools; Cursor
turns get the same functions as SDK custom tools (:func:`cursor_custom_tools`),
so no feature depends on which model answers.
"""
from __future__ import annotations

import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from evariste.services import databases as dbs

log = logging.getLogger(__name__)

SHELL_TIMEOUT = 120
SHELL_MAX_TIMEOUT = 900
SHELL_OUTPUT = 20_000

_DB = {"type": "string", "description": "Database name from db_list (e.g. login-test)."}
_ENV_NAME = {"type": "string", "description": "Environment variable name (e.g. VITE_AUTH_PUBLISHABLE_KEY)."}
_ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

PROJECT_TOOL_SPECS: List[Dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "db_list",
        "description": ("The project's databases: engine, host/database, production or test, "
                        "whether writes run, wait for approval or are refused, and which service "
                        "variables point at each. Call before any database work."),
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "db_query",
        "description": ("Run read-only SQL (SELECT, WITH, SHOW, EXPLAIN) on a database. Always "
                        "rolled back; at most 200 rows come back."),
        "parameters": {"type": "object", "properties": {"database": _DB, "sql": {"type": "string"}},
                       "required": ["database", "sql"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "db_execute",
        "description": ("Run SQL that changes data or schema. Test databases run it now; on a "
                        "guarded (production) database it becomes an Approve card in the chat and "
                        "runs only after the user clicks it. Say why in reason."),
        "parameters": {"type": "object", "properties": {
            "database": _DB, "sql": {"type": "string"}, "reason": {"type": "string"}},
            "required": ["database", "sql", "reason"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "db_migrate",
        "description": ("Apply a repo's pending migrations (EF Core, Alembic, Prisma, Django) to "
                        "one database, with that database in the variables the repo reads. Same "
                        "approval rule as db_execute. Prefer this over hand-written SQL: for EF "
                        "Core Évariste fetches the .NET SDK if needed, runs dotnet-ef to build "
                        "an idempotent script, and the Approve card shows that SQL. For several "
                        "DbContexts pass context (the class name)."),
        "parameters": {"type": "object", "properties": {
            "repo": {"type": "string"}, "database": _DB, "context": {"type": "string"},
            "reason": {"type": "string"}},
            "required": ["repo", "database", "reason"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "env_list",
        "description": ("The project's Live secrets and parameters (Environment → Secrets): each "
                        "key, which service reads it, and whether a sealed value is set. Values "
                        "are masked unless reveal is true (only when the user asked to see them)."),
        "parameters": {"type": "object", "properties": {
            "reveal": {"type": "boolean", "description": "Return full values. Default false."}},
            "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "env_set",
        "description": ("Set a Live environment variable (sealed on the server; Live restarts if "
                        "running). To rename, pass rename_from as the old name and name as the new "
                        "one, with the value to keep. Same as editing name + value in Secrets."),
        "parameters": {"type": "object", "properties": {
            "name": _ENV_NAME, "value": {"type": "string"},
            "rename_from": {"type": "string", "description": "Old name when renaming."}},
            "required": ["name", "value"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "env_unset",
        "description": "Remove a sealed Live override for this key (the code may still reference it).",
        "parameters": {"type": "object", "properties": {"name": _ENV_NAME},
                       "required": ["name"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "run_shell",
        "description": ("Run a non-interactive shell command in the checkout (or in one repo), "
                        "with the project's Live variables and its test databases set; never "
                        "production credentials. For builds, tests, scripts, package installs."),
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"}, "repo": {"type": "string"},
            "timeout_s": {"type": "integer", "minimum": 1, "maximum": SHELL_MAX_TIMEOUT}},
            "required": ["command"], "additionalProperties": False}}},
]

PROJECT_TOOL_NAMES = frozenset(s["function"]["name"] for s in PROJECT_TOOL_SPECS)
_WRITES = {"db_execute", "db_migrate", "env_set", "env_unset"}
_NEEDS_CHECKOUT = {"db_migrate", "run_shell"}


def project_tool_specs(read_only: bool, checkout: bool) -> List[Dict[str, Any]]:
    """A read-only turn reads databases; a turn without files neither migrates nor runs commands."""
    def offered(name: str) -> bool:
        if read_only and (name in _WRITES or name == "run_shell"):
            return False
        return checkout or name not in _NEEDS_CHECKOUT
    return [s for s in PROJECT_TOOL_SPECS if offered(s["function"]["name"])]


def _repo_names(session: Any) -> List[str]:
    return [r.name for r in getattr(session, "repos", []) or []]


def _shell(store: Any, tenant_id: str, project_id: str, session: Any, args: Dict[str, Any]) -> Dict[str, Any]:
    if session is None:
        return {"error": "No checkout this turn."}
    from evariste.services import runtimes as rt
    repo = (args.get("repo") or "").strip() or None
    cwd = dbs._repo_path(session, repo) if repo else Path(session.root)
    env = dbs.shell_env(store, tenant_id, project_id, _repo_names(session), repo)
    command = str(args.get("command") or "")
    roots = [cwd]
    # Same versioned SDKs as Live / db_migrate — ensure whatever the command needs.
    wanted: List[str] = []
    if re.search(r"\bdotnet(-ef)?\b", command):
        wanted.append("dotnet")
    if re.search(r"\b(node|npm|npx)\b", command):
        wanted.append("node")
    if re.search(r"\b(python3?|pip3?|alembic)\b", command):
        wanted.append("python")
    if re.search(r"\bflutter\b", command):
        wanted.append("flutter")
    for lang in wanted:
        try:
            _, sdk_env = rt.ensure_for_project(store, tenant_id, project_id, lang, roots)
            env = rt.merge_env(env, sdk_env)
        except (RuntimeError, ValueError) as exc:
            return {"error": str(exc)}
    timeout = max(1, min(int(args.get("timeout_s") or SHELL_TIMEOUT), SHELL_MAX_TIMEOUT))
    try:
        proc = subprocess.run(["sh", "-c", command], cwd=str(cwd), env=env,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        out = ((exc.stdout or b"") if isinstance(exc.stdout, bytes) else (exc.stdout or "").encode())
        return {"exit_code": None, "timed_out": True,
                "output": out.decode(errors="replace")[-SHELL_OUTPUT:]}
    out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
    return {"exit_code": proc.returncode, "output": out[-SHELL_OUTPUT:],
            "truncated": len(out) > SHELL_OUTPUT}


def project_tool_runner(store: Any, tenant_id: str, project_id: str, session: Any,
                        user_id: Optional[str], read_only: bool = False,
                        ) -> Callable[[str, Dict[str, Any]], Optional[str]]:
    """``run(name, args)`` → JSON text, or None when ``name`` is not a project tool."""

    def run(name: str, args: Dict[str, Any]) -> Optional[str]:
        if name not in PROJECT_TOOL_NAMES:
            return None
        args = dict(args or {})
        try:
            if read_only and (name in _WRITES or name == "run_shell"):
                out: Any = {"error": "read-only mode: no database changes or commands this turn"}
            elif name == "db_list":
                out = {"databases": [
                    dbs.describe(d, store, tenant_id, project_id)
                    for d in store.databases.list(tenant_id, project_id)
                ]}
                if not out["databases"]:
                    out["hint"] = ("No database is set up yet. The user describes instances in "
                                   "Environment → Database (Secrets connection strings are imported on Save).")
            elif name == "db_query":
                out = dbs.run_sql(store, tenant_id, project_id, args.get("database", ""),
                                  args.get("sql", ""), write=False)
            elif name == "db_execute":
                out = dbs.run_sql(store, tenant_id, project_id, args.get("database", ""),
                                  args.get("sql", ""), write=True, reason=args.get("reason", ""),
                                  requested_by=user_id)
            elif name == "db_migrate":
                out = dbs.migrate(store, tenant_id, project_id, session, repo=args.get("repo", ""),
                                  ref=args.get("database", ""), context=args.get("context", ""),
                                  reason=args.get("reason", ""), requested_by=user_id)
            elif name == "env_list":
                out = _env_list(store, tenant_id, project_id, reveal=bool(args.get("reveal")))
            elif name == "env_set":
                out = _env_set(store, tenant_id, project_id, args)
            elif name == "env_unset":
                out = _env_unset(store, tenant_id, project_id, args.get("name", ""))
            else:
                out = _shell(store, tenant_id, project_id, session, args)
        except dbs.DatabaseError as exc:
            out = {"error": str(exc)}
        except Exception as exc:
            log.exception("project tool %s failed", name)
            out = {"error": f"{type(exc).__name__}: {exc}"[:600]}
        return json.dumps(out, default=str)

    return run


def _reapply_live(store: Any, tenant_id: str, project_id: str) -> bool:
    from evariste.services import preview_recipes as pr
    from evariste.services.preview import current as preview_current, reapply_env
    from evariste.services.test_database import preview_env

    if preview_current(tenant_id, project_id) is None:
        return False
    recipes = pr.load_all(store, tenant_id, project_id)
    return reapply_env(
        tenant_id, project_id, preview_env(store, tenant_id, project_id),
        recipes=recipes,
    ) > 0


def _env_list(store: Any, tenant_id: str, project_id: str, *, reveal: bool) -> Dict[str, Any]:
    from evariste.services.environment import build_view, reveal_project_vars
    from evariste.services.test_database import custom_env

    view = build_view(store, tenant_id, project_id)
    sealed = custom_env(store, tenant_id, project_id)
    values = reveal_project_vars(store, tenant_id, project_id) if reveal else {}
    vars_out: List[Dict[str, Any]] = []
    for app in view.get("apps") or []:
        service = str(app.get("repo") or "").split("/")[-1]
        for v in app.get("vars") or []:
            key = str(v.get("name") or "")
            if not key:
                continue
            is_set = bool(v.get("is_set") or key in sealed)
            row: Dict[str, Any] = {
                "name": key, "service": service, "file": v.get("source") or "",
                "sealed": key in sealed, "set": is_set,
            }
            if reveal and key in values:
                row["value"] = values[key]
            elif is_set:
                row["masked"] = "••••••••"
            vars_out.append(row)
    return {"vars": vars_out, "count": len(vars_out)}


def _env_set(store: Any, tenant_id: str, project_id: str, args: Dict[str, Any]) -> Dict[str, Any]:
    from evariste.services.environment import put_vars
    from evariste.services.test_database import UnsafeValue

    name = str(args.get("name") or "").strip()
    value = str(args.get("value") if args.get("value") is not None else "")
    old = str(args.get("rename_from") or "").strip()
    if not _ENV_KEY.match(name):
        return {"error": "name must be letters, digits and underscores (e.g. VITE_API_URL)"}
    if old and not _ENV_KEY.match(old):
        return {"error": "rename_from must be a valid variable name"}
    try:
        put_vars(store, tenant_id, project_id, set_vars={name: value},
                 unset=[old] if old and old != name else None)
    except UnsafeValue as exc:
        return {"error": str(exc)}
    out: Dict[str, Any] = {
        "ok": True, "name": name,
        "preview_restarted": _reapply_live(store, tenant_id, project_id),
    }
    if old and old != name:
        out["renamed_from"] = old
    return out


def _env_unset(store: Any, tenant_id: str, project_id: str, name: str) -> Dict[str, Any]:
    from evariste.services.environment import put_vars

    key = str(name or "").strip()
    if not _ENV_KEY.match(key):
        return {"error": "name must be letters, digits and underscores"}
    put_vars(store, tenant_id, project_id, unset=[key])
    return {
        "ok": True, "unset": key,
        "preview_restarted": _reapply_live(store, tenant_id, project_id),
    }


def chain(*runners: Optional[Callable[[str, Dict[str, Any]], Any]]) -> Optional[Callable[[str, Dict[str, Any]], Any]]:
    """First runner that answers (not None) wins."""
    live = [r for r in runners if r is not None]
    if not live:
        return None

    def run(name: str, args: Dict[str, Any]) -> Any:
        for r in live:
            out = r(name, args)
            if out is not None:
                return out
        return None

    return run

