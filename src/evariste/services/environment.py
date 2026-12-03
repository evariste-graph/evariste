"""The full Live environment for a project: database + sealed vars per service.

Builds one view of:

* what database mode is active (ORM-generated SQLite vs sealed custom)
* each service's detected env keys (from ``.env*`` / ``appsettings*.json`` /
  ``pyproject.toml`` — names and source file only; values never from disk)
* masked sealed/applied values for those keys, and which are still missing

Import accepts a pasted ``.env`` or ``appsettings.json``; values are
sealed at rest and never written back into the workspace tree.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from evariste.services.preview import (
    FRONTEND_KINDS, MOBILE_KINDS, NATIVE_KINDS, detect, routes_by_repo,
)
from evariste.services.repo_workspace import ensure_workspace, project_dir
from evariste.core.secrets import seal
from evariste.services.test_database import (
    UnsafeValue,
    check_custom,
    custom_env,
    masked,
    preview_env,
    save_custom,
    with_dotnet_aliases,
)

log = logging.getLogger(__name__)

_ENV_LINE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_SKIP = frozenset({
    "node_modules", ".git", "bin", "obj", "dist", "build",
    ".evariste-preview", "vendor", "__pycache__", ".venv", "venv",
    "tests", "test", ".angular", ".nx", ".next", ".turbo", "coverage",
    "out", "target", ".dart_tool", ".gradle", ".idea", ".vscode",
})
_SCAN_VARS_CACHE: Dict[str, Tuple[float, List[Dict[str, Optional[str]]]]] = {}
_SCAN_VARS_TTL_S = 30.0
_APPSETTINGS_NOISE_PREFIX = (
    "Logging__", "AllowedHosts", "Kestrel__", "Serilog__", "DetailedErrors",
)
_CODE_ENV_PATTERNS = (
    re.compile(r"\bprocess\.env\.([A-Z][A-Z0-9_]{2,})(?:\s*(?:\|\||\?\?)\s*['\"]([^'\"]+)['\"])?"),
    re.compile(r"\bimport\.meta\.env\.(VITE_[A-Z0-9_]+)(?:\s*(?:\|\||\?\?)\s*['\"]([^'\"]+)['\"])?"),
    re.compile(r"\bos\.(?:getenv|environ\.get)\(\s*['\"]([A-Z][A-Z0-9_]{2,})['\"](?:\s*,\s*['\"]([^'\"]+)['\"])?"),
    re.compile(r"\bos\.environ\[\s*['\"]([A-Z][A-Z0-9_]{2,})['\"]\s*\]()"),
    re.compile(r"\bEnvironment\.GetEnvironmentVariable\(\s*['\"]([A-Za-z_][A-Za-z0-9_]{2,})['\"](?:\s*\?\?\s*['\"]([^'\"]+)['\"])?"),
)
_CS_CONN_RE = re.compile(r"\bGetConnectionString\(\s*['\"]([A-Za-z0-9_]+)['\"]\s*\)")
_TS_ENV_OBJ_RE = re.compile(r"export\s+const\s+environment\s*=\s*\{([^}]+)\}", re.DOTALL)
_TS_KV_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*:\s*['\"]([^'\"]*)['\"]")
_TS_API_GETTER_RE = re.compile(
    r"(?:public\s+)?static\s+(?:get\s+)?(general(?:BaseUrl)?|login|getBaseURLLogin|webapp|onboarding|apiSocket|getUrlSocket)\s*\(\s*\)\s*\{[^}]{0,400}?['\"](https?://[^'\"]+)['\"]",
    re.DOTALL,
)
_PYDANTIC_PREFIX_RE = re.compile(r"env_prefix\s*=\s*['\"]([A-Za-z0-9_]+)['\"]")
_PYDANTIC_SIMPLE_RE = re.compile(r"^\s{4}([a-z][a-z0-9_]{2,})\s*:\s*(?:str|int|float|bool)\s*=\s*['\"]([^'\"]+)['\"]", re.M)
_PYDANTIC_FIELD_RE = re.compile(
    r"Field\(\s*default\s*=\s*['\"]([^'\"]+)['\"][^)]*?AliasChoices\(\s*['\"]([A-Z0-9_]+)['\"]",
    re.DOTALL,
)


def parse_env_text(text: str) -> Dict[str, str]:
    """``KEY=value`` lines → dict. ``#`` comments and blanks skipped."""
    out: Dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _ENV_LINE.match(line)
        if not m:
            continue
        key, value = m.group(1), m.group(2).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        out[key] = value
    return out


def parse_appsettings(text: str) -> Dict[str, str]:
    """ASP.NET ``appsettings`` JSON → env vars (``ConnectionStrings__X``).

    Nested objects become ``Section__Key``. Only string / number / bool
    leaves are kept; arrays are skipped.
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise UnsafeValue(f"Invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise UnsafeValue("appsettings root must be a JSON object.")
    out: Dict[str, str] = {}

    def walk(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                key = f"{prefix}__{k}" if prefix else str(k)
                walk(v, key)
        elif isinstance(node, (str, int, float, bool)):
            if prefix:
                out[prefix.replace(":", "__")] = str(node)

    walk(data, "")
    return out


def parse_import(content: str, fmt: str = "auto") -> Dict[str, str]:
    """Parse pasted config. ``auto`` prefers JSON when it looks like it."""
    text = (content or "").strip()
    if not text:
        raise UnsafeValue("Paste a .env or appsettings JSON body.")
    kind = fmt
    if kind == "auto":
        kind = "appsettings" if text.startswith("{") else "env"
    if kind == "appsettings":
        return parse_appsettings(text)
    return parse_env_text(text)


def import_config(
    store: Any,
    tenant_id: str,
    project_id: str,
    content: str,
    *,
    fmt: str = "auto",
    merge: bool = True,
) -> Dict[str, str]:
    """Seal pasted vars as the project's custom preview environment."""
    parsed = with_dotnet_aliases(parse_import(content, fmt))
    if merge:
        existing = custom_env(store, tenant_id, project_id)
        parsed = {**existing, **parsed}
    save_custom(store, tenant_id, project_id, parsed)
    return parsed


def _role(kind: Optional[str]) -> str:
    if kind in NATIVE_KINDS or kind in MOBILE_KINDS:
        return "mobile"
    if kind in FRONTEND_KINDS:
        return "frontend"
    if kind in ("python", "dotnet", "go", "java"):
        return "backend"
    return "unknown"


def _humanize_key(name: str) -> str:
    """``ConnectionStrings__LoginDb`` → ``Login Db``."""
    short = name.split("__")[-1] if "__" in name else name
    short = short.replace("_", " ").replace("-", " ")
    # Split CamelCase: LoginDb → Login Db
    short = re.sub(r"([a-z])([A-Z])", r"\1 \2", short)
    return short.strip() or name


def var_meta(name: str) -> Dict[str, str]:
    """Label + category for Environment UI (connection / url / secret / other)."""
    compact = name.replace("_", "").replace("-", "").lower()
    lower = name.lower()
    if compact.startswith("connectionstrings") or "connectionstring" in compact:
        return {
            "label": f"{_humanize_key(name)} (database)",
            "category": "connection",
        }
    if any(tok in lower for tok in (
        "database_url", "db_url", "sqlserver", "postgres", "mongo",
    )) or lower.endswith("_db") or lower.endswith("dburl"):
        return {"label": f"{_humanize_key(name)} (database)", "category": "connection"}
    if any(tok in lower for tok in (
        "baseurl", "base_url", "apiurl", "api_url", "apihost", "backendurl",
        "frontendurl", "authority", "issuer", "endpoint", "webhook",
    )) or (lower.endswith("_url") and "database" not in lower):
        return {"label": f"{_humanize_key(name)} (URL)", "category": "url"}
    if any(tok in lower for tok in (
        "secret", "password", "passwd", "token", "apikey", "api_key", "private",
    )):
        return {"label": _humanize_key(name), "category": "secret"}
    return {"label": _humanize_key(name), "category": "other"}


def put_vars(
    store: Any,
    tenant_id: str,
    project_id: str,
    *,
    set_vars: Optional[Dict[str, str]] = None,
    unset: Optional[List[str]] = None,
) -> Dict[str, str]:
    """Merge sealed Live overrides. Disk appsettings stay untouched; env wins at spawn."""
    existing = custom_env(store, tenant_id, project_id)
    merged = dict(existing)
    for key in unset or []:
        merged.pop(key, None)
    if set_vars:
        merged.update(with_dotnet_aliases(check_custom(set_vars)))
    if not merged:
        # Clearing everything: stay custom with empty seal so generated SQLite
        # does not silently come back until the user switches mode.
        store.test_db.put(tenant_id, project_id, mode="custom", env_sealed=seal({}))
        return {}
    save_custom(store, tenant_id, project_id, merged)
    # Named DBs for chat keep their own sealed copy — refresh when Secrets change.
    if set_vars:
        try:
            from evariste.services import databases as dbs
            dbs.resync_bound_secrets(store, tenant_id, project_id, set_vars)
        except Exception:
            log.debug("resync named databases from Secrets failed", exc_info=True)
    return merged


def _is_appsettings_noise(key: str) -> bool:
    return any(key == p or key.startswith(p) for p in _APPSETTINGS_NOISE_PREFIX)


def _scan_repo_vars_with_defaults(root: Path) -> List[Dict[str, Optional[str]]]:
    """Scan config files and code for env/config keys and their repo defaults."""
    cache_key = str(root.resolve())
    now = time.monotonic()
    cached = _SCAN_VARS_CACHE.get(cache_key)
    if cached is not None and now - cached[0] < _SCAN_VARS_TTL_S:
        return [dict(r) for r in cached[1]]

    found: Dict[str, Dict[str, Optional[str]]] = {}

    def record(key: str, source: str, default: Optional[str] = None) -> None:
        if not key or len(key) > 120:
            return
        cur = found.get(key)
        if cur is None:
            found[key] = {"name": key, "source": source, "default": default}
        elif not cur.get("default") and default:
            cur["default"] = default

    for dirpath, dirnames, filenames in os.walk(root):
        # Prune ignored directories in-place so os.walk never descends into node_modules/.git/obj.
        dirnames[:] = [d for d in dirnames if d not in _SKIP and not d.startswith(".git")]
        base_dir = Path(dirpath)
        for name in filenames:
            path = base_dir / name
            try:
                rel = str(path.relative_to(root))
            except ValueError:
                rel = name
            if name.startswith(".env"):
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                for k, v in parse_env_text(text).items():
                    record(k, rel, v)
            elif name in ("appsettings.json", "appsettings.Development.json",
                          "appsettings.Local.json"):
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                    for k, v in parse_appsettings(text).items():
                        if not _is_appsettings_noise(k):
                            record(k, rel, v)
                except (OSError, UnsafeValue, json.JSONDecodeError):
                    continue
            elif name in ("environment.ts", "environment.development.ts", "environment.prod.ts"):
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")[:20_000]
                except OSError:
                    continue
                m = _TS_ENV_OBJ_RE.search(text)
                body = m.group(1) if m else text
                for km in _TS_KV_RE.finditer(body):
                    k_raw, v_raw = km.group(1), km.group(2)
                    if k_raw == "production":
                        continue
                    env_key = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", k_raw).upper()
                    record(env_key, rel, v_raw)
            elif path.suffix.lower() in {".py", ".ts", ".tsx", ".js", ".cs"}:
                try:
                    if path.stat().st_size > 150_000:
                        continue
                    text = path.read_text(encoding="utf-8", errors="replace")[:24_000]
                except OSError:
                    continue
                for pat in _CODE_ENV_PATTERNS:
                    for cm in pat.finditer(text):
                        default_val = cm.group(2) if cm.lastindex and cm.lastindex >= 2 else None
                        record(cm.group(1), rel, default_val or None)
                if path.suffix.lower() == ".py" and "BaseSettings" in text:
                    pm = _PYDANTIC_PREFIX_RE.search(text)
                    prefix = pm.group(1) if pm else ""
                    for fm in _PYDANTIC_FIELD_RE.finditer(text):
                        record(fm.group(2), rel, fm.group(1))
                    for sm in _PYDANTIC_SIMPLE_RE.finditer(text):
                        fname, fval = sm.group(1), sm.group(2)
                        if fname in {"app_name", "environment", "session_cookie"}:
                            continue
                        record(f"{prefix}{fname.upper()}", rel, fval)
                if path.suffix.lower() in {".ts", ".js"} and "connection" in name.lower():
                    for gm in _TS_API_GETTER_RE.finditer(text):
                        raw_name, raw_url = gm.group(1), gm.group(2)
                        clean = re.sub(r"^(?:get|base|url)+", "", raw_name, flags=re.I) or raw_name
                        clean = re.sub(r"(?:BaseUrl|Url)$", "", clean) or clean
                        snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", clean).upper()
                        key_name = re.sub(r"_URL_URL$", "_URL", f"API_{snake}_URL")
                        record(key_name, rel, raw_url)
                if path.suffix.lower() == ".cs":
                    for cm in _CS_CONN_RE.finditer(text):
                        record(f"ConnectionStrings__{cm.group(1)}", rel, None)

    try:
        from evariste.services.preview import declared_env
        for k, v in declared_env(root).items():
            record(k, "pyproject.toml [tool.evariste.env]", v)
    except Exception:  # noqa: BLE001 — detection must never break the tab
        pass
    result = [found[k] for k in sorted(found)]
    _SCAN_VARS_CACHE[cache_key] = (now, result)
    return [dict(r) for r in result]


def _detected_vars(root: Path) -> List[Dict[str, str]]:
    """Key names + which file declared them. Values from disk are never returned."""
    return [
        {"name": str(r["name"]), "source": str(r["source"])}
        for r in _scan_repo_vars_with_defaults(root)
    ]


def repo_default_env(root: Path) -> Dict[str, str]:
    """Non-secret URL defaults declared in a repo (appsettings, config.py, fly.toml, .env)."""
    out: Dict[str, str] = {}
    if not root.is_dir():
        return out
    for row in _scan_repo_vars_with_defaults(root):
        name = str(row.get("name") or "")
        default = row.get("default")
        if not name or not default:
            continue
        val = str(default).strip()
        if val.startswith(("http://", "https://")) and var_meta(name).get("category") != "connection":
            out[name] = val
    return out


def _http_links(graph: Any) -> List[Dict[str, str]]:
    nodes = getattr(graph, "nodes", {}) or {}
    links: List[Dict[str, str]] = []
    seen: set[Tuple[str, str, str]] = set()
    for edge in getattr(graph, "edges", []) or []:
        if getattr(edge, "kind", None) != "calls_http":
            continue
        src = nodes.get(edge.source)
        tgt = nodes.get(edge.target)
        if src is None or tgt is None:
            continue
        fr = getattr(src, "repo", None) or ""
        to = getattr(tgt, "repo", None) or ""
        route = getattr(tgt, "route", None) or getattr(edge, "label", None) or tgt.id
        key = (fr, to, str(route))
        if not fr or not to or key in seen:
            continue
        seen.add(key)
        links.append({"from_repo": fr, "to_repo": to, "route": str(route)})
    links.sort(key=lambda L: (L["from_repo"], L["to_repo"], L["route"]))
    return links[:80]


def _inferred_links(apps: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Front→back when the graph has no ``calls_http`` yet: every frontend
    to each backend route (capped). Better than an empty map after attach."""
    fronts = [a for a in apps if a.get("role") == "frontend"]
    backs = [a for a in apps if a.get("role") == "backend" and a.get("routes")]
    out: List[Dict[str, str]] = []
    for front in fronts:
        for back in backs:
            for route in (back.get("routes") or [])[:8]:
                out.append({
                    "from_repo": front["repo"],
                    "to_repo": back["repo"],
                    "route": route,
                })
                if len(out) >= 40:
                    return out
    return out


def reveal_project_vars(
    store: Any,
    tenant_id: str,
    project_id: str,
) -> Dict[str, str]:
    """Return unmasked values for the project's sealed overrides + repo defaults.

    Never returns host server ``os.environ`` values — only the project's
    sealed custom env, generated SQLite URL, and defaults declared in the
    project's own checkouts.
    """
    out: Dict[str, str] = {}
    session = ensure_workspace(tenant_id=tenant_id, project_id=project_id, store=store)
    if session is not None:
        for repo in session.repos:
            path = Path(repo.path) if not isinstance(repo.path, Path) else repo.path
            if not path.is_dir():
                path = project_dir(tenant_id, project_id) / repo.name.replace("/", "__")
            if not path.is_dir():
                continue
            for item in _scan_repo_vars_with_defaults(path):
                name = str(item.get("name") or "")
                default = item.get("default")
                if name and default and name not in out:
                    out[name] = str(default)
    applied = preview_env(store, tenant_id, project_id) or {}
    for k, v in with_dotnet_aliases(applied).items():
        if k == "EVARISTE_TEST_DB":
            continue
        val = str(v).strip()
        if val and val.lower() not in {"none", "null", "undefined"}:
            out[k] = val
    return out


def infer_project_vars(
    store: Any,
    tenant_id: str,
    project_id: str,
) -> Dict[str, str]:
    """Seal defaults found in each repo's own config files (appsettings, .env).

    Secrets never go to a model: only what the repos already commit is copied
    into the project's sealed environment. User-set values always win.
    """
    session = ensure_workspace(tenant_id=tenant_id, project_id=project_id, store=store)
    inferred: Dict[str, str] = {}

    if session is not None:
        for repo in session.repos:
            path = Path(repo.path) if not isinstance(repo.path, Path) else repo.path
            if not path.is_dir():
                path = project_dir(tenant_id, project_id) / repo.name.replace("/", "__")
            if not path.is_dir():
                continue
            for item in _scan_repo_vars_with_defaults(path)[:60]:
                k = str(item.get("name") or "")
                v = item.get("default")
                if k and v:
                    inferred.setdefault(k, str(v))

    if not inferred:
        return custom_env(store, tenant_id, project_id)

    # Merge with existing custom overrides (user-set values always take precedence).
    existing = custom_env(store, tenant_id, project_id)
    merged: Dict[str, str] = {}
    for k, v in inferred.items():
        try:
            checked = check_custom({k: v})
            merged.update(checked)
        except UnsafeValue:
            continue
    merged.update(existing)
    if merged:
        save_custom(store, tenant_id, project_id, with_dotnet_aliases(merged))
    return merged


def build_view(
    store: Any,
    tenant_id: str,
    project_id: str,
    *,
    graph: Any = None,
) -> Dict[str, Any]:
    """One payload for the Environment tab."""
    from evariste.services.test_database import custom_env as _ce

    row = store.test_db.get(tenant_id, project_id)
    applied_raw = preview_env(store, tenant_id, project_id) or {}
    applied_raw = with_dotnet_aliases(applied_raw)
    # Generated mode has no sealed custom; still expose aliases in the view.
    applied = masked(applied_raw) if applied_raw else {}

    session = ensure_workspace(tenant_id=tenant_id, project_id=project_id, store=store)
    routes = routes_by_repo(graph) if graph is not None else {}
    from evariste.services import preview_recipes as pr
    recipes = pr.load_all(store, tenant_id, project_id)
    apps: List[Dict[str, Any]] = []
    all_declared: set[str] = set()
    repo_scans: List[Tuple[Any, Path, Optional[Any], Optional[str], str, List[Dict[str, Optional[str]]]]] = []
    if session is not None:
        for repo in session.repos:
            path = Path(repo.path) if not isinstance(repo.path, Path) else repo.path
            if not path.is_dir():
                # RepoHead uses .path — ApplyRepo too. Fall back to project layout.
                path = project_dir(tenant_id, project_id) / repo.name.replace("/", "__")
            recipe = recipes.get(repo.name)
            spec = detect(path, "/live/") if path.is_dir() and recipe is None else None
            kind = (recipe.kind if recipe else None) or (spec.kind if spec else None)
            role = (recipe.role if recipe and recipe.role != "unknown" else None) or _role(kind)
            scanned = _scan_repo_vars_with_defaults(path)[:80] if path.is_dir() else []
            for r_v in scanned:
                if r_v.get("name"):
                    all_declared.add(str(r_v["name"]))
            repo_scans.append((repo, path, recipe, kind, role, scanned))

        have = set(applied_raw)
        for idx, (repo, _path, recipe, kind, role, scanned) in enumerate(repo_scans):
            vars_out: List[Dict[str, Any]] = []
            for row_v in scanned:
                name = str(row_v["name"] or "")
                if not name:
                    continue
                default_val = row_v.get("default")
                meta = var_meta(name)
                val_masked = applied.get(name) or (
                    masked({name: str(default_val)}).get(name) if default_val else None
                )
                vars_out.append({
                    "name": name,
                    "value": val_masked,
                    "source": str(row_v["source"] or ""),
                    "is_set": (name in have) or bool(default_val),
                    "label": meta["label"],
                    "category": meta["category"],
                })
            # Surface custom sealed keys not declared in ANY repo on the first service only,
            # so repo-specific keys never get falsely attributed to other services.
            if idx == 0:
                for name in sorted(applied_raw):
                    if name in all_declared or name == "EVARISTE_TEST_DB":
                        continue
                    meta = var_meta(name)
                    vars_out.append({
                        "name": name,
                        "value": applied.get(name),
                        "source": "Custom secret",
                        "is_set": True,
                        "label": meta["label"],
                        "category": meta["category"],
                    })
            expected = [v["name"] for v in vars_out]
            missing = [v["name"] for v in vars_out if not v["is_set"]]
            apps.append({
                "repo": repo.name,
                "role": role,
                "kind": kind,
                "routes": list(routes.get(repo.name, []))[:40],
                "expected_keys": expected[:60],
                "missing_keys": missing[:40],
                "vars": vars_out,
                "launch_cmd": " ".join(recipe.cmd) if recipe else None,
                "health_path": recipe.health_path if recipe else None,
                "recipe_source": recipe.source if recipe else None,
                "recipe_verified": bool(recipe and recipe.verified_at and not recipe.last_error),
            })

    sources: List[str] = []
    if row.mode == "generated" and (row.summary or {}).get("url"):
        sources.append("ORM → generated SQLite")
    if row.mode == "custom" and row.env_sealed:
        sources.append("Sealed custom variables")
    if any(a["vars"] for a in apps):
        sources.append("Detected .env / appsettings / pyproject.toml keys")

    links = _http_links(graph) if graph is not None else []
    if not links:
        inferred = _inferred_links(apps)
        if inferred:
            links = inferred

    # Highlight URL vars that correspond to sibling Live services, and auto-seal
    # any production URLs onto those local Live bases so Secrets match what runs.
    live_url_changes: List[str] = []
    preview_restarted = False
    try:
        from evariste.services import live_urls as _lu
        from evariste.services.preview import reapply_env
        from evariste.services.preview_recipes import fixed_port_for

        used_ports: set[int] = set()
        ports: Dict[str, int] = {}
        for app in apps:
            recipe = recipes.get(app["repo"])
            if recipe and getattr(recipe, "port", 0):
                ports[app["repo"]] = int(recipe.port)
                used_ports.add(int(recipe.port))
            else:
                ports[app["repo"]] = fixed_port_for(project_id, app["repo"], used_ports)
        public_root = _lu.abs_live_root(store, tenant_id, project_id)
        services = _lu.plan_services(apps, ports=ports, public_root=public_root)
        values_for_annotate = dict(applied_raw)
        for _repo, path, _recipe, _kind, _app_role, scanned in repo_scans:
            for row_v in scanned:
                name = str(row_v.get("name") or "")
                default_val = row_v.get("default")
                if name and default_val and name not in values_for_annotate:
                    values_for_annotate[name] = str(default_val)
        _lu.attach_hosts(services, values_for_annotate)
        to_seal = _lu.annotate_vars(apps, values_for_annotate, services, links=links)
        if to_seal:
            put_vars(store, tenant_id, project_id, set_vars=to_seal)
            applied_raw.update(to_seal)
            applied_raw = with_dotnet_aliases(applied_raw)
            applied = masked(applied_raw)
            for app in apps:
                for row_v in app.get("vars") or []:
                    k = str(row_v.get("name") or "")
                    if k in to_seal:
                        row_v["value"] = applied.get(k)
                        row_v["is_set"] = True
            live_url_changes = [
                f"{k} → {to_seal[k]}" for k in sorted(to_seal)
            ]
            try:
                preview_restarted = bool(
                    reapply_env(tenant_id, project_id, applied_raw, recipes=recipes)
                )
            except Exception:
                pass
    except Exception:
        pass

    summary = row.summary or {}
    return {
        "mode": row.mode,
        "engine": summary.get("engine"),
        "url": summary.get("url"),
        "built_at": summary.get("built_at"),
        "tables": summary.get("tables") or [],
        "custom": masked(_ce(store, tenant_id, project_id)),
        "applied": applied,
        "applied_names": sorted(applied_raw),
        "apps": apps,
        "links": links,
        "sources": sources,
        "preview_restarted": preview_restarted,
        "live_url_changes": live_url_changes,
    }
