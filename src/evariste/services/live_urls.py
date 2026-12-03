"""Point inter-service env URLs at this project's Live apps.

Sealed Secrets and repo config defaults often hold production hosts
(``https://admin.example.com``) or fixed developer localhost ports
(``http://localhost:5100/``, ``http://localhost:4300/``). Under Live every
service runs on its Évariste port and public ``/p/{hash}/`` path; those URLs
must become the sibling's Live address (``http://127.0.0.1:{port}`` for
backends, ``/p/{hash}/{slug}/`` for frontends) so
microservices and back↔front redirects reach each other.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse, urlunparse

from evariste.services.environment import var_meta

_HTTP = re.compile(r"^https?://", re.I)
_FRONTEND_KINDS = ("angular", "vite", "node", "flutter", "expo")
_GENERIC_TOKENS = frozenset({
    "backend", "back", "frontend", "front", "end", "service", "svc",
    "server", "client", "app", "web", "new", "old", "core", "main",
})
_ROLE_WORDS = _GENERIC_TOKENS | frozenset({
    "api", "login", "auth", "admin", "mvp", "portal", "gateway",
    "proxy", "worker", "cron", "db", "data", "test", "demo",
})
_FRONT_VAR_TOKENS = frozenset({
    "frontend", "webapp", "clienturl", "onboarding", "cors", "corsorigins",
})


def _slug_of(repo: str) -> str:
    return re.sub(r"[^a-z0-9-]+", "-", repo.split("/")[-1].lower()).strip("-") or "app"


def _tokens(text: str) -> List[str]:
    camel = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text or "")
    return [t for t in re.findall(r"[a-z0-9]+", camel.lower()) if t]


def public_origin() -> str:
    return (os.environ.get("EVARISTE_PUBLIC_URL") or "").rstrip("/")


def abs_live_root(store: Any, tenant_id: str, project_id: str) -> str:
    """``http://localhost:8080/p/{hash}/`` (or relative ``/p/{hash}/``)."""
    from evariste.services.views import _live_public_base

    path = _live_public_base(store, tenant_id, project_id)
    if not path.endswith("/"):
        path += "/"
    origin = public_origin()
    return f"{origin}{path}" if origin else path


def _host(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower()
    except Exception:
        return ""


def _port(url: str) -> Optional[int]:
    try:
        return urlparse(url).port
    except Exception:
        return None


def _is_url(value: str) -> bool:
    return bool(_HTTP.match((value or "").strip()))


def _swap_origin(url: str, new_origin: str) -> str:
    """Keep path/query/fragment; replace scheme://host[:port] (and Live path prefix)."""
    raw = (url or "").strip()
    if not _is_url(raw) or not new_origin:
        return raw
    try:
        u = urlparse(raw)
    except Exception:
        return raw
    base = new_origin.rstrip("/")
    if "://" not in base:
        prefix = base if base.startswith("/") else f"/{base}"
        if not prefix.endswith("/"):
            prefix += "/"
        rest = (u.path or "/").lstrip("/")
        return prefix + rest + (f"?{u.query}" if u.query else "") + (f"#{u.fragment}" if u.fragment else "")
    b = urlparse(base + "/" if "://" in base and base.count("/") == 2 else base)
    if b.hostname in ("127.0.0.1", "localhost"):
        # Preserve whether the original URL had a trailing slash when path is empty.
        path = u.path if u.path else ("/" if raw.endswith("/") else "")
        return urlunparse((b.scheme, b.netloc, path, u.params, u.query, u.fragment))
    prefix = b.path if b.path.endswith("/") else (b.path + "/" if b.path else "/")
    rest = (u.path or "").lstrip("/")
    # Avoid duplicating the slug if raw already started with prefix.
    if u.path and u.path.startswith(prefix.rstrip("/")):
        path = u.path
    else:
        path = prefix + rest if rest else prefix
    return urlunparse((b.scheme, b.netloc, path, u.params, u.query, u.fragment))


def plan_services(
    apps: List[Dict[str, Any]],
    *,
    ports: Optional[Dict[str, int]] = None,
    public_root: str = "",
    many_fronts: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """One row per Live app: slug, role, kind, tokens, dev_ports, planned Live URL."""
    fronts = [
        a for a in apps
        if (a.get("kind") or "") in _FRONTEND_KINDS or a.get("role") == "frontend"
    ]
    if many_fronts is None:
        many_fronts = len(fronts) > 1
    root = public_root if public_root.endswith("/") else (public_root + "/" if public_root else "")
    out: List[Dict[str, Any]] = []
    for app in apps:
        repo = str(app.get("repo") or "")
        if not repo:
            continue
        slug = _slug_of(repo)
        kind = str(app.get("kind") or "")
        role = str(app.get("role") or "unknown")
        port = int((ports or {}).get(repo) or 0)
        is_front = kind in _FRONTEND_KINDS or role == "frontend"
        if is_front:
            live_url = f"{root}{slug}/" if many_fronts and root else root
        else:
            live_url = f"http://127.0.0.1:{port}" if port else ""
        slug_toks = set(_tokens(slug))
        distinct = slug_toks - _GENERIC_TOKENS
        dev_ports: Set[int] = set(app.get("dev_ports") or [])
        if is_front:
            if "admin" in slug_toks:
                dev_ports.add(4500)
            else:
                dev_ports.update({4300, 4200, 5173, 5174, 3000})
        else:
            if "login" in slug_toks or "auth" in slug_toks:
                dev_ports.add(5100)
            else:
                dev_ports.update({5200, 8000, 8080, 5000})
        out.append({
            "repo": repo,
            "slug": slug,
            "kind": kind,
            "role": role,
            "port": port,
            "live_url": live_url,
            "hosts": [],
            "frontend": is_front,
            "slug_tokens": slug_toks,
            "distinct_tokens": distinct,
            "unique_tokens": set(),
            "dev_ports": dev_ports,
        })
    # Compute tokens unique among services of the same side (frontend vs backend).
    for is_front in (True, False):
        side = [s for s in out if s["frontend"] == is_front]
        for svc in side:
            other_toks = set().union(*(o["distinct_tokens"] for o in side if o is not svc))
            svc["unique_tokens"] = svc["distinct_tokens"] - other_toks
    return out


def _project_brand_tokens(services: List[Dict[str, Any]]) -> Set[str]:
    """Brand/org tokens that identify this project's own domains (never third-party APIs)."""
    toks: Set[str] = set()
    for svc in services:
        repo = svc.get("repo") or ""
        if "/" in repo:
            owner = repo.split("/", 1)[0].lower()
            for t in _tokens(owner):
                if len(t) >= 3 and t not in _ROLE_WORDS:
                    toks.add(t)
        for t in svc.get("distinct_tokens") or _tokens(svc.get("slug") or ""):
            if len(t) >= 4 and t not in _ROLE_WORDS:
                toks.add(t)
    return toks


def _is_project_host(host: str, services: List[Dict[str, Any]], brand_tokens: Set[str]) -> bool:
    if not host or host in ("localhost", "127.0.0.1"):
        return False
    if any(host in (s.get("hosts") or []) for s in services):
        return True
    flat = host.replace(".", " ").replace("-", " ")
    host_toks = set(_tokens(flat))
    for bt in brand_tokens:
        if len(bt) >= 3 and (bt in host_toks or bt in host):
            return True
    return False


def attach_hosts(services: List[Dict[str, Any]], env: Dict[str, str]) -> None:
    """Guess each service's production hostname(s) from URL-shaped env values."""
    brand = _project_brand_tokens(services)
    has_socket_svc = any("socket" in (s.get("slug_tokens") or set()) for s in services)
    for key, val in (env or {}).items():
        if not _is_url(val):
            continue
        h = _host(val)
        if not h or h in ("localhost", "127.0.0.1"):
            continue
        if ("socket" in h or "socket" in key.lower()) and not has_socket_svc:
            continue
        if not _is_project_host(h, services, brand):
            continue
        flat_host = h.replace(".", "").replace("-", "")
        best: Optional[Tuple[int, Dict[str, Any]]] = None
        for svc in services:
            # Don't attach an api.* / back* host to a frontend service.
            if svc["frontend"] and (h.startswith(("api.", "back")) or "-backend" in h):
                continue
            score = 0
            slug = svc["slug"]
            short = slug.replace("-", "")
            if short and short in flat_host:
                score += 6
            for ut in svc.get("unique_tokens") or ():
                if len(ut) >= 3 and ut in h:
                    score += 5
                elif len(ut) >= 3:
                    # A specialized service (e.g. login) whose unique token is absent from the host
                    # yields to the general service on a general host (e.g. backend-api-...).
                    score -= 1
            for dt in svc.get("distinct_tokens") or ():
                if len(dt) >= 3 and dt in h:
                    score += 3
            if not svc["frontend"] and any(w in h for w in ("back", "api", "login")):
                score += 2
            if svc["frontend"] and any(w in h for w in ("admin", "cuenta", "share", "web", "app")):
                score += 2
            if score and (best is None or score > best[0]):
                best = (score, svc)
        if best is not None and h not in best[1]["hosts"]:
            best[1]["hosts"].append(h)


def _loopback_service(url: str, services: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """When a URL was already auto-sealed onto ``127.0.0.1:{port}``, find that sibling."""
    if not _is_url(url) or _host(url) not in ("127.0.0.1", "localhost"):
        return None
    port = _port(url)
    if not port:
        return None
    for svc in services:
        if int(svc.get("port") or 0) == int(port):
            return svc
    return None


def _live_path_service(url: str, services: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """When a URL was already auto-sealed onto ``/p/{hash}/...``, find that frontend."""
    if not _is_url(url):
        return None
    try:
        path = urlparse(url).path or ""
    except Exception:
        return None
    if "/p/" not in path:
        return None
    fronts = [s for s in services if s["frontend"]]
    for svc in fronts:
        if f"/{svc['slug']}/" in path or path.rstrip("/").endswith(f"/{svc['slug']}"):
            return svc
    return fronts[0] if len(fronts) == 1 else None


def _wants_frontend(var_name: str, url: str, services: List[Dict[str, Any]]) -> bool:
    vtoks = set(_tokens(var_name))
    flat_name = (var_name or "").lower().replace("_", "").replace("-", "")
    if any(ft in flat_name for ft in _FRONT_VAR_TOKENS):
        return True
    if "web" in vtoks and "app" in vtoks:
        return True
    if _is_url(url):
        h = _host(url)
        p = _port(url)
        if h in ("127.0.0.1", "localhost") and p:
            front_ports = set().union(*(s.get("dev_ports") or set() for s in services if s["frontend"]))
            back_ports = set().union(*(s.get("dev_ports") or set() for s in services if not s["frontend"]))
            if p in front_ports and p not in back_ports:
                return True
        for svc in services:
            if svc["frontend"] and h and h in (svc.get("hosts") or []):
                return True
    return False


def match_service(
    url: str,
    services: List[Dict[str, Any]],
    *,
    var_name: str = "",
    from_repo: str = "",
    links: Optional[List[Dict[str, str]]] = None,
) -> Optional[Dict[str, Any]]:
    """Which sibling (or self) service this URL var is meant to reach."""
    if not _is_url(url) and not var_name:
        return None
    has_socket_svc = any("socket" in (s.get("slug_tokens") or set()) for s in services)
    host = _host(url) if _is_url(url) else ""
    if ("socket" in (var_name or "").lower() or "socket" in host) and not has_socket_svc:
        return None

    by_port = _loopback_service(url, services)
    if by_port is not None:
        return by_port
    by_live_path = _live_path_service(url, services)
    if by_live_path is not None:
        return by_live_path

    is_local = host in ("127.0.0.1", "localhost")
    brand = _project_brand_tokens(services)
    # Never rewrite external third-party URLs (Mistral, Auth0, OAuth providers, etc.).
    if _is_url(url) and not is_local and not _is_project_host(host, services, brand):
        return None

    path = ""
    if _is_url(url):
        try:
            path = (urlparse(url).path or "").lower()
        except Exception:
            path = ""
    port = _port(url) if is_local else None
    vtoks = set(_tokens(var_name))
    path_toks = set(_tokens(path))
    host_toks = set(_tokens(host.replace(".", " "))) if host and not is_local else set()
    all_toks = vtoks | path_toks | host_toks
    flat_name = (var_name or "").lower().replace("-", "").replace("_", "")

    wants_front = _wants_frontend(var_name, url, services)
    pool = [s for s in services if s["frontend"] == wants_front]
    if not pool:
        pool = list(services)

    # 1. Exact localhost dev port match (e.g. :5100 -> login, :5200 -> mvp, :4300 -> frontend-mvp, :4500 -> admin).
    if is_local and port:
        port_hits = [s for s in pool if port in (s.get("dev_ports") or set())]
        if len(port_hits) == 1:
            return port_hits[0]

    # 2. Only one service in the target role (e.g. 1 frontend for ACME_FRONTEND_URL, or 1 backend for ACME_API_URL).
    if len(pool) == 1:
        only = pool[0]
        if wants_front or is_local or host in (only.get("hosts") or []) or any(
            tok in flat_name for tok in ("api", "backend", "login", "base", "url", "host", "service")
        ):
            return only

    # 3. Score candidates in the target role pool.
    scored: List[Tuple[int, Dict[str, Any]]] = []
    for svc in pool:
        if from_repo and svc["repo"] == from_repo and not wants_front and "public" not in flat_name and len(pool) > 1:
            continue
        score = 0
        if host and host in (svc.get("hosts") or []):
            score += 8
        for ut in svc.get("unique_tokens") or ():
            if ut in all_toks or (len(ut) >= 4 and ut in flat_name):
                score += 6
        if is_local and port and port in (svc.get("dev_ports") or set()):
            score += 5
        if svc["slug"] and svc["slug"] in path:
            score += 4
        short = svc["slug"].replace("-", "")
        if short and (short in flat_name or short in host.replace(".", "").replace("-", "")):
            score += 4
        for dt in svc.get("distinct_tokens") or ():
            if dt in all_toks:
                score += 2
        if from_repo and svc["repo"] != from_repo:
            score += 1
        if score > 1:
            scored.append((score, svc))
    if scored:
        scored.sort(key=lambda x: (-x[0], x[1]["repo"] == from_repo))
        return scored[0][1]

    # 4. Graph HTTP links from this repo to a backend.
    if not wants_front and from_repo and links:
        targets = [L["to_repo"] for L in links if L.get("from_repo") == from_repo]
        linked_backs = [s for s in pool if s["repo"] in targets and s["repo"] != from_repo]
        if len(linked_backs) == 1:
            return linked_backs[0]

    # 5. Backend-to-backend sibling fallback (e.g. BaseURL__backadmin on backend-login-mvp -> backend-mvp-new).
    if not wants_front and from_repo:
        other_backs = [s for s in pool if s["repo"] != from_repo]
        if len(other_backs) == 1:
            return other_backs[0]
        # Frontend calling "general" / "base" API when multiple backends exist -> pick the non-login main backend.
        general_backs = [
            s for s in other_backs
            if not ({"login", "auth"} & (s.get("unique_tokens") or set()))
        ]
        if len(general_backs) == 1:
            return general_backs[0]
    if wants_front and pool:
        # Generic webApp/frontend var when multiple frontends exist -> pick the non-admin main frontend.
        main_fronts = [
            s for s in pool
            if "admin" not in (s.get("unique_tokens") or set())
        ]
        if len(main_fronts) == 1:
            return main_fronts[0]
    return None


def _is_already_live(raw: str, live: str, target: Dict[str, Any]) -> bool:
    if raw.rstrip("/") == live.rstrip("/"):
        return True
    if not target.get("frontend") and _host(raw) in ("127.0.0.1", "localhost") and target.get("port"):
        if _port(raw) == int(target["port"]):
            return True
    return False


def rewrite_env(
    env: Dict[str, str],
    services: List[Dict[str, Any]],
    *,
    for_repo: str = "",
    links: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, str]:
    """Return env with inter-service HTTP URLs pointed at Live siblings."""
    out = dict(env)
    for key, value in list(out.items()):
        if not _is_url(value):
            continue
        meta = var_meta(key)
        if meta.get("category") in ("connection", "secret"):
            continue
        target = match_service(value, services, var_name=key, from_repo=for_repo, links=links)
        if target is None or not target.get("live_url"):
            continue
        # Don't rewrite a backend's own URL onto itself unless it was a stale localhost/public URL.
        if for_repo and target["repo"] == for_repo and not target["frontend"]:
            if "public" not in key.lower() and _host(value) not in ("localhost", "127.0.0.1"):
                continue
        out[key] = _swap_origin(value, target["live_url"])
    return out


def annotate_vars(
    apps: List[Dict[str, Any]],
    values: Dict[str, str],
    services: List[Dict[str, Any]],
    *,
    links: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, str]:
    """Mutate each app's ``vars`` rows: set ``live_service`` / ``live_url``.

    Returns ``{var_name: live_url}`` for every URL that still had a non-Live
    value so ``build_view`` can auto-seal them and alert the user.
    """
    auto_sealed: Dict[str, str] = {}
    for app in apps:
        repo = str(app.get("repo") or "")
        for row in app.get("vars") or []:
            name = str(row.get("name") or "")
            raw = values.get(name) or ""
            if not _is_url(raw):
                continue
            if var_meta(name).get("category") in ("connection", "secret"):
                continue
            target = match_service(raw, services, var_name=name, from_repo=repo, links=links)
            if target is None or not target.get("live_url"):
                continue
            if target["repo"] == repo and not target["frontend"] and "public" not in name.lower():
                continue
            live = _swap_origin(raw, target["live_url"])
            row["live_service"] = target["slug"]
            row["live_url"] = live
            if not _is_already_live(raw, live, target) and name not in auto_sealed:
                auto_sealed[name] = live
    return auto_sealed


def services_for_session(
    session_services: List[Any],
    *,
    public_root: str = "",
) -> List[Dict[str, Any]]:
    """Build a plan from a running PreviewSession's services."""
    apps = [
        {
            "repo": getattr(s, "repo", ""),
            "kind": getattr(s, "kind", ""),
            "role": "frontend" if getattr(s, "frontend", False) else "backend",
            "dev_ports": list(getattr(s, "ports", None) or []),
        }
        for s in session_services
    ]
    ports = {getattr(s, "repo", ""): int(getattr(s, "port", 0) or 0) for s in session_services}
    return plan_services(apps, ports=ports, public_root=public_root)


def planned_ports(
    project_id: str,
    repo_specs: List[Tuple[str, Any]],
    recipes: Optional[Dict[str, Any]] = None,
) -> Dict[str, int]:
    """Deterministic ports for each repo (recipe pin, else fixed_port_for)."""
    from evariste.services.preview_recipes import fixed_port_for

    used: set[int] = set()
    out: Dict[str, int] = {}
    for name, spec in repo_specs:
        if recipes and name in recipes and getattr(recipes[name], "port", 0):
            port = int(recipes[name].port)
        elif spec is not None and getattr(spec, "port", None):
            port = int(spec.port)
        else:
            port = fixed_port_for(project_id, name, used)
        used.add(port)
        out[name] = port
    return out
