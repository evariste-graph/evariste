"""The data a project's previews and chat work against, in plain words.

Each service's database variables are read (host and database name, never
the password) and sorted into production, test, local or generated. The
team describes what it wants in a sentence or two (``brief``); Évariste
reads it into a ``plan``: which database counts as what, how test accounts
work, and whether a migration on production needs asking first. The chat's
system prompt carries the plan, so the agent follows it.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional
from urllib.parse import unquote, urlparse

log = logging.getLogger(__name__)

KINDS = ("production", "test", "local", "generated")
MIGRATIONS = ("ask", "allowed", "never")

_DB_KEY = re.compile(
    r"(^ConnectionStrings__)|((^|_)(DATABASE|DB|POSTGRES|PG|MYSQL|MONGO|MONGODB|SQL|SQLSERVER|REDIS)(_|$))",
    re.IGNORECASE)
_URL_SCHEMES = ("postgres", "postgresql", "mysql", "mariadb", "mongodb", "mongodb+srv",
                "sqlserver", "mssql", "redis", "rediss", "sqlite")
_TESTISH = re.compile(r"test|staging|stage|dev|qa|sandbox|demo|preview", re.IGNORECASE)
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1", "host.docker.internal", "(localdb)"}


def is_db_key(name: str) -> bool:
    return bool(_DB_KEY.search(name))


def parse_connection(value: str) -> Optional[Dict[str, str]]:
    """``{engine, host, database}`` from a URL or an ADO.NET string; None
    when the value is not a connection. Credentials are dropped."""
    v = (value or "").strip().strip('"').strip("'")
    if not v:
        return None
    if "://" in v:
        u = urlparse(v)
        scheme = u.scheme.lower()
        if not any(scheme.startswith(s) for s in _URL_SCHEMES):
            return None
        engine = ("postgres" if scheme.startswith("postgres") else
                  "mongodb" if scheme.startswith("mongodb") else
                  "redis" if scheme.startswith("redis") else
                  "sqlserver" if scheme in ("sqlserver", "mssql") else scheme)
        if scheme == "sqlite":
            return {"engine": "sqlite", "host": "", "database": unquote(u.path.rsplit("/", 1)[-1])}
        return {"engine": engine, "host": u.hostname or "", "database": unquote(u.path.lstrip("/")).split("?")[0]}
    parts = {}
    for chunk in v.split(";"):
        if "=" in chunk:
            k, _, val = chunk.partition("=")
            parts[k.strip().lower()] = val.strip()
    host = parts.get("server") or parts.get("data source") or parts.get("host") or parts.get("address")
    db = parts.get("database") or parts.get("initial catalog")
    if not host and not db:
        return None
    if host and host.lower().endswith((".db", ".sqlite", ".sqlite3")) and not db:
        return {"engine": "sqlite", "host": "", "database": host.rsplit("/", 1)[-1]}
    host = (host or "").replace("tcp:", "")
    return {"engine": "postgres" if "port" in parts and "username" in parts else "sqlserver",
            "host": host.split(",")[0], "database": db or ""}


def guess_kind(var: str, conn: Dict[str, str]) -> str:
    if conn["engine"] == "sqlite" or var == "EVARISTE_TEST_DB":
        return "generated"
    host = conn["host"].lower()
    if host in _LOCAL_HOSTS or host.startswith("localhost") or host.startswith("(localdb)"):
        return "local"
    if _TESTISH.search(conn["database"]) or _TESTISH.search(var):
        return "test"
    return "production"


def detect_sources(store: Any, tenant_id: str, project_id: str) -> List[Dict[str, Any]]:
    """Every database a service points at: sealed secrets and named connections.

    Host and database name only — never a password. Generated SQLite is omitted;
    named connections are the source of truth for instances.
    """
    from evariste.services.environment import build_view, reveal_project_vars

    view = build_view(store, tenant_id, project_id)
    values = reveal_project_vars(store, tenant_id, project_id)
    out: List[Dict[str, Any]] = []
    for app in view["apps"]:
        service = str(app["repo"]).split("/")[-1]
        for v in app.get("vars") or []:
            name = str(v.get("name") or "")
            if not is_db_key(name):
                continue
            conn = parse_connection(values.get(name, ""))
            if conn is None:
                continue
            out.append({
                "service": service, "repo": app["repo"], "var": name, "file": v.get("source") or "",
                **conn, "kind": guess_kind(name, conn), "source": "detected", "role": "",
            })
    try:
        for row in store.databases.list(tenant_id, project_id):
            from evariste.services.databases import describe
            d = describe(row)
            if d.get("kind") not in ("production", "test"):
                continue
            services = [b.get("service") for b in (d.get("bindings") or []) if b.get("service")]
            out.append({
                "service": ", ".join(services) or d["name"], "repo": "", "var": d["name"],
                "file": "connection", "engine": d.get("engine") or "", "host": d.get("host") or "",
                "database": d.get("database") or d["name"], "kind": d["kind"],
                "source": "detected", "role": d.get("notes") or "",
            })
    except Exception:
        log.debug("named databases unavailable for data environment", exc_info=True)
    return out


def _rule_hits(match: str, s: Dict[str, Any]) -> bool:
    """``AUTHDB`` matches ``AUTHDB_TEST``; ``TENANT*`` is a prefix."""
    raw = (match or "").strip()
    if len(raw) < 2:
        return False
    fields = (s.get("database") or "", s.get("var") or "", s.get("service") or "", s.get("role") or "")
    if "*" in raw:
        # ``TENANT*`` / ``*TEST`` → prefix / suffix on the database (or var) name.
        escaped = re.escape(raw).replace(r"\*", ".*")
        rx = re.compile(f"^{escaped}$", re.IGNORECASE)
        return any(rx.match(f) for f in fields if f)
    m = raw.lower()
    if len(m) < 4:
        return False
    return any(m == f.lower() or m in f.lower() or f.lower() in m for f in fields if f)


def apply_plan(sources: List[Dict[str, Any]], plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The plan's word wins over the guess: a source it names takes its kind."""
    rules = plan.get("sources") or []
    out = []
    for s in sources:
        s = dict(s)
        for r in rules:
            if _rule_hits(str(r.get("match") or ""), s):
                if r.get("kind") in KINDS:
                    s["kind"], s["source"] = r["kind"], "brief"
                if r.get("role"):
                    s["role"] = str(r["role"])[:60]
                break
        out.append(s)
    return out


def sources_for_view(sources: List[Dict[str, Any]], plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Detected sources with the brief applied, plus names the brief invented.

    Save and apply must change what the panel shows even when the named
    databases are not yet in Secrets — the brief itself is enough to list them.
    """
    applied = apply_plan(sources, plan)
    hit = set()
    for s in applied:
        for r in plan.get("sources") or []:
            if _rule_hits(str(r.get("match") or ""), s):
                hit.add(str(r.get("match") or "").lower())
    extra: List[Dict[str, Any]] = []
    for r in plan.get("sources") or []:
        match = str(r.get("match") or "").strip()
        if not match or match.lower() in hit:
            continue
        if r.get("kind") not in ("production", "test", "local"):
            continue
        extra.append({
            "service": "as described", "repo": "", "var": match, "file": "brief",
            "engine": "", "host": "", "database": match,
            "kind": r["kind"], "source": "brief", "role": str(r.get("role") or "")[:60],
        })
        hit.add(match.lower())
    return [s for s in applied if s.get("kind") != "generated"] + extra


def _kind_from_context(name: str, window: str) -> str:
    """``development`` / ``testing`` / ``prod`` near the name decide the kind."""
    if _TESTISH.search(name):
        return "test"
    if re.search(r"\b(prod(uction)?|live|real users?)\b", window):
        return "production"
    if re.search(r"\b(dev(elopment)?|test(ing)?|migrat|preview|sandbox|qa)\b", window):
        return "test"
    return "production"


def _role_from_context(window: str) -> str:
    if re.search(r"\b(login|users?|auth)\b", window):
        return "login / users"
    if re.search(r"\b(compan(y|ies)|catalog|tenant)\b", window):
        return "company data"
    if re.search(r"\bmigrat", window):
        return "migrations"
    return ""


def _fallback_plan(brief: str, sources: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Keywords only — must work with no model so Save and apply always updates the panel."""
    text = brief.lower()
    rules: List[Dict[str, str]] = []
    known = {s["database"] for s in sources if s.get("database")} | {
        s["var"] for s in sources if s.get("var")}
    # Database-like tokens: AUTH_DB, BILLING_TEST, auth_db_test.
    tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9_]{4,}\b", brief)
    skip = {"which", "database", "service", "should", "accounts", "approval", "describe",
            "environment", "production", "testing", "development", "migrations", "retrieve",
            "users", "with", "that", "this", "from", "into", "have", "been", "using", "sake"}
    seen: set[str] = set()
    for raw in tokens:
        if raw.lower() in skip or raw.lower() in seen:
            continue
        if not (raw.isupper() or "_" in raw or raw.lower() in {n.lower() for n in known}
                or _TESTISH.search(raw)):
            # Still accept when a known source name contains this token.
            if not any(raw.lower() in n.lower() or n.lower() in raw.lower() for n in known if n):
                continue
        known_name = next((n for n in known if n and n.lower() == raw.lower()), None)
        match = known_name or raw
        # ±80 chars of context around this mention.
        idx = text.find(raw.lower())
        window = text[max(0, idx - 80): idx + len(raw) + 80] if idx >= 0 else text
        rules.append({
            "match": match,
            "kind": _kind_from_context(match, window),
            "role": _role_from_context(window),
        })
        seen.add(raw.lower())
    if re.search(r"\bprod(uction)?\b", text):
        for s in sources:
            label = (s.get("database") or s.get("var") or "").lower()
            if not label or any(_rule_hits(r["match"], s) for r in rules):
                continue
            if s["service"].lower() in text or label in text:
                rules.append({"match": s.get("database") or s["var"], "kind": "production", "role": ""})
    migrations = "never" if re.search(r"never\s+(run\s+)?migrat", text) else \
        "allowed" if re.search(r"migrations?\s+(are\s+)?(ok|fine|allowed)", text) else "ask"
    accounts = ""
    m = re.search(r"([^.]*\baccounts?\b[^.]*)", brief, re.IGNORECASE)
    if m:
        accounts = m.group(1).strip()[:240]
    same: Optional[bool] = None
    if re.search(r"\b(same|one|single)\s+(sql\s+)?(instance|server|host)\b", text):
        same = True
    elif re.search(r"\b(different|separate|another|two)\s+(sql\s+)?(instances?|servers?|hosts?)\b", text):
        same = False
    # ``databases starting with TENANT`` / ``all companies with db starting with X``.
    for m in re.finditer(
        r"(?:databases?|dbs?|catalogs?|compan(?:y|ies))\s+"
        r"(?:with\s+(?:db|database|name)\s+)?"
        r"(?:starting\s+with|prefixed\s+(?:with\s+)?|prefix)\s+"
        r"[`'\"]?([A-Za-z][A-Za-z0-9_]{1,40})[`'\"]?",
        brief, re.IGNORECASE,
    ):
        prefix = m.group(1)
        window = brief[max(0, m.start() - 80): m.end() + 40]
        pat = f"{prefix}*"
        if any(r["match"].lower() == pat.lower() for r in rules):
            continue
        rules.append({
            "match": pat,
            "kind": _kind_from_context(prefix, window.lower()),
            "role": _role_from_context(window.lower()) or "company data",
        })
    return {"summary": brief.strip()[:600], "sources": rules, "accounts": accounts,
            "migrations": migrations, "rules": [], "same_instance": same, "read_with": ""}


def _resolve_brief_key(store: Any, tenant_id: str, provider: str, model: str,
                       llm_api_key: Optional[str]) -> Optional[str]:
    """BYOK wins; otherwise the server-configured key for that provider."""
    if llm_api_key:
        return llm_api_key
    from evariste.services.pricing import hosted_key, price_for

    rec = store.tenants.get(tenant_id) if store is not None else None
    if rec is None:
        return None
    if price_for(model) is None:
        return None
    return hosted_key(provider)


def _complete_brief(provider: str, model: str, api_key: str, system: str, user: str) -> Optional[str]:
    import httpx
    from evariste.services.agent_providers import complete_anthropic, complete_gemini, complete_openai
    from evariste.services.preview_recipes import _run_coro

    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]

    async def run() -> Optional[str]:
        async with httpx.AsyncClient(timeout=60.0) as client:
            if provider == "anthropic":
                text, _t, _u = await complete_anthropic(
                    client=client, model=model, messages=messages, tools=[],
                    api_key=api_key, max_output_tokens=2048, temperature=0)
            elif provider == "gemini":
                text, _t, _u = await complete_gemini(
                    client=client, model=model, messages=messages, tools=[],
                    api_key=api_key, max_output_tokens=2048, temperature=0)
            else:
                text, _t, _u = await complete_openai(
                    client=client, model=model, messages=messages, tools=[],
                    api_key=api_key, max_output_tokens=2048, temperature=0)
            return text

    return _run_coro(run(), timeout=45.0)


def interpret(brief: str, sources: List[Dict[str, Any]], *,
              store: Any = None, tenant_id: str = "",
              provider: Optional[str] = None, model: Optional[str] = None,
              llm_api_key: Optional[str] = None) -> Dict[str, Any]:
    """Read the brief into a plan. Keyword pass always; the user's model refines it."""
    base = _fallback_plan(brief, sources)
    if not provider or not model or provider not in ("openai", "anthropic", "gemini"):
        return base
    key = _resolve_brief_key(store, tenant_id, provider, model, llm_api_key)
    if not key:
        return base
    # Host and database names only — never connection strings or passwords.
    listing = "\n".join(
        f"- service {s['service']}: {s['var']} → {s['engine']} host={s['host'] or '-'} "
        f"database={s['database'] or '-'} (guessed {s['kind']})" for s in sources
    ) or "- none detected yet"
    system = (
        "You read how a software team wants its preview/test environment to use data. "
        "Return ONLY a JSON object with keys: "
        '"summary" (2-4 plain sentences: which database is production vs test, and whether '
        "they share one SQL instance), "
        '"sources" (list of {"match": database name OR a prefix pattern like TENANT*, '
        '"kind": "production"|"test"|"local", "role": short purpose}), '
        '"accounts", "migrations" ("ask"|"never"|"allowed"), "rules", '
        '"same_instance" (true when prod and test are on the same SQL server, false when not, '
        "null when unknown). "
        "When the team says company databases start with a prefix, put that as match \"PREFIX*\". "
        "Names in the brief that are not in the list are still valid matches."
    )
    user = f"Databases found in the project:\n{listing}\n\nWhat the team wants:\n{brief.strip()[:4000]}"
    try:
        raw = _complete_brief(provider, model, key, system, user)
        if raw:
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            data = json.loads(m.group(0) if m else raw)
            if isinstance(data, dict):
                cleaned = _clean(data, brief)
                cleaned["read_with"] = model
                if not cleaned["sources"]:
                    cleaned["sources"] = base["sources"]
                if cleaned.get("same_instance") is None:
                    cleaned["same_instance"] = base.get("same_instance")
                return cleaned
    except Exception as exc:
        log.warning("data environment model pass skipped: %s", exc)
    return base


def _clean(data: Dict[str, Any], brief: str) -> Dict[str, Any]:
    sources = [
        {"match": str(s.get("match") or "")[:120], "kind": s.get("kind") if s.get("kind") in KINDS else "test",
         "role": str(s.get("role") or "")[:60]}
        for s in (data.get("sources") or []) if isinstance(s, dict) and s.get("match")
    ][:30]
    same = data.get("same_instance")
    return {
        "summary": str(data.get("summary") or brief)[:800],
        "sources": sources,
        "accounts": str(data.get("accounts") or "")[:300],
        "migrations": data.get("migrations") if data.get("migrations") in MIGRATIONS else "ask",
        "rules": [str(r)[:200] for r in (data.get("rules") or []) if r][:8],
        "same_instance": same if isinstance(same, bool) else None,
        "read_with": "",
    }


def save_brief(store: Any, tenant_id: str, project_id: str, brief: str, *,
               provider: Optional[str] = None, model: Optional[str] = None,
               llm_api_key: Optional[str] = None,
               same_instance: Optional[bool] = None,
               patterns: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    sources = detect_sources(store, tenant_id, project_id)
    plan = interpret(brief, sources, store=store, tenant_id=tenant_id,
                     provider=provider, model=model, llm_api_key=llm_api_key)
    if patterns:
        extra = [
            {"match": str(p.get("match") or "")[:120],
             "kind": p.get("kind") if p.get("kind") in KINDS else "test",
             "role": str(p.get("role") or "")[:60]}
            for p in patterns if isinstance(p, dict) and p.get("match")
        ]
        # Manual patterns win over weaker matches with the same match string.
        by = {r["match"].lower(): r for r in plan.get("sources") or []}
        for r in extra:
            by[r["match"].lower()] = r
        plan["sources"] = list(by.values())[:40]
    if same_instance is not None:
        plan["same_instance"] = same_instance
    viewed = sources_for_view(sources, plan)
    plan["seen"] = [{k: s.get(k) for k in ("service", "var", "engine", "host", "database", "kind", "role")}
                    for s in viewed][:40]
    if plan.get("same_instance") is None:
        prod_h = {s["host"] for s in viewed if s.get("kind") == "production" and s.get("host")}
        test_h = {s["host"] for s in viewed if s.get("kind") == "test" and s.get("host")}
        if prod_h and test_h:
            plan["same_instance"] = bool(prod_h & test_h)
    store.test_db.put(tenant_id, project_id, brief=brief.strip(), plan=plan)
    return plan


def prompt_block(store: Any, tenant_id: str, project_id: str) -> str:
    """The plan as rules for the chat's system prompt; '' when none was given."""
    row = store.test_db.get(tenant_id, project_id)
    plan = row.plan or {}
    if not row.brief and not plan:
        return ""
    lines = ["DATA ENVIRONMENT (what the team set in Environment → Database):"]
    if plan.get("summary"):
        lines.append(plan["summary"])
    for s in plan.get("seen") or []:
        lines.append(f"- {s['service']} · {s['var']} → {s['database'] or s['host']} ({s['kind']})")
    if plan.get("accounts"):
        lines.append(f"Accounts: {plan['accounts']}")
    if plan.get("same_instance") is True:
        lines.append("Production and test databases share one SQL instance.")
    elif plan.get("same_instance") is False:
        lines.append("Production and test databases are on separate SQL instances.")
    prod = [s for s in plan.get("seen") or [] if s.get("kind") == "production"]
    mig = plan.get("migrations") or "ask"
    if mig == "never":
        lines.append("Never run migrations or schema changes against a production database.")
    elif mig == "ask" or prod:
        lines.append("Before any migration, schema change or bulk write on a production database, "
                     "stop and ask the user in this chat, naming the database and the change; "
                     "go ahead only after they say yes. Test databases need no asking.")
    for r in plan.get("rules") or []:
        lines.append(f"- {r}")
    return "\n".join(lines)
