"""A project's named databases: what the chat, the SQL console and Live reach.

Each database has a ``kind`` (production or test) and a ``policy`` that the
server enforces, whatever the prompt says:

* reads run in a transaction that is always rolled back (read-only where the
  engine has it), on any database;
* writes and migrations run at once on ``open`` databases, wait for a click in
  the chat on ``approve`` ones, and are refused on ``read`` ones.

Only test databases are handed to Live and to the chat's shell as variables.
A production connection string never leaves this module unsealed: the
agent can only use it through :func:`run_sql` / :func:`migrate`, so it cannot
step around the approval with ``sqlcmd`` or ``dotnet ef``.
"""
from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import shlex
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlsplit

from evariste.core.secrets import seal, unseal

log = logging.getLogger(__name__)

ENGINES = ("sqlserver", "postgres", "mysql", "sqlite")
KINDS = ("production", "test")
POLICIES = ("open", "approve", "read")
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
MAX_ROWS = 200
MAX_CELL = 300
SQL_TIMEOUT = 60
MIGRATE_TIMEOUT = 900


class DatabaseError(ValueError):
    """A request the user (or the model) should see verbatim."""


# --------------------------------------------------------------------------- parsing

def _ado(value: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for part in value.split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip().lower()] = v.strip()
    return out


def guess_engine(value: str) -> str:
    v = value.strip().lower()
    if v.startswith(("postgres://", "postgresql://", "postgresql+")):
        return "postgres"
    if v.startswith(("mysql://", "mysql+", "mariadb://")):
        return "mysql"
    if v.startswith(("mssql://", "sqlserver://", "mssql+")):
        return "sqlserver"
    if v.startswith("sqlite:") or v.endswith((".db", ".sqlite", ".sqlite3")):
        return "sqlite"
    ado = _ado(value)
    if "host" in ado or "username" in ado:
        return "postgres"
    if "port" in ado and ado.get("port") == "3306":
        return "mysql"
    return "sqlserver"


def parts(value: str, engine: Optional[str] = None) -> Dict[str, Any]:
    """Host, port, database, user, password (and path for SQLite) of a
    URL or an ADO.NET string."""
    value = value.strip()
    engine = engine or guess_engine(value)
    if engine == "sqlite":
        path = value
        if path.startswith("sqlite:"):
            path = re.sub(r"^sqlite:(///)?", "", path)
        elif path.lower().startswith("data source="):
            path = path.split("=", 1)[1]
        return {"engine": engine, "path": path, "host": "", "port": None,
                "database": Path(path).name, "user": "", "password": ""}
    if "://" in value:
        u = urlsplit(value)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        return {"engine": engine, "host": u.hostname or "", "port": u.port,
                "database": unquote(u.path.lstrip("/")) or q.get("database", ""),
                "user": unquote(u.username or ""), "password": unquote(u.password or ""), "path": ""}
    ado = _ado(value)
    server = ado.get("server") or ado.get("data source") or ado.get("host") or ado.get("address") or ""
    server = re.sub(r"^tcp:", "", server, flags=re.I)
    host, port = server, ado.get("port")
    if "," in server:
        host, port = server.split(",", 1)
    elif ":" in server and engine != "sqlserver":
        host, port = server.rsplit(":", 1)
    return {"engine": engine, "host": host.strip(), "port": int(port) if port and str(port).isdigit() else None,
            "database": ado.get("initial catalog") or ado.get("database") or "",
            "user": ado.get("user id") or ado.get("uid") or ado.get("user") or ado.get("username") or "",
            "password": ado.get("password") or ado.get("pwd") or "", "path": ""}


def describe(row: Dict[str, Any], store: Any = None,
             tenant_id: str = "", project_id: str = "") -> Dict[str, Any]:
    """What the panel and the model see: never a password.

    When ``store`` is passed and the named-DB seal is dead, heal from Secrets
    so chat/db_list show a real host instead of empty fields.
    """
    url = url_of(row)
    if not (url or "").strip() and store is not None and tenant_id and project_id:
        try:
            url, row = ensure_url(store, tenant_id, project_id, row)
        except DatabaseError:
            url = ""
    try:
        p = parts(url or "", row["engine"])
    except Exception:
        p = {"host": "", "port": None, "database": "", "user": ""}
    return {k: row[k] for k in ("id", "name", "engine", "kind", "policy", "bindings", "notes",
                                "updated_at")} | {
        "host": p.get("host") or "", "port": p.get("port"), "database": p.get("database") or "",
        "user": p.get("user") or "",
    }


def url_of(row: Dict[str, Any]) -> str:
    return unseal(row["url_sealed"]).get("url", "")


def _secret_candidates(row: Dict[str, Any]) -> List[str]:
    """Env keys that might hold this named DB's connection string."""
    out: List[str] = []
    for b in row.get("bindings") or []:
        var = str(b.get("var") or "").strip()
        if var and var not in out:
            out.append(var)
    notes = str(row.get("notes") or "")
    marker = "Imported from Secrets ·"
    if marker in notes:
        key = notes.split(marker, 1)[-1].strip()
        if key and key not in out:
            out.append(key)
    return out


def _url_from_secrets(store: Any, tenant_id: str, project_id: str, row: Dict[str, Any]) -> str:
    """Plain connection string from Secrets, if that seal is still readable."""
    from evariste.services.data_environment import is_db_key, parse_connection
    from evariste.services.environment import reveal_project_vars

    values = reveal_project_vars(store, tenant_id, project_id)
    for key in _secret_candidates(row):
        raw = (values.get(key) or "").strip()
        if raw and parse_connection(raw) is not None:
            return raw
    want = (row.get("name") or "").lower().replace("-", "")
    if not want:
        return ""
    for key, raw in values.items():
        if not is_db_key(key):
            continue
        text = (raw or "").strip()
        conn = parse_connection(text)
        if conn is None:
            continue
        catalog = (conn.get("database") or "").lower().replace("-", "").replace("_", "")
        if catalog and catalog == want:
            return text
    return ""


def _same_db_target(a: str, b: str) -> bool:
    """True when both URLs name the same host + catalog (password may differ)."""
    from evariste.services.data_environment import parse_connection

    ca, cb = parse_connection(a), parse_connection(b)
    if ca is None or cb is None:
        return False
    db_a = (ca.get("database") or "").lower()
    db_b = (cb.get("database") or "").lower()
    if not db_a or db_a != db_b:
        return False
    if (ca.get("engine") or "") == "sqlite" or (cb.get("engine") or "") == "sqlite":
        return True
    host_a = (ca.get("host") or "").lower()
    host_b = (cb.get("host") or "").lower()
    return bool(host_a and host_a == host_b)


def ensure_url(store: Any, tenant_id: str, project_id: str,
               row: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Connection URL for ``row``.

    Invariant: Secrets is source of truth for the same host+catalog. A dead
    named seal is healed from Secrets. A different catalog on the same binding
    (e.g. Live test DB vs prod Secret) is left alone.
    """
    secret = (_url_from_secrets(store, tenant_id, project_id, row) or "").strip()
    named = (url_of(row) or "").strip()
    if secret and (not named or _same_db_target(secret, named)) and secret != named:
        fresh = store.databases.put(
            tenant_id, project_id, row["id"], url_sealed=seal({"url": secret}),
        )
        log.info(
            "synced database %s from Secrets (%s)",
            row.get("name"), "dead seal" if not named else "drift",
        )
        return secret, fresh
    if named:
        return named, row
    if secret:
        return secret, row
    raise DatabaseError(
        f"{row.get('name') or 'database'}: the connection string cannot be read "
        "(named-DB seal is dead, and Secrets has no readable copy either). "
        "Paste ConnectionStrings__… in Environment → Secrets, then retry."
    )

def resync_bound_secrets(store: Any, tenant_id: str, project_id: str,
                         changed: Dict[str, str]) -> int:
    """When Secrets get a new connection string, refresh bound named databases."""
    return sync_secret_mapping(store, tenant_id, project_id, changed=changed)


def sync_secret_mapping(store: Any, tenant_id: str, project_id: str,
                        changed: Optional[Dict[str, str]] = None) -> int:
    """Keep Secrets connection strings ↔ named DBs as one mapping.

    * Bound named DBs are rewritten when the Secret differs (Secrets wins).
    * Connection-string Secrets with no named DB yet are imported automatically.
    """
    from evariste.services.data_environment import is_db_key, parse_connection
    from evariste.services.environment import reveal_project_vars

    values = dict(reveal_project_vars(store, tenant_id, project_id) or {})
    if changed:
        values.update({k: v for k, v in changed.items() if (v or "").strip()})

    n = 0
    bound_vars: set[str] = set()
    for row in store.databases.list(tenant_id, project_id):
        candidates = _secret_candidates(row)
        for key in candidates:
            bound_vars.add(key)
        picked = ""
        for key in candidates:
            raw = (values.get(key) or "").strip()
            if raw and is_db_key(key) and parse_connection(raw) is not None:
                picked = raw
                break
        if not picked:
            picked = (_url_from_secrets(store, tenant_id, project_id, row) or "").strip()
        if not picked:
            continue
        named = (url_of(row) or "").strip()
        if named == picked:
            continue
        # Only overwrite when the seal is dead or it's the same host+catalog.
        if named and not _same_db_target(picked, named):
            continue
        store.databases.put(tenant_id, project_id, row["id"], url_sealed=seal({"url": picked}))
        n += 1

    for key, raw in values.items():
        if key in bound_vars or not is_db_key(key):
            continue
        text = (raw or "").strip()
        if not text or parse_connection(text) is None:
            continue
        # Already mapped by binding on another pass?
        if any(key in _secret_candidates(d) for d in store.databases.list(tenant_id, project_id)):
            continue
        try:
            import_from_secret(store, tenant_id, project_id, var=key)
            n += 1
        except DatabaseError:
            log.debug("auto-import %s as named DB skipped", key, exc_info=True)
    return n


def _push_url_to_secrets(store: Any, tenant_id: str, project_id: str,
                         bindings: List[Dict[str, str]], url: str, *,
                         kind: str = "production") -> None:
    """Write the named-DB URL back into each bound Secret (same mapping).

    Test DBs share the app's env var name for Live injection — they must not
    overwrite the Secrets value that production / chat migrate use.
    """
    if kind != "production" or not bindings or not (url or "").strip():
        return
    from evariste.services.test_database import (
        check_custom, custom_env, save_custom, with_dotnet_aliases,
    )

    env = dict(custom_env(store, tenant_id, project_id) or {})
    dirty = False
    for b in bindings:
        var = str(b.get("var") or "").strip()
        if not var:
            continue
        if env.get(var) == url:
            continue
        env[var] = url
        dirty = True
    if dirty:
        save_custom(store, tenant_id, project_id, with_dotnet_aliases(check_custom(env)))


def _parts_of(row: Dict[str, Any], store: Any = None,
              tenant_id: str = "", project_id: str = "") -> Dict[str, Any]:
    """Parsed connection for ``row``, or a clear error when the seal is dead / host missing.

    ``unseal`` returns ``{}`` when the Fernet key changed — that used to become
    ``pymssql`` ``(:1433)`` (empty host). With ``store``, heal from Secrets first.
    """
    if store is not None and tenant_id and project_id:
        url, _row = ensure_url(store, tenant_id, project_id, row)
        row = _row
    else:
        url = (url_of(row) or "").strip()
        if not url:
            raise DatabaseError(
                f"{row.get('name') or 'database'}: the connection string cannot be read "
                "(the server secret key changed or it was never sealed). "
                "Re-import it from Environment → Secrets, or paste the connection string again."
            )
    p = parts(url, row.get("engine"))
    if p["engine"] != "sqlite" and not (p.get("host") or "").strip():
        raise DatabaseError(
            f"{row.get('name') or 'database'}: the connection string has no server host "
            f"(parsed empty → would hit :{p.get('port') or 1433}). "
            "Fix Server=/Data Source= in Secrets and re-import."
        )
    return p


# --------------------------------------------------------------------------- saving

def _guard_target(p: Dict[str, Any], tenant_id: str, project_id: str) -> None:
    """Never this server's own database, never an address inside the host.

    Fly Managed Postgres (``*.flympg.net``) is allowed: from an Évariste Fly
    VM it resolves to 6PN on purpose — that *is* how you reach the customer's
    Fly DB.
    """
    from evariste.services.repo_workspace import project_dir
    if p["engine"] == "sqlite":
        root = project_dir(tenant_id, project_id).resolve()
        try:
            Path(p["path"]).resolve().relative_to(root)
        except ValueError:
            raise DatabaseError("A SQLite database must live inside the project's checkout.")
        return
    host = (p.get("host") or "").strip("[]")
    if not host:
        raise DatabaseError("The connection names no server.")
    if os.environ.get("EVARISTE_ALLOW_PRIVATE_DB") == "1":
        return
    # Fly MPG direct hosts are private-by-design when Évariste also runs on Fly.
    if host.lower().endswith(".flympg.net"):
        return
    try:
        addrs = {ai[4][0] for ai in socket.getaddrinfo(host, None)}
    except OSError:
        raise DatabaseError(f"{host} does not resolve from the Évariste server.")
    for a in addrs:
        ip = ipaddress.ip_address(a.split("%")[0])
        if ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_reserved or ip.is_unspecified:
            raise DatabaseError(f"{host} is an internal address; give the database's public host.")


def save(store: Any, tenant_id: str, project_id: str, *, name: str, url: Optional[str],
         engine: Optional[str] = None, kind: str = "test", policy: Optional[str] = None,
         bindings: Optional[List[Dict[str, str]]] = None, notes: str = "",
         database_id: Optional[str] = None) -> Dict[str, Any]:
    name = name.strip().lower()
    if not _NAME.match(name):
        raise DatabaseError("A name is lowercase letters, digits, - or _ (e.g. login-test).")
    if kind not in KINDS:
        raise DatabaseError(f"kind is one of {', '.join(KINDS)}.")
    policy = policy or ("approve" if kind == "production" else "open")
    if policy not in POLICIES:
        raise DatabaseError(f"policy is one of {', '.join(POLICIES)}.")
    if kind == "production" and policy == "open":
        raise DatabaseError("A production database cannot run writes unasked; use approve or read.")
    other = store.databases.get(tenant_id, project_id, name)
    if other is not None and other["id"] != database_id:
        raise DatabaseError(f"A database named {name} exists already.")
    current = store.databases.get(tenant_id, project_id, database_id) if database_id else None
    if current is None and not url:
        raise DatabaseError("Paste the connection string.")
    raw = url.strip() if url else url_of(current)
    engine = engine or (current["engine"] if current and not url else guess_engine(raw))
    if engine not in ENGINES:
        raise DatabaseError(f"engine is one of {', '.join(ENGINES)}.")
    server_values = {v for v in os.environ.values() if len(v) >= 8}
    if raw in server_values:
        raise DatabaseError("That is a value this server itself uses.")
    _guard_target(parts(raw, engine), tenant_id, project_id)
    clean_bindings = []
    for b in bindings if bindings is not None else (current or {}).get("bindings", []):
        service, var = str(b.get("service") or "").strip(), str(b.get("var") or "").strip()
        if service and _ENV_NAME.match(var):
            clean_bindings.append({"service": service, "var": var})
    row = store.databases.put(tenant_id, project_id, database_id, name=name, engine=engine,
                              kind=kind, policy=policy, url_sealed=seal({"url": raw}),
                              bindings=clean_bindings, notes=notes.strip()[:2000])
    # Same mapping both ways: production named DB URL ↔ bound Secrets var.
    try:
        _push_url_to_secrets(store, tenant_id, project_id, clean_bindings, raw, kind=kind)
    except Exception:
        log.debug("push named DB url to Secrets failed", exc_info=True)
    return row


def _slug_name(database: str, var: str) -> str:
    raw = (database or var or "db").lower()
    raw = re.sub(r"[^a-z0-9]+", "-", raw).strip("-") or "db"
    return raw[:64]


def retarget_url(url: str, catalog: str) -> str:
    """Same credentials and host; swap the database / Initial Catalog name."""
    catalog = catalog.strip()
    if not catalog:
        raise DatabaseError("Pick a database name on that server.")
    if "://" in url:
        u = urlsplit(url)
        # Keep query; replace path.
        path = "/" + catalog
        auth = ""
        if u.username is not None:
            from urllib.parse import quote
            user = quote(u.username, safe="")
            password = quote(u.password or "", safe="")
            auth = f"{user}:{password}@" if u.password is not None else f"{user}@"
        host = u.hostname or ""
        if u.port:
            host = f"{host}:{u.port}"
        return f"{u.scheme}://{auth}{host}{path}" + (f"?{u.query}" if u.query else "")
    # ADO.NET: replace Database= / Initial Catalog=
    if re.search(r"(?i)(Initial Catalog|Database)\s*=", url):
        return re.sub(r"(?i)(Initial Catalog|Database)\s*=\s*[^;]*",
                      lambda m: f"{m.group(1)}={catalog}", url, count=1)
    return url.rstrip(";") + f";Database={catalog}"


def discover_from_secrets(store: Any, tenant_id: str, project_id: str) -> List[Dict[str, Any]]:
    """Connection strings already in Secrets — the panel imports these instead of a blank paste."""
    from evariste.services.data_environment import guess_kind, is_db_key, parse_connection
    from evariste.services.environment import build_view, reveal_project_vars

    view = build_view(store, tenant_id, project_id)
    values = reveal_project_vars(store, tenant_id, project_id)
    listed = store.databases.list(tenant_id, project_id)
    existing = {describe(d, store, tenant_id, project_id)["database"].lower() for d in listed
                if describe(d, store, tenant_id, project_id).get("database")}
    existing_vars = {b.get("var") for d in listed for b in (d.get("bindings") or [])}
    out: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for app in view.get("apps") or []:
        service = str(app.get("repo") or "").split("/")[-1]
        for v in app.get("vars") or []:
            name = str(v.get("name") or "")
            if not name or name in seen or not is_db_key(name):
                continue
            raw = values.get(name, "")
            conn = parse_connection(raw)
            if conn is None:
                continue
            seen.add(name)
            kind = guess_kind(name, conn)
            if kind == "generated":
                continue
            db_name = conn.get("database") or ""
            out.append({
                "var": name, "service": service, "engine": conn.get("engine") or "",
                "host": conn.get("host") or "", "database": db_name,
                "kind": kind if kind in ("production", "test", "local") else "test",
                "imported": bool(db_name and db_name.lower() in existing) or name in existing_vars,
                "suggested_name": _slug_name(db_name, name),
            })
    return out


def import_from_secret(store: Any, tenant_id: str, project_id: str, *, var: str,
                       name: Optional[str] = None, kind: Optional[str] = None,
                       notes: str = "") -> Dict[str, Any]:
    """Seal a Secrets connection string as a named database the chat can use."""
    from evariste.services.data_environment import guess_kind, is_db_key, parse_connection
    from evariste.services.environment import reveal_project_vars

    key = (var or "").strip()
    if not is_db_key(key):
        raise DatabaseError(f"{key} does not look like a database variable.")
    values = reveal_project_vars(store, tenant_id, project_id)
    raw = values.get(key, "")
    if not raw:
        raise DatabaseError(f"No sealed value for {key}. Set it in Secrets first.")
    conn = parse_connection(raw)
    if conn is None:
        raise DatabaseError(f"{key} is not a connection string.")
    guessed = guess_kind(key, conn)
    kind = kind or ("test" if guessed != "production" else "production")
    if kind == "local":
        kind = "test"
    chat_name = (name or _slug_name(conn.get("database") or "", key)).strip().lower()
    # Bind the discovering service when we can name it from the scan.
    bindings: List[Dict[str, str]] = []
    for item in discover_from_secrets(store, tenant_id, project_id):
        if item["var"] == key and item.get("service"):
            bindings = [{"service": item["service"], "var": key}]
            break
    return save(store, tenant_id, project_id, name=chat_name, url=raw,
                engine=conn.get("engine") if conn.get("engine") in ENGINES else None,
                kind=kind, bindings=bindings, notes=notes or f"Imported from Secrets · {key}")


def list_catalogs(store: Any, tenant_id: str, project_id: str, database_id: str) -> Dict[str, Any]:
    """List database names on the same SQL host (credentials from the sealed connection)."""
    row = store.databases.get(tenant_id, project_id, database_id)
    if row is None:
        raise DatabaseError("database not found")
    if row["engine"] == "sqlite":
        raise DatabaseError("SQLite has no server catalogs to list.")
    p = _parts_of(row, store, tenant_id, project_id)
    names: List[str] = []
    conn = _connect(p, read_only=True)
    try:
        cur = conn.cursor()
        if row["engine"] == "sqlserver":
            cur.execute(
                "SELECT name FROM sys.databases WHERE database_id > 4 "
                "AND state_desc = 'ONLINE' ORDER BY name")
        elif row["engine"] == "postgres":
            cur.execute(
                "SELECT datname FROM pg_database WHERE datallowconn AND NOT datistemplate "
                "ORDER BY datname")
        else:
            cur.execute("SHOW DATABASES")
        for r in cur.fetchall() or []:
            name = r[0] if not isinstance(r, dict) else next(iter(r.values()))
            if name:
                names.append(str(name))
        try:
            conn.rollback()
        except Exception:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return {"host": p.get("host") or "", "engine": row["engine"], "databases": names}


def import_catalog(store: Any, tenant_id: str, project_id: str, database_id: str, *,
                   catalog: str, name: str, kind: str = "test", notes: str = "",
                   bindings: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
    """Clone a sealed connection onto another catalog on the same host."""
    row = store.databases.get(tenant_id, project_id, database_id)
    if row is None:
        raise DatabaseError("database not found")
    base, row = ensure_url(store, tenant_id, project_id, row)
    url = retarget_url(base, catalog)
    return save(store, tenant_id, project_id, name=name, url=url, engine=row["engine"],
                kind=kind, bindings=bindings if bindings is not None else [],
                notes=notes or f"Same host as {row['name']} · {catalog}")


# --------------------------------------------------------------------------- SQL

_STRIP = re.compile(r"--[^\n]*|/\*.*?\*/|'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|\[[^\]]*\]|\$\$.*?\$\$",
                    re.S)
_READ_FIRST = {"select", "with", "show", "explain", "describe", "desc", "values", "table", "pragma"}
_WRITE_WORD = re.compile(
    r"\b(insert|update|delete|merge|drop|alter|create|truncate|grant|revoke|exec|execute|call|into|"
    r"replace|upsert|copy|vacuum|attach|detach|reindex|declare|commit|rollback|begin|use|set|lock|"
    r"backup|restore|dbcc|kill|shutdown|bulk|openrowset|xp_\w+|sp_\w+)\b", re.I)


def statements(sql: str, engine: str) -> List[str]:
    """Split a script into what each ``execute`` gets. SQL Server: ``GO`` batches."""
    if engine == "sqlserver":
        batches = re.split(r"^\s*GO\s*;?\s*$", sql, flags=re.I | re.M)
        return [b.strip() for b in batches if b.strip()]
    out, buf, i, n = [], [], 0, len(sql)
    while i < n:
        c = sql[i]
        if c in "'\"":
            j = i + 1
            while j < n and not (sql[j] == c and (j + 1 >= n or sql[j + 1] != c)):
                j += 2 if sql[j] == c else 1
            buf.append(sql[i:j + 1]); i = j + 1; continue
        if sql.startswith("$$", i):
            j = sql.find("$$", i + 2)
            j = n if j < 0 else j + 2
            buf.append(sql[i:j]); i = j; continue
        if sql.startswith("--", i):
            j = sql.find("\n", i)
            j = n if j < 0 else j
            buf.append(sql[i:j]); i = j; continue
        if sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            j = n if j < 0 else j + 2
            buf.append(sql[i:j]); i = j; continue
        if c == ";":
            out.append("".join(buf).strip()); buf = []; i += 1; continue
        buf.append(c); i += 1
    out.append("".join(buf).strip())
    return [s for s in out if _STRIP.sub(" ", s).strip()]


def is_read(sql: str, engine: str) -> bool:
    """True only when every statement is plainly a read."""
    stmts = statements(sql, engine)
    if not stmts:
        return False
    for s in stmts:
        bare = _STRIP.sub(" ", s).strip()
        first = bare.split(None, 1)[0].lower() if bare else ""
        if first not in _READ_FIRST or _WRITE_WORD.search(bare):
            return False
        if first == "pragma" and "=" in bare:
            return False
    return True


def _connect(p: Dict[str, Any], read_only: bool):
    engine = p["engine"]
    if engine != "sqlite" and not (p.get("host") or "").strip():
        raise DatabaseError("The connection names no server host.")
    if engine == "sqlserver":
        try:
            import pymssql
        except ImportError:
            raise DatabaseError("The SQL Server driver is not installed on this server (pymssql).")
        try:
            return pymssql.connect(server=p["host"], port=p.get("port") or 1433, user=p["user"],
                                   password=p["password"], database=p["database"], login_timeout=10,
                                   timeout=SQL_TIMEOUT, autocommit=False)
        except Exception as exc:
            raise DatabaseError(
                f"SQL Server at {p['host']}:{p.get('port') or 1433} refused the connection "
                f"({type(exc).__name__}: {str(exc)[:400]}). "
                "If the host is right, allow the Évariste server IP on the SQL firewall."
            ) from exc
    if engine == "postgres":
        import psycopg
        conn = psycopg.connect(host=p["host"], port=p.get("port") or 5432, dbname=p["database"],
                               user=p["user"], password=p["password"], connect_timeout=10,
                               options=f"-c statement_timeout={SQL_TIMEOUT * 1000}")
        if read_only:
            conn.execute("SET TRANSACTION READ ONLY")
        return conn
    if engine == "mysql":
        try:
            import pymysql
        except ImportError:
            raise DatabaseError("The MySQL driver is not installed on this server (pymysql).")
        conn = pymysql.connect(host=p["host"], port=p.get("port") or 3306, user=p["user"],
                               password=p["password"], database=p["database"], connect_timeout=10,
                               read_timeout=SQL_TIMEOUT, write_timeout=SQL_TIMEOUT, autocommit=False)
        if read_only:
            conn.cursor().execute("START TRANSACTION READ ONLY")
        return conn
    import sqlite3
    path = Path(p["path"]).resolve()
    if read_only:
        return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=SQL_TIMEOUT)
    return sqlite3.connect(str(path), timeout=SQL_TIMEOUT)


def _cell(v: Any) -> Any:
    if v is None or isinstance(v, (int, float, bool)):
        return v
    if isinstance(v, (bytes, bytearray, memoryview)):
        return f"<{len(bytes(v))} bytes>"
    s = str(v)
    return s if len(s) <= MAX_CELL else s[:MAX_CELL] + "…"


def _clean_sql(sql: str) -> str:
    """Drop a UTF-8 BOM. ``dotnet-ef migrations script`` writes one; SQL Server
    then fails with ``Incorrect syntax near '\\xef\\xbb\\xbf'``."""
    text = sql or ""
    if text.startswith("\ufeff"):
        return text.lstrip("\ufeff")
    # Bytes decoded as latin-1 leave the three BOM bytes as characters.
    if text.startswith("\xef\xbb\xbf"):
        return text[3:]
    return text


def _execute(p: Dict[str, Any], sql: str, *, write: bool) -> Dict[str, Any]:
    started = time.monotonic()
    sql = _clean_sql(sql)
    conn = _connect(p, read_only=not write)
    columns: List[str] = []
    rows: List[List[Any]] = []
    affected = 0
    truncated = False
    try:
        cur = conn.cursor()
        for stmt in statements(sql, p["engine"]):
            cur.execute(stmt)
            if cur.description:
                columns = [d[0] for d in cur.description]
                fetched = cur.fetchmany(MAX_ROWS + 1)
                truncated = len(fetched) > MAX_ROWS
                rows = [[_cell(v) for v in r] for r in fetched[:MAX_ROWS]]
            elif cur.rowcount and cur.rowcount > 0:
                affected += cur.rowcount
        if write:
            conn.commit()
        else:
            conn.rollback()
    except DatabaseError:
        raise
    except Exception as exc:
        try:
            conn.rollback()
        except Exception:
            log.debug("rollback after a failed statement failed", exc_info=True)
        raise DatabaseError(f"{type(exc).__name__}: {str(exc)[:600]}")
    finally:
        conn.close()
    return {"columns": columns, "rows": rows, "row_count": len(rows), "truncated": truncated,
            "affected": affected, "ms": int((time.monotonic() - started) * 1000),
            "committed": write}


def _publish(tenant_id: str, project_id: str, approval: Dict[str, Any]) -> None:
    from evariste.services.activity import BUS
    BUS.publish(tenant_id, project_id, {"type": "db_approval", "approval": approval})


def _database(store: Any, tenant_id: str, project_id: str, ref: str) -> Dict[str, Any]:
    row = store.databases.get(tenant_id, project_id, (ref or "").strip().lower()) \
        or store.databases.get(tenant_id, project_id, ref or "")
    if row is None:
        names = [d["name"] for d in store.databases.list(tenant_id, project_id)]
        raise DatabaseError(f"No database {ref!r}. This project has: {', '.join(names) or 'none yet'}.")
    return row


def _request(store: Any, tenant_id: str, project_id: str, db: Dict[str, Any], *, action: str,
             payload: Dict[str, Any], reason: str, requested_by: Optional[str]) -> Dict[str, Any]:
    approval = store.db_approvals.create(tenant_id, project_id, database_id=db["id"], action=action,
                                         payload=payload, reason=reason, requested_by=requested_by)
    _publish(tenant_id, project_id, approval_view(store, tenant_id, project_id, approval))
    return {"status": "approval_required", "approval_id": approval["id"], "database": db["name"],
            "message": (f"{db['name']} is a {db['kind']} database: this waits for the user to "
                        "click Approve in the chat. Tell them what it does and stop; do not retry "
                        "it another way.")}


def run_sql(store: Any, tenant_id: str, project_id: str, ref: str, sql: str, *,
            write: bool = False, reason: str = "", requested_by: Optional[str] = None,
            person_confirmed: bool = False) -> Dict[str, Any]:
    """A read runs anywhere (rolled back). A write follows the database's policy;
    ``person_confirmed`` (the console, never the chat) stands for the click."""
    db = _database(store, tenant_id, project_id, ref)
    sql = (sql or "").strip()
    if not sql:
        raise DatabaseError("No SQL given.")
    if len(sql) > 200_000:
        raise DatabaseError("That script is over 200 kB.")
    reading = is_read(sql, db["engine"])
    if not write and not reading:
        raise DatabaseError("That SQL changes data or schema. Use db_execute for it.")
    p = _parts_of(db, store, tenant_id, project_id)
    if reading:
        return {"database": db["name"], **_execute(p, sql, write=False)}
    if db["policy"] == "read":
        raise DatabaseError(f"{db['name']} is read-only for Évariste; writes are refused.")
    if db["policy"] == "approve" and not person_confirmed:
        return _request(store, tenant_id, project_id, db, action="sql", payload={"sql": sql},
                        reason=reason, requested_by=requested_by)
    return {"database": db["name"], **_execute(p, sql, write=True)}


# --------------------------------------------------------------------------- environments

def _matches(service: str, repo: str) -> bool:
    a, b = service.lower(), repo.lower()
    return a == b or a.split("/")[-1] == b.split("/")[-1].split("__")[-1]


def test_env_by_repo(store: Any, tenant_id: str, project_id: str,
                     repos: List[str]) -> Dict[str, Dict[str, str]]:
    """Each repo's bound test databases, as the variables its config reads."""
    out: Dict[str, Dict[str, str]] = {r: {} for r in repos}
    for db in store.databases.list(tenant_id, project_id):
        if db["kind"] != "test":
            continue
        try:
            url, db = ensure_url(store, tenant_id, project_id, db)
        except DatabaseError:
            continue
        for b in db["bindings"]:
            for r in repos:
                if _matches(b["service"], r):
                    out[r][b["var"]] = url
    return {r: env for r, env in out.items() if env}


def without_production(store: Any, tenant_id: str, project_id: str,
                       env: Dict[str, str]) -> Dict[str, str]:
    """Drop any variable that points at a production database."""
    prod = []
    for db in store.databases.list(tenant_id, project_id):
        if db["kind"] == "production":
            try:
                url, db = ensure_url(store, tenant_id, project_id, db)
            except DatabaseError:
                continue
            p = parts(url, db["engine"])
            prod.append((url, (p.get("host") or "").lower(), (p.get("database") or "").lower()))
    if not prod:
        return env
    out = {}
    for k, v in env.items():
        hit = False
        for url, host, database in prod:
            if v == url:
                hit = True
            elif host and database and host in v.lower():
                try:
                    hit = (parts(v).get("database") or "").lower() == database
                except Exception:
                    hit = False
            if hit:
                break
        if not hit:
            out[k] = v
    return out


def shell_env(store: Any, tenant_id: str, project_id: str, repos: List[str],
              repo: Optional[str] = None) -> Dict[str, str]:
    """What a chat shell runs with: the project's Live variables and its test
    databases on a minimal environment; no server secret, no production URL."""
    from evariste.services.preview import child_env
    from evariste.services.test_database import preview_env
    env = dict(preview_env(store, tenant_id, project_id) or {})
    by_repo = test_env_by_repo(store, tenant_id, project_id, repos)
    if repo is not None:
        env.update(next((e for r, e in by_repo.items() if _matches(repo, r)), {}))
    else:
        for e in by_repo.values():
            env.update(e)
    return child_env(without_production(store, tenant_id, project_id, env))


def prompt_block(store: Any, tenant_id: str, project_id: str) -> str:
    """The databases and their rules for the chat's system prompt."""
    dbs = store.databases.list(tenant_id, project_id)
    if not dbs:
        return ""
    lines = ["DATABASES (Environment → Database; use the db_* tools, never a client in the shell):"]
    for d in dbs:
        v = describe(d, store, tenant_id, project_id)
        rule = {"open": "reads and writes run", "approve": "writes wait for the user's Approve",
                "read": "read-only"}[d["policy"]]
        bound = ", ".join(f"{b['service']}.{b['var']}" for b in d["bindings"])
        lines.append(f"- {d['name']}: {d['engine']} {v['host']}/{v['database']} · {d['kind']} · {rule}"
                     + (f" · used by {bound}" if bound else "")
                     + (f" · {d['notes']}" if d["notes"] else ""))
    lines.append("The shell already has each test database in the variables its service reads; "
                 "production connection strings are never in it.")
    recent = [a for a in store.db_approvals.list(tenant_id, project_id, limit=5)
              if a["status"] != "pending"]
    for a in recent:
        out = a.get("result") or {}
        lines.append(f"- earlier {a['action']} {a['id']}: {a['status']}"
                     + (f" ({out.get('error') or out.get('summary') or ''})"[:200] if out else ""))
    return "\n".join(lines)


# --------------------------------------------------------------------------- migrations

def _ef_projects(repo: Path) -> Tuple[Optional[Path], Optional[Path]]:
    """(the project holding Migrations/, the web project that starts the app)."""
    migrations = startup = None
    for csproj in sorted(repo.rglob("*.csproj")):
        if any(part in ("bin", "obj", "node_modules") for part in csproj.parts):
            continue
        text = csproj.read_text(encoding="utf-8", errors="ignore")
        if migrations is None and any(csproj.parent.rglob("Migrations/*ModelSnapshot.cs")):
            migrations = csproj
        if startup is None and "Microsoft.NET.Sdk.Web" in text:
            startup = csproj
    return migrations, startup or migrations


def detect_framework(repo: Path) -> Optional[str]:
    if _ef_projects(repo)[0] is not None:
        return "ef"
    if (repo / "alembic.ini").is_file() or any(repo.glob("*/alembic.ini")):
        return "alembic"
    if (repo / "prisma" / "schema.prisma").is_file():
        return "prisma"
    if (repo / "manage.py").is_file():
        return "django"
    return None


def _dotnet(version: str = "8.0") -> Tuple[str, Path, Dict[str, str]]:
    """``(dotnet, path to dotnet-ef, env)`` — versioned install under tools_dir."""
    from evariste.services.preview import ensure_dotnet
    try:
        return ensure_dotnet(version)
    except RuntimeError as exc:
        raise DatabaseError(str(exc)) from exc


def _run(cmd: List[str], cwd: Path, env: Dict[str, str], timeout: int) -> Dict[str, Any]:
    try:
        proc = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True,
                              timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "exit_code": None, "output": f"timed out after {timeout}s"}
    out = (proc.stdout or "") + (proc.stderr or "")
    return {"ok": proc.returncode == 0, "exit_code": proc.returncode, "output": out[-12_000:]}


def _repo_path(session: Any, repo: str) -> Path:
    for r in getattr(session, "repos", []) or []:
        if _matches(repo, r.name):
            return Path(r.path)
    if session is not None and _matches(repo, Path(session.root).name):
        return Path(session.root)
    names = [r.name for r in getattr(session, "repos", []) or []]
    raise DatabaseError(f"No repo {repo!r} in the checkout. Repos: {', '.join(names)}.")


def migrate(store: Any, tenant_id: str, project_id: str, session: Any, *, repo: str, ref: str,
            context: str = "", reason: str = "", requested_by: Optional[str] = None) -> Dict[str, Any]:
    """Apply ``repo``'s pending migrations to database ``ref``, under its policy.

    EF Core: an idempotent script is generated offline and run as SQL, so the
    approval shows exactly the SQL that will run. Alembic, Prisma and Django
    run their own command with the database in the variables the repo reads."""
    db = _database(store, tenant_id, project_id, ref)
    if db["policy"] == "read":
        raise DatabaseError(f"{db['name']} is read-only for Évariste; migrations are refused.")
    path = _repo_path(session, repo)
    framework = detect_framework(path)
    if framework is None:
        raise DatabaseError(f"No migrations found in {repo} (EF Core, Alembic, Prisma or Django).")
    url, db = ensure_url(store, tenant_id, project_id, db)
    _parts_of(db, store, tenant_id, project_id)  # fail early if host is missing
    binds = [b["var"] for b in db["bindings"] if _matches(b["service"], repo)]
    from evariste.services.preview import child_env
    env = child_env({v: url for v in binds} | {"DATABASE_URL": url})
    branch = getattr(session, "branch", "") or ""
    if framework == "ef":
        mig, startup = _ef_projects(path)
        from evariste.services import runtimes as rt
        ver = rt.version_for(store, tenant_id, project_id, "dotnet", [path])
        _, ef, dn_env = _dotnet(ver)
        env.update(dn_env)
        out_file = Path(tempfile.mkdtemp(prefix="evariste-ef-")) / "migrate.sql"
        # tool-path installs expose ``dotnet-ef``, not the ``dotnet ef`` subcommand
        cmd = [str(ef), "migrations", "script", "--idempotent", "--project", str(mig),
               "--startup-project", str(startup), "-o", str(out_file)]
        if context:
            cmd += ["--context", context]
        made = _run(cmd, path, env, MIGRATE_TIMEOUT)
        if not made["ok"] or not out_file.is_file():
            hint = made["output"]
            if "More than one DbContext" in hint:
                hint = "This repo has several DbContexts; pass context. " + hint[-1500:]
            raise DatabaseError(f"dotnet-ef could not build the migration script: {hint[-3000:]}")
        # utf-8-sig strips the BOM EF Core writes; _clean_sql also guards approve/retry.
        sql = _clean_sql(out_file.read_text(encoding="utf-8-sig"))
        payload = {"framework": "ef", "repo": repo, "context": context, "branch": branch, "sql": sql}
        if db["policy"] == "approve":
            return _request(store, tenant_id, project_id, db, action="migrate", payload=payload,
                            reason=reason, requested_by=requested_by)
        res = _execute(_parts_of(db, store, tenant_id, project_id), sql, write=True)
        return {"database": db["name"], "framework": "ef", "applied": True, **res}
    cmd = {"alembic": ["alembic", "upgrade", "head"],
           "prisma": ["npx", "--yes", "prisma", "migrate", "deploy"],
           "django": ["python", "manage.py", "migrate", "--noinput"]}[framework]
    payload = {"framework": framework, "repo": repo, "branch": branch, "command": shlex.join(cmd)}
    if db["policy"] == "approve":
        return _request(store, tenant_id, project_id, db, action="migrate", payload=payload,
                        reason=reason, requested_by=requested_by)
    cwd = path if framework != "alembic" or (path / "alembic.ini").is_file() \
        else next(path.glob("*/alembic.ini")).parent
    return {"database": db["name"], "framework": framework, **_run(cmd, cwd, env, MIGRATE_TIMEOUT)}


# --------------------------------------------------------------------------- approvals

def approval_view(store: Any, tenant_id: str, project_id: str, a: Dict[str, Any]) -> Dict[str, Any]:
    db = store.databases.get(tenant_id, project_id, a["database_id"])
    payload = dict(a["payload"])
    sql = payload.pop("sql", None)
    return {**a, "payload": payload, "sql": sql, "database": db["name"] if db else "",
            "kind": db["kind"] if db else ""}


def decide(store: Any, tenant_id: str, project_id: str, approval_id: str, *, approve: bool,
           user_id: Optional[str]) -> Dict[str, Any]:
    """Reject, or approve and run exactly what was asked."""
    if not approve:
        done = store.db_approvals.decide(tenant_id, project_id, approval_id, status="rejected",
                                         decided_by=user_id)
        if done is None:
            raise DatabaseError("This request was already decided.")
        view = approval_view(store, tenant_id, project_id, done)
        _publish(tenant_id, project_id, view)
        return view
    taken = store.db_approvals.decide(tenant_id, project_id, approval_id, status="approved",
                                      decided_by=user_id)
    if taken is None:
        raise DatabaseError("This request was already decided.")
    _publish(tenant_id, project_id, approval_view(store, tenant_id, project_id, taken))
    db = store.databases.get(tenant_id, project_id, taken["database_id"])
    payload = taken["payload"]
    try:
        if db is None:
            raise DatabaseError("That database was removed.")
        url, db = ensure_url(store, tenant_id, project_id, db)
        if payload.get("sql"):
            res = _execute(_parts_of(db, store, tenant_id, project_id), payload["sql"], write=True)
            result = {"ok": True, "summary": f"{res['affected']} rows changed in {res['ms']} ms", **res}
        else:
            from evariste.services.preview import child_env
            from evariste.services.repo_workspace import ensure_workspace
            _parts_of(db, store, tenant_id, project_id)  # raise if host missing
            ws = ensure_workspace(tenant_id=tenant_id, project_id=project_id, store=store,
                                  branch=payload.get("branch") or None)
            path = _repo_path(ws, payload["repo"])
            binds = [b["var"] for b in db["bindings"] if _matches(b["service"], payload["repo"])]
            env = child_env({v: url for v in binds} | {"DATABASE_URL": url})
            ran = _run(shlex.split(payload["command"]), path, env, MIGRATE_TIMEOUT)
            result = {**ran, "summary": "migrated" if ran["ok"] else f"exit {ran['exit_code']}"}
        status = "done" if result.get("ok") else "failed"
    except DatabaseError as exc:
        result, status = {"ok": False, "error": str(exc)}, "failed"
    except Exception as exc:
        log.exception("approved database action %s failed", approval_id)
        result, status = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:600]}, "failed"
    final = store.db_approvals.decide(tenant_id, project_id, approval_id, status=status,
                                      result=json.loads(json.dumps(result, default=str)),
                                      only_from="approved")
    view = approval_view(store, tenant_id, project_id, final or taken)
    _publish(tenant_id, project_id, view)
    return view
