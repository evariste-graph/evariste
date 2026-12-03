"""The database a project's previews run against.

Two modes, stored per project:

* ``generated`` (default): a SQLite file built from the scanned ORM
  models with filler rows (:mod:`evariste.analysis.testdb`). Rebuilt after every
  rescan, so it follows the schema.
* ``custom``: the team's own test database, entered as environment
  variables in the dashboard and sealed at rest
  (:mod:`.secrets_box`).

Either way a preview gets only these variables on top of a minimal
environment: never this server's secrets, never its database.
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

from evariste.analysis import testdb
from evariste.core.secrets import seal, unseal
from evariste.graph.model import Graph
from evariste.services.repo_workspace import project_dir

log = logging.getLogger(__name__)

_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_MAX_VARS = 80


def db_path(tenant_id: str, project_id: str) -> Path:
    return project_dir(tenant_id, project_id) / ".evariste-testdb" / "test.sqlite"


def generate(store: Any, tenant_id: str, project_id: str, graph: Graph) -> Dict[str, Any]:
    """Build the SQLite copy and remember what is in it."""
    path = db_path(tenant_id, project_id)
    built = testdb.build_sqlite(graph, path)
    summary = {**built, "engine": "SQLite", "url": testdb.database_url(graph, path)}
    store.test_db.put(tenant_id, project_id, summary=summary)
    return summary


def refresh_after_scan(store: Any, tenant_id: str, project_id: str, graph: Graph) -> None:
    """Rebuild the generated database; a failure never fails the scan."""
    try:
        if store.test_db.get(tenant_id, project_id).mode == "generated":
            generate(store, tenant_id, project_id, graph)
    except Exception:
        log.exception("test database build failed for %s", project_id)


class UnsafeValue(ValueError):
    """A variable the dashboard must not accept."""


def check_custom(env: Dict[str, str]) -> Dict[str, str]:
    """Clean the variables a user typed, or raise :class:`UnsafeValue`."""
    if len(env) > _MAX_VARS:
        raise UnsafeValue(f"At most {_MAX_VARS} variables.")
    server_values = {v for v in os.environ.values() if len(v) >= 8}
    clean: Dict[str, str] = {}
    for key, value in env.items():
        key = key.strip()
        if not _ENV_NAME.match(key):
            raise UnsafeValue(f"{key!r} is not a variable name (A-Z, 0-9, _).")
        value = value.strip()
        if value in server_values:
            raise UnsafeValue(f"{key} is a value this server itself uses. Give a test database instead.")
        clean[key] = value
    return clean


def save_custom(store: Any, tenant_id: str, project_id: str, env: Dict[str, str]) -> None:
    store.test_db.put(tenant_id, project_id, mode="custom", env_sealed=seal(check_custom(env)))


def masked(env: Dict[str, str]) -> Dict[str, str]:
    """What the panel shows: the host of a URL, never a password."""
    out: Dict[str, str] = {}
    for key, value in env.items():
        if "://" in value and "," not in value and " " not in value.strip():
            try:
                parts = urlsplit(value.strip())
                hostname = parts.hostname
                port_num = parts.port if hostname else None
            except ValueError:
                parts = None
                hostname = None
                port_num = None
        else:
            parts = None
            hostname = None
            port_num = None
        if parts is not None and hostname:
            port = f":{port_num}" if port_num else ""
            out[key] = f"{parts.scheme}://•••@{hostname}{port}{parts.path}"
        else:
            out[key] = "•" * 8 if value else ""
    return out


def custom_env(store: Any, tenant_id: str, project_id: str) -> Dict[str, str]:
    row = store.test_db.get(tenant_id, project_id)
    return unseal(row.env_sealed) if row.env_sealed else {}


def with_dotnet_aliases(env: Dict[str, str]) -> Dict[str, str]:
    """Expose DATABASE_URL as ASP.NET ``ConnectionStrings__*`` env vars."""
    out = dict(env)
    url = out.get("DATABASE_URL") or out.get("ConnectionStrings__DefaultConnection")
    if url and "ConnectionStrings__DefaultConnection" not in out:
        out["ConnectionStrings__DefaultConnection"] = url
    if url and "ConnectionStrings__Default" not in out:
        out["ConnectionStrings__Default"] = url
    return out


def preview_env(store: Any, tenant_id: str, project_id: str) -> Optional[Dict[str, str]]:
    """Variables for the apps under preview, or ``None`` when there is
    no test database yet (the preview then runs without one)."""
    row = store.test_db.get(tenant_id, project_id)
    if row.mode == "custom":
        env = custom_env(store, tenant_id, project_id)
        return with_dotnet_aliases({**env, "EVARISTE_TEST_DB": "1"}) if env else None
    url = row.summary.get("url")
    if url and db_path(tenant_id, project_id).is_file():
        return with_dotnet_aliases(testdb.preview_env(url))
    return None
