"""Tie a local checkout to a dashboard project.

``evariste link <project>`` writes ``.evariste/link.json`` in the repo.
From then on the MCP shim's scanner, after each upload, asks the
gateway to merge that snapshot into the project's graph
(``POST /v1/projects/{id}/sync``), and its WebSocket carries the
project id so the gateway lights the PM's map while the agent reads.

The repo tag is the ``owner/name`` the dashboard attached, matched
against ``git remote get-url origin``; the merge replaces only that
repo's nodes, so a laptop holding one repo never wipes the others.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from evariste.core.config import ws_url_to_http_base

LINK_FILE = Path(".evariste") / "link.json"

_REMOTE = re.compile(r"^(?:[\w.+-]+://)?(?:[^@/]+@)?[^:/]+(?::\d+)?[:/](.+?)(?:\.git)?/?$")


def _git(path: str, *args: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", "-C", path, *args], capture_output=True,
                             text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def remote_full_name(path: str) -> Optional[str]:
    """``git@github.com:owner/name.git`` or ``https://…/owner/name`` → ``owner/name``."""
    url = _git(path, "remote", "get-url", "origin")
    m = _REMOTE.match(url or "")
    return m.group(1) if m else None


def current_branch(path: str) -> Optional[str]:
    return _git(path, "rev-parse", "--abbrev-ref", "HEAD")


def git_user(path: str) -> Optional[str]:
    return _git(path, "config", "user.name")


def read_link(path: str) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads((Path(path) / LINK_FILE).read_text())
    except (OSError, ValueError):
        return None
    return data if data.get("project_id") and data.get("repo") else None


def write_link(path: str, link: Dict[str, Any]) -> Path:
    target = Path(path) / LINK_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(link, indent=2) + "\n")
    ignore = target.parent / ".gitignore"
    if not ignore.exists():
        ignore.write_text("*\n")
    return target


def remove_link(path: str) -> bool:
    target = Path(path) / LINK_FILE
    if not target.exists():
        return False
    target.unlink()
    return True


def _client(timeout: float = 30.0):
    import httpx

    return httpx.Client(timeout=timeout)


def list_projects(server_ws: str, api_key: str) -> List[Dict[str, Any]]:
    with _client() as c:
        r = c.get(f"{ws_url_to_http_base(server_ws)}/v1/projects",
                  headers={"Authorization": f"Bearer {api_key}"})
    r.raise_for_status()
    return r.json()["projects"]


def pick_project(projects: List[Dict[str, Any]], query: str) -> Optional[Dict[str, Any]]:
    """Exact id, else exact name, else a unique case-insensitive name match."""
    for p in projects:
        if p["id"] == query:
            return p
    q = query.casefold()
    exact = [p for p in projects if p["name"].casefold() == q]
    if exact:
        return exact[0]
    loose = [p for p in projects if q in p["name"].casefold()]
    return loose[0] if len(loose) == 1 else None


def pick_repo(project: Dict[str, Any], remote: Optional[str]) -> Optional[str]:
    """The attached repo whose ``owner/name`` matches the git remote."""
    repos: List[str] = project.get("repos") or []
    if remote:
        for r in repos:
            if r.casefold() == remote.casefold():
                return r
        tail = remote.rsplit("/", 1)[-1].casefold()
        hits = [r for r in repos if r.rsplit("/", 1)[-1].casefold() == tail]
        if len(hits) == 1:
            return hits[0]
    return repos[0] if len(repos) == 1 else None


def sync(server_ws: str, api_key: str, link: Dict[str, Any], version: str,
         *, branch: Optional[str] = None) -> Dict[str, Any]:
    with _client(60.0) as c:
        r = c.post(
            f"{ws_url_to_http_base(server_ws)}/v1/projects/{link['project_id']}/sync",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"version": version, "repo": link["repo"],
                  "branch": branch, "who": link.get("who")},
        )
    r.raise_for_status()
    return r.json()


def session_query(link: Dict[str, Any], branch: Optional[str]) -> str:
    """Query string the gateway reads to attribute this socket's tool calls."""
    from urllib.parse import urlencode

    params = {"project": link["project_id"], "repo": link["repo"]}
    if link.get("who"):
        params["who"] = link["who"]
    if branch:
        params["branch"] = branch
    return urlencode(params)
