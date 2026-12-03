"""Temporary checkout the dashboard chat can edit, then diff.

The online chat used to answer in prose only. This module gives one
``POST /projects/{id}/ask`` turn a real git workdir: shallow-clone
every attached repo, expose ``read_file`` / ``write_file`` /
``list_dir`` inside that tree, and turn ``git diff`` into the
``changes`` list the frontend already renders.

A project with GitHub or local repos keeps the clone on the
Fly volume (see :mod:`.workspace`). Tests still build an
ephemeral session whose directory is deleted on close.
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from evariste.agent.coding import _safe_path
from evariste.repositories import Store

log = logging.getLogger(__name__)

FILE_TOOL_NAMES = frozenset({"read_file", "write_file", "edit_file", "list_dir", "search"})

FILE_TOOL_SPECS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a UTF-8 file, with line numbers. Path is relative to the "
                "checkout root. Pass start_line/end_line to read a slice; prefer "
                "excerpt <id> for one symbol."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace one exact, unique snippet of an existing file. "
                "old_string must match the file byte for byte (no line-number "
                "prefixes) and occur once; widen it until it does. Prefer this "
                "to write_file for any existing file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["path", "old_string", "new_string"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": (
                "Regex search over the checkout (git grep). Returns "
                "path:line:text, at most 80 lines. For text the graph does not "
                "model: config keys, env names, strings, CSS."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "description": "Folder or file to limit the search to."},
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Create a new UTF-8 file, or replace a whole file. "
                "Use edit_file to change part of an existing file. "
                "The user sees the resulting diff after this turn."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files under a relative directory (default: checkout root).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
    },
]
# Ask and plan turns read the checkout and never write it.
READ_TOOL_SPECS: List[Dict[str, Any]] = [
    spec for spec in FILE_TOOL_SPECS
    if spec["function"]["name"] not in ("write_file", "edit_file")
]

_PATCH_CAP = 4000


@dataclass
class ApplyRepo:
    """One cloned repo inside the session."""

    name: str
    path: Path
    branch: str = ""


@dataclass
class ApplySession:
    """Checkout the chat writes into.

    ``persistent=True`` is the dashboard path: the directory lives
    on the volume and close does not delete it. Tests leave the
    flag false and get a temp dir that close removes.
    """

    root: Path
    branch: str
    repos: List[ApplyRepo] = field(default_factory=list)
    parent: Path = field(default_factory=Path)
    persistent: bool = False
    tenant_id: Optional[str] = None
    project_id: Optional[str] = None
    note: str = ""


def open_apply_session(
    *,
    tenant_id: str,
    project_id: str,
    store: Store,
    branch: Optional[str] = None,
    repo_branches: Optional[Dict[str, str]] = None,
) -> Optional[ApplySession]:
    """Clone attached repos into a temp dir and check out a branch.

    Returns ``None`` when nothing could be cloned (no repos, no
    token, clone failed). Callers then keep the text-only chat.
    """
    from evariste.services.repo_workspace import ensure_workspace

    try:
        return ensure_workspace(
            tenant_id=tenant_id,
            project_id=project_id,
            store=store,
            branch=branch,
            repo_branches=repo_branches,
        )
    except Exception:
        log.exception("open_apply_session failed")
        return None


def close_apply_session(session: Optional[ApplySession]) -> None:
    """Drop an ephemeral checkout. Persistent ones stay on disk."""
    if session is None or session.persistent:
        return
    shutil.rmtree(session.parent, ignore_errors=True)


def exec_apply_tool(
    session: ApplySession,
    name: str,
    arguments: Dict[str, Any],
    on_work: Optional[Any] = None,
) -> Optional[str]:
    """Run a file tool, or return ``None`` if ``name`` isn't one.

    ``None`` tells the agent loop to fall through to the graph tools.
    ``on_work(tool, relative_path)`` fires after a successful read,
    write, or listing so a socket can light the matching graph nodes.
    """
    if name not in FILE_TOOL_NAMES:
        return None
    try:
        if name == "read_file":
            rel = str(arguments.get("path") or "")
            path = _safe_path(session.root, rel)
            if not path.is_file():
                return json.dumps({"error": f"not a file: {rel}"})
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            start = max(1, int(arguments.get("start_line") or 1))
            end = min(len(lines), int(arguments.get("end_line") or len(lines)))
            text = "\n".join(f"{n}\t{lines[n - 1]}" for n in range(start, end + 1))
            if len(text) > 80_000:
                text = text[:80_000] + "\n…truncated…"
            _notify(on_work, name, rel)
            return text
        if name == "edit_file":
            rel = str(arguments.get("path") or "")
            path = _safe_path(session.root, rel)
            if not path.is_file():
                return json.dumps({"error": f"not a file: {rel}. Use write_file to create it."})
            old = str(arguments.get("old_string") or "")
            text = path.read_text(encoding="utf-8")
            hits = text.count(old) if old else 0
            if hits != 1:
                return json.dumps({
                    "ok": False,
                    "error": "old_string not found" if hits == 0 else f"old_string occurs {hits} times",
                })
            path.write_text(text.replace(old, str(arguments.get("new_string") or ""), 1), encoding="utf-8")
            _notify(on_work, name, rel)
            return json.dumps({"ok": True, "path": rel})
        if name == "search":
            return _search(session, str(arguments.get("pattern") or ""),
                           str(arguments.get("path") or ""))
        if name == "write_file":
            rel = str(arguments.get("path") or "")
            path = _safe_path(session.root, rel)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(arguments.get("content") or ""), encoding="utf-8")
            _notify(on_work, name, rel)
            return json.dumps({"ok": True, "path": rel})
        if name == "list_dir":
            rel = str(arguments.get("path") or ".")
            path = _safe_path(session.root, rel)
            if not path.is_dir():
                return json.dumps({"error": f"not a directory: {rel}"})
            names = sorted(p.name for p in path.iterdir() if p.name != ".git")
            _notify(on_work, name, rel)
            return json.dumps({"path": rel, "entries": names[:200]})
    except ValueError as exc:
        log.warning("apply tool %s rejected path: %s", name, exc)
        return json.dumps({"error": str(exc)})
    except OSError as exc:
        log.warning("apply tool %s filesystem error: %s", name, exc)
        return json.dumps({"error": str(exc)})
    return json.dumps({"error": f"unhandled tool {name}"})


_SEARCH_LINES = 80


def _search(session: ApplySession, pattern: str, rel: str) -> str:
    """``git grep`` each repo the ``rel`` scope covers.

    The checkout root is either one repo or a folder of clones; each
    clone is searched on its own and its hits are prefixed with the
    clone's folder, so the paths work as-is in read_file.
    """
    if not pattern:
        return json.dumps({"error": "pattern is required"})
    root = session.root.resolve()
    scope = _safe_path(session.root, rel).resolve() if rel else root
    out: List[str] = []
    for repo in session.repos:
        repo_path = repo.path.resolve()
        if scope == repo_path or repo_path in scope.parents:
            target = str(scope.relative_to(repo_path)) if scope != repo_path else "."
        elif root == scope or scope in repo_path.parents:
            target = "."
        else:
            continue
        proc = subprocess.run(
            ["git", "grep", "-n", "-I", "-E", "--", pattern, target],
            cwd=str(repo_path), capture_output=True, text=True, timeout=30,
        )
        # git grep exits 1 for "no match", 128 or 2 for a bad pattern.
        if proc.returncode not in (0, 1):
            return json.dumps({"error": proc.stderr.strip()[:300] or "bad pattern"})
        prefix = "" if repo_path == root else f"{repo_path.relative_to(root)}/"
        out.extend(prefix + line[:300] for line in proc.stdout.splitlines())
        if len(out) > _SEARCH_LINES:
            return "\n".join(out[:_SEARCH_LINES]) + "\n…more matches; narrow the pattern or path"
    return "\n".join(out) or "no matches"


def _notify(on_work: Optional[Any], tool: str, path: str) -> None:
    if on_work is None:
        return
    try:
        on_work(tool, path)
    except Exception:
        log.exception("on_work failed for %s %s", tool, path)


def collect_changes(session: ApplySession) -> List[Dict[str, Any]]:
    """Stage everything and return one row per changed file.

    Staging is local to the clone. The workspace module then
    commits per repo; this function only builds the diff the
    user sees in the chat bubble.
    """
    rows: List[Dict[str, Any]] = []
    multi = len(session.repos) > 1
    for repo in session.repos:
        prefix = f"{repo.name}/" if multi else ""
        _git(repo.path, ["add", "-A"])
        numstat = _git(repo.path, ["diff", "--cached", "--numstat"])
        status = _parse_name_status(
            _git(repo.path, ["diff", "--cached", "--name-status"]),
        )
        for line in numstat.splitlines():
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            add_s, del_s, path = parts[0], parts[1], parts[-1]
            additions = int(add_s) if add_s.isdigit() else 0
            deletions = int(del_s) if del_s.isdigit() else 0
            kind = status.get(path, "modified")
            patch = _git(repo.path, ["diff", "--cached", "-U3", "--", path])
            if len(patch) > _PATCH_CAP:
                patch = patch[:_PATCH_CAP] + "\n…truncated…"
            rows.append({
                "path": prefix + path,
                "additions": additions,
                "deletions": deletions,
                "status": kind,
                "patch": patch,
            })
    return rows


def _git(repo: Path, args: List[str]) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        log.warning("git %s failed: %s", args, proc.stderr.strip()[:300])
        return ""
    return proc.stdout


def _parse_name_status(text: str) -> Dict[str, str]:
    """Map a path to ``added`` / ``modified`` / ``deleted`` / ``renamed``."""
    out: Dict[str, str] = {}
    for line in text.splitlines():
        bits = line.split("\t")
        if len(bits) < 2:
            continue
        code, path = bits[0], bits[-1]
        if code.startswith("A"):
            kind = "added"
        elif code.startswith("D"):
            kind = "deleted"
        elif code.startswith("R"):
            kind = "renamed"
        else:
            kind = "modified"
        out[path] = kind
    return out
