"""Local workspace project & repository auto-discovery."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, List, Tuple


def is_local_mode() -> bool:
    """True when running in single-project local workspace mode."""
    return os.environ.get("EVARISTE_LOCAL_MODE", "").strip().lower() in ("1", "true", "yes", "on")


def discover_local_repos(root: Path) -> List[Tuple[str, Path]]:
    """Return ``[(repo_name, path), ...]`` for a local workspace directory on disk."""
    seen_paths: set[str] = set()
    results: List[Tuple[str, Path]] = []

    def _add(name: str, p: Path) -> None:
        resolved = p.resolve()
        key = str(resolved)
        if key not in seen_paths and resolved.is_dir():
            seen_paths.add(key)
            results.append((name or resolved.name or "workspace", resolved))

    skip = {".git", ".cursor", ".evariste", ".venv", "venv", "node_modules", "__pycache__", "dist", "build"}
    child_git_repos: List[Tuple[str, Path]] = []
    try:
        for child in sorted(root.iterdir(), key=lambda p: p.name):
            if child.name.startswith(".") or child.name in skip or not child.is_dir():
                continue
            if (child / ".git").exists():
                child_git_repos.append((child.name, child.resolve()))
    except OSError:
        pass
    if child_git_repos:
        for name, p in child_git_repos:
            _add(name, p)
    else:
        _add(root.name or "workspace", root)

    manifest = root / ".evariste" / "repos.json"
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            for item in (data.get("repos") or []) if isinstance(data, dict) else []:
                if isinstance(item, dict) and item.get("path"):
                    p = Path(str(item["path"])).expanduser()
                    _add(str(item.get("name") or p.name), p)
                elif isinstance(item, str):
                    p = Path(item).expanduser()
                    _add(p.name, p)
        except Exception:
            pass
    return results


def ensure_local_project(store: Any) -> str:
    """Ensure the local workspace has a project and attach any discovered disk repos."""
    projects = getattr(store, "projects", None)
    if projects is None:
        return ""
    existing = [p for p in projects.list() if p.get("kind") != "example"]
    if existing:
        project_id = str(existing[0]["id"])
    else:
        name = os.environ.get("EVARISTE_PROJECT_NAME", "Workspace").strip() or "Workspace"
        created = projects.create(name=name, description="Local workspace")
        project_id = str(created.id)

    raw_local_path = os.environ.get("EVARISTE_LOCAL_REPO_PATH", "").strip()
    repos_repo = getattr(store, "repos", None)
    if raw_local_path and repos_repo is not None:
        local_root = Path(raw_local_path).expanduser()
        if local_root.is_dir():
            discovered = discover_local_repos(local_root.resolve())
            current_repos = {r.name: r for r in repos_repo.list()}
            attached_ids = {r.id for r in repos_repo.list_for_project(project_id)}
            for repo_name, repo_path in discovered:
                row = current_repos.get(repo_name)
                if row is None:
                    row = repos_repo.create(
                        name=repo_name,
                        provider="local",
                        provider_repo_id=str(repo_path),
                    )
                if row.id not in attached_ids:
                    repos_repo.attach(project_id, row.id)

    return project_id
