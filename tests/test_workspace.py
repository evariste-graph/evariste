"""Persistent checkout: per-repo commit, revert, leave the files."""
from __future__ import annotations

import subprocess
from pathlib import Path

from evariste.services.apply_session import ApplyRepo, ApplySession, close_apply_session
from evariste.services.repo_workspace import (
    _current_branch,
    _ensure_branch,
    commit_session,
    heads,
    list_branches,
    list_files,
    new_branch_name,
    push_repo,
    revert_repo,
    stash_changes,
)


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=str(repo), check=True,
        capture_output=True, text=True,
    )
    return proc.stdout


def _repo(tmp: Path, name: str) -> Path:
    path = tmp / name
    path.mkdir()
    _git(path, "init")
    _git(path, "config", "user.email", "t@example.com")
    _git(path, "config", "user.name", "t")
    (path / "app.txt").write_text("one\n", encoding="utf-8")
    _git(path, "add", "app.txt")
    _git(path, "commit", "-m", "init")
    _git(path, "checkout", "-b", "evariste/demo")
    return path


def _session(tmp: Path) -> ApplySession:
    front = _repo(tmp, "frontend")
    back = _repo(tmp, "backend")
    return ApplySession(
        root=tmp,
        branch="evariste/demo",
        repos=[
            ApplyRepo(name="acme/frontend", path=front),
            ApplyRepo(name="acme/backend", path=back),
        ],
        parent=tmp,
        persistent=True,
        tenant_id="tnt_test",
        project_id="prj_test",
    )


def test_commit_is_per_repo(tmp_path: Path) -> None:
    session = _session(tmp_path)
    (session.repos[0].path / "app.txt").write_text("one\ntwo\n", encoding="utf-8")
    rows = commit_session(session, "add two")
    assert len(rows) == 1
    assert rows[0]["repo"] == "acme/frontend"
    assert rows[0]["message"] == "add two"
    front = next(h for h in heads(session) if h.name == "acme/frontend")
    back = next(h for h in heads(session) if h.name == "acme/backend")
    assert not front.dirty
    assert not back.dirty
    assert (session.repos[0].path / "app.txt").read_text(encoding="utf-8") == "one\ntwo\n"
    assert (session.repos[1].path / "app.txt").read_text(encoding="utf-8") == "one\n"


def test_commit_only_the_named_repos(tmp_path: Path) -> None:
    session = _session(tmp_path)
    for repo in session.repos:
        (repo.path / "app.txt").write_text("edited\n", encoding="utf-8")
    rows = commit_session(session, "on push", only=["acme/backend"])
    assert [r["repo"] for r in rows] == ["acme/backend"]
    dirty = {h.name: h.dirty for h in heads(session)}
    assert dirty == {"acme/frontend": True, "acme/backend": False}


def test_a_read_only_push_says_how_to_grant_write() -> None:
    from evariste.services.repo_workspace import _push_refusal

    hint = _push_refusal("remote: Write access to repository not granted.\nfatal: unable to access")
    assert hint and "Read and write" in hint
    assert _push_refusal("! [rejected] main -> main (non-fast-forward)") is None


def test_revert_one_repo_leaves_the_other(tmp_path: Path) -> None:
    session = _session(tmp_path)
    first = heads(session)[0].sha
    (session.repos[0].path / "app.txt").write_text("changed\n", encoding="utf-8")
    commit_session(session, "change front")
    (session.repos[1].path / "app.txt").write_text("back-changed\n", encoding="utf-8")
    commit_session(session, "change back")
    revert_repo(session, "acme/frontend", first)
    assert (session.repos[0].path / "app.txt").read_text(encoding="utf-8") == "one\n"
    assert (session.repos[1].path / "app.txt").read_text(encoding="utf-8") == "back-changed\n"


def test_branch_name_comes_from_the_request() -> None:
    name = new_branch_name("On a new branch, create admin access and user management for neil@example.org")
    assert name.startswith("evariste/admin-access-user-management-")
    assert len(name.rsplit("-", 1)[1]) == 4
    assert new_branch_name("").startswith("evariste/change-")


def test_new_branch_starts_at_the_default_branch(tmp_path: Path) -> None:
    origin = _repo(tmp_path, "origin")
    _git(origin, "checkout", "-q", "-B", "main")
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", str(origin), str(clone))
    _git(clone, "config", "user.email", "t@example.com")
    _git(clone, "config", "user.name", "t")
    _ensure_branch(clone, "evariste/first-aaaa")
    (clone / "app.txt").write_text("first change\n", encoding="utf-8")
    # Left uncommitted, as after a failed turn.
    _ensure_branch(clone, "evariste/second-bbbb")
    assert _current_branch(clone) == "evariste/second-bbbb"
    assert (clone / "app.txt").read_text(encoding="utf-8") == "one\n"
    _ensure_branch(clone, "evariste/first-aaaa")
    assert (clone / "app.txt").read_text(encoding="utf-8") == "first change\n"


def _shallow_clone_of_origin(tmp: Path) -> Path:
    """A ``main`` origin with ``feature/login`` on it, cloned like the
    workspace clones: shallow and single-branch."""
    origin = _repo(tmp, "origin")
    _git(origin, "checkout", "-q", "-B", "main")
    _git(origin, "checkout", "-q", "-b", "feature/login")
    (origin / "login.txt").write_text("login\n", encoding="utf-8")
    _git(origin, "add", "login.txt")
    _git(origin, "commit", "-q", "-m", "login")
    _git(origin, "checkout", "-q", "main")
    clone = tmp / "clone"
    _git(tmp, "clone", "-q", "--depth=1", "--single-branch", f"file://{origin}", str(clone))
    _git(clone, "config", "user.email", "t@example.com")
    _git(clone, "config", "user.name", "t")
    return clone


def test_remote_only_branch_is_listed_then_checked_out(tmp_path: Path) -> None:
    clone = _shallow_clone_of_origin(tmp_path)
    session = ApplySession(root=clone, branch="main", repos=[ApplyRepo(name="acme/app", path=clone)])
    [row] = list_branches(session)
    assert (row.current, row.default) == ("main", "main")
    assert row.local == ["main"]
    assert "feature/login" in row.remote and "evariste/demo" in row.remote
    _ensure_branch(clone, "feature/login")
    assert _current_branch(clone) == "feature/login"
    assert (clone / "login.txt").read_text(encoding="utf-8") == "login\n"


def test_push_skips_the_default_branch(tmp_path: Path) -> None:
    clone = _shallow_clone_of_origin(tmp_path)
    session = ApplySession(root=clone, branch="main", repos=[ApplyRepo(name="acme/app", path=clone)])
    rows = push_repo(session, "acme/app")
    assert rows[0]["ok"] is False
    assert "default branch; nothing pushed" in rows[0]["message"]


def test_push_onto_default_without_origin_head_symref(tmp_path: Path) -> None:
    clone = _shallow_clone_of_origin(tmp_path)
    _git(tmp_path / "origin", "config", "receive.denyCurrentBranch", "ignore")
    # Simulate a shallow single-branch clone where origin/HEAD was never set.
    _git(clone, "symbolic-ref", "-d", "refs/remotes/origin/HEAD")
    _git(clone, "checkout", "-q", "-b", "evariste/change-1")
    (clone / "new.txt").write_text("shipped\n", encoding="utf-8")
    _git(clone, "add", "new.txt")
    _git(clone, "commit", "-q", "-m", "ship")
    session = ApplySession(root=clone, branch="evariste/change-1", repos=[ApplyRepo(name="acme/app", path=clone)])
    rows = push_repo(session, "acme/app", onto_default=True)
    assert rows[0]["ok"] is True, rows[0]


def test_files_are_listed_from_the_checkout_root(tmp_path: Path) -> None:
    session = _session(tmp_path)
    assert list_files(session) == ["frontend/app.txt", "backend/app.txt"]
    assert list_files(session, "BACK") == ["backend/app.txt"]


def test_stash_sets_edits_aside_without_deleting_them(tmp_path: Path) -> None:
    session = _session(tmp_path)
    (session.repos[0].path / "app.txt").write_text("asked, not agreed\n", encoding="utf-8")
    assert stash_changes(session, "Évariste ask turn") == ["acme/frontend"]
    assert not heads(session)[0].dirty
    assert "Évariste ask turn" in _git(session.repos[0].path, "stash", "list")


def test_close_keeps_persistent_files(tmp_path: Path) -> None:
    session = _session(tmp_path)
    marker = session.repos[0].path / "app.txt"
    close_apply_session(session)
    assert marker.is_file()
