"""Branches, switch and pull on a shallow clone of a real (local) remote."""
from __future__ import annotations

import subprocess
from pathlib import Path

from evariste.services import git_versions
from evariste.services.git_versions import changes, discard, graph_sources, pull, record_sources, switch, versions
from evariste.services.repo_workspace import _ensure_identity


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def commit(repo: Path, name: str, text: str) -> str:
    (repo / name).write_text(text)
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=Dev", "-c", "user.email=d@x", "commit", "-q", "-m", f"edit {name}")
    return git(repo, "rev-parse", "HEAD")


def setup(tmp_path: Path):
    """A remote with ``main`` and ``feature``, and a shallow clone of main."""
    work = tmp_path / "work"
    work.mkdir()
    git(work, "init", "-q", "-b", "main")
    commit(work, "a.txt", "1")
    git(work, "checkout", "-q", "-b", "feature")
    commit(work, "b.txt", "feature")
    git(work, "checkout", "-q", "main")
    remote = tmp_path / "remote.git"
    git(tmp_path, "clone", "-q", "--bare", str(work), str(remote))
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", "--depth=1", "--single-branch", "-b", "main", f"file://{remote}", str(clone))
    _ensure_identity(clone)
    git_versions._CACHE.clear()
    return work, remote, clone


def test_versions_lists_remote_only_branches_with_their_commits(tmp_path: Path) -> None:
    _work, _remote, clone = setup(tmp_path)
    rv = versions(clone, "o/app")
    names = {b.name: b for b in rv.branches}
    assert rv.current == "main" and names["main"].current
    assert names["feature"].remote and not names["feature"].local
    assert names["feature"].commits[0].subject == "edit b.txt"


def test_branches_come_from_the_cache_until_a_refresh(tmp_path: Path, monkeypatch) -> None:
    work, remote, clone = setup(tmp_path)
    first = versions(clone, "o/app")
    assert first.fetched_at is not None
    commit(work, "c.txt", "later")
    git(work, "push", "-q", str(remote), "main")
    reads = []
    real = git_versions._read_versions
    monkeypatch.setattr(git_versions, "_read_versions", lambda *a: reads.append(a) or real(*a))
    again = versions(clone, "o/app")
    assert reads == [] and again.branches == first.branches
    fresh = versions(clone, "o/app", refresh=True)
    assert len(reads) == 1
    assert next(b for b in fresh.branches if b.name == "main").behind == 1


def test_pull_fast_forwards_to_new_remote_commits(tmp_path: Path) -> None:
    work, remote, clone = setup(tmp_path)
    new = commit(work, "c.txt", "later")
    git(work, "push", "-q", str(remote), "main")
    ok, message = pull(clone)
    assert ok, message
    assert git(clone, "rev-parse", "HEAD") == new
    assert "1 new commit" in message


def test_pull_never_drops_local_commits(tmp_path: Path) -> None:
    work, remote, clone = setup(tmp_path)
    commit(work, "c.txt", "remote")
    git(work, "push", "-q", str(remote), "main")
    mine = commit(clone, "d.txt", "local")
    ok, message = pull(clone)
    assert not ok and "diverged" in message
    assert git(clone, "rev-parse", "HEAD") == mine


def test_switch_checks_out_a_remote_branch_and_refuses_unknown_ones(tmp_path: Path) -> None:
    _work, _remote, clone = setup(tmp_path)
    ok, _ = switch(clone, "feature")
    assert ok and git(clone, "rev-parse", "--abbrev-ref", "HEAD") == "feature"
    assert (clone / "b.txt").exists()
    ok, message = switch(clone, "nope")
    assert not ok and "no branch nope" in message
    ok, _ = switch(clone, "evariste/try-it", create=True)
    assert ok and git(clone, "rev-parse", "--abbrev-ref", "HEAD") == "evariste/try-it"


def test_local_files_never_make_the_repo_dirty(tmp_path: Path) -> None:
    _work, _remote, clone = setup(tmp_path)
    (clone / ".evariste-preview").mkdir()
    (clone / ".evariste-preview" / "preview.log").write_text("log")
    assert git(clone, "status", "--porcelain") == ""


def test_a_rewritten_lockfile_does_not_block_a_switch_but_real_edits_do(tmp_path: Path) -> None:
    work, remote, _clone = setup(tmp_path)
    commit(work, "package-lock.json", "{}")
    git(work, "push", "-q", str(remote), "main")
    clone = tmp_path / "old-clone"
    git(tmp_path, "clone", "-q", "--depth=1", "-b", "main", f"file://{remote}", str(clone))
    (clone / ".evariste").mkdir()
    (clone / ".evariste" / "memory.json").write_text("{}")
    (clone / "package-lock.json").write_text('{"rewritten": true}')
    ok, message = switch(clone, "feature")
    assert ok, message
    assert git(clone, "rev-parse", "--abbrev-ref", "HEAD") == "feature"
    (clone / "a.txt").write_text("mine")
    ok, message = switch(clone, "main")
    assert not ok and "a.txt" in message
    assert (clone / "a.txt").read_text() == "mine"


def test_evariste_folders_do_not_count_as_edits_before_they_are_excluded(tmp_path: Path) -> None:
    _work, remote, _clone = setup(tmp_path)
    clone = tmp_path / "old-clone"
    git(tmp_path, "clone", "-q", "--depth=1", "-b", "main", f"file://{remote}", str(clone))
    (clone / ".evariste-preview").mkdir()
    (clone / ".evariste-preview" / "preview.log").write_text("log")
    assert versions(clone, "o/app").dirty is False


def test_workbench_dirty_ignores_preview_dirs_and_lockfile_only(tmp_path: Path) -> None:
    """Workbench ``uncommitted`` must not fire for Live install noise."""
    from evariste.services.repo_workspace import working_tree_dirty

    _work, remote, _clone = setup(tmp_path)
    clone = tmp_path / "noise-clone"
    git(tmp_path, "clone", "-q", "--depth=1", "-b", "main", f"file://{remote}", str(clone))
    # No exclude yet — preview files would raw-status as untracked.
    (clone / ".evariste-preview").mkdir()
    (clone / ".evariste-preview" / "preview.log").write_text("log")
    (clone / "package-lock.json").write_text('{"rewritten":true}')
    assert working_tree_dirty(clone) is False
    (clone / "src.txt").write_text("real edit")
    assert working_tree_dirty(clone) is True


def test_changes_lists_edits_and_discard_puts_them_back(tmp_path: Path) -> None:
    _work, _remote, clone = setup(tmp_path)
    (clone / "a.txt").write_text("edited")
    (clone / "new.txt").write_text("brand new")
    (clone / ".evariste").mkdir()
    (clone / ".evariste" / "memory.json").write_text("{}")
    listed = {path: status for status, path in changes(clone)}
    assert listed["a.txt"] and listed["new.txt"] == "??"
    assert not any(path.startswith(".evariste") for path in listed)
    discard(clone)
    assert (clone / "a.txt").read_text() == "1"
    assert not (clone / "new.txt").exists()
    assert (clone / ".evariste" / "memory.json").read_text() == "{}"
    assert changes(clone) == []


def test_graph_sources_match_only_their_version(tmp_path: Path) -> None:
    _work, _remote, clone = setup(tmp_path)
    record_sources(tmp_path, "v1", [("o/app", clone)])
    assert graph_sources(tmp_path, "v1")["o/app"]["branch"] == "main"
    assert graph_sources(tmp_path, "v2") == {}
