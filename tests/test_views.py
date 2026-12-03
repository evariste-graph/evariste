"""The graph and Live follow the chat's checkout unless pinned to a branch."""
from __future__ import annotations

from pathlib import Path

from evariste.schemas.workspace import GitMove
from evariste.services.apply_session import ApplyRepo, ApplySession
from evariste.services.views import fingerprint, labels, paths, pin, pins

from tests.test_git_versions import commit, git, setup


def session_for(tmp_path: Path, clone: Path) -> ApplySession:
    parent = tmp_path / "project"
    parent.mkdir(exist_ok=True)
    moved = parent / "o__app"
    if not moved.exists():
        clone.rename(moved)
    return ApplySession(root=moved, branch="main", repos=[ApplyRepo(name="o/app", path=moved, branch="main")],
                        parent=parent, persistent=True)


def test_views_follow_the_chat_by_default(tmp_path: Path) -> None:
    _work, _remote, clone = setup(tmp_path)
    s = session_for(tmp_path, clone)
    assert paths(s, "graph") == [("o/app", s.repos[0].path)]
    assert labels(s, "live") == {"o/app": "main"}


def test_a_pinned_view_reads_its_branch_while_the_chat_stays(tmp_path: Path) -> None:
    _work, _remote, clone = setup(tmp_path)
    s = session_for(tmp_path, clone)
    ok, message = pin(s.parent, "live", "o/app", s.repos[0].path, "feature")
    assert ok, message
    [(_, tree)] = paths(s, "live")
    assert tree != s.repos[0].path and (tree / "b.txt").exists()
    assert not (s.repos[0].path / "b.txt").exists()
    assert git(s.repos[0].path, "rev-parse", "--abbrev-ref", "HEAD") == "main"
    assert labels(s, "live") == {"o/app": "feature"}
    assert paths(s, "graph") == [("o/app", s.repos[0].path)]


def test_a_pinned_view_moves_with_its_branch(tmp_path: Path) -> None:
    work, remote, clone = setup(tmp_path)
    s = session_for(tmp_path, clone)
    pin(s.parent, "graph", "o/app", s.repos[0].path, "feature")
    was = fingerprint(s, "graph")
    git(work, "checkout", "-q", "feature")
    commit(work, "c.txt", "later")
    git(work, "push", "-q", str(remote), "feature")
    git(s.repos[0].path, "fetch", "-q", "origin", "+refs/heads/feature:refs/remotes/origin/feature")
    assert fingerprint(s, "graph") != was
    [(_, tree)] = paths(s, "graph")
    assert (tree / "c.txt").exists()


def test_pinning_the_chats_branch_or_nothing_follows_the_chat(tmp_path: Path) -> None:
    _work, _remote, clone = setup(tmp_path)
    s = session_for(tmp_path, clone)
    pin(s.parent, "live", "o/app", s.repos[0].path, "feature")
    ok, _ = pin(s.parent, "live", "o/app", s.repos[0].path, None)
    assert ok and pins(s.parent)["live"] == {}
    assert not (s.parent / ".views" / "live" / "o__app").exists()
    pin(s.parent, "graph", "o/app", s.repos[0].path, "main")
    assert pins(s.parent)["graph"] == {}


def test_unknown_branches_are_refused(tmp_path: Path) -> None:
    _work, _remote, clone = setup(tmp_path)
    s = session_for(tmp_path, clone)
    ok, message = pin(s.parent, "graph", "o/app", s.repos[0].path, "nope")
    assert not ok and "no branch nope" in message


def test_a_view_left_out_of_a_switch_stays_on_the_chats_old_branch(tmp_path: Path) -> None:
    from evariste.api.routers.projects.git import _switch

    _work, _remote, clone = setup(tmp_path)
    s = session_for(tmp_path, clone)
    rows = _switch(s, list(s.repos), GitMove(branch="feature", views=["chat", "graph"]))
    assert rows[0].ok and rows[0].branch == "feature"
    assert pins(s.parent) == {"graph": {}, "live": {"o/app": "main"}}
    assert labels(s, "graph") == {"o/app": "feature"}
    assert labels(s, "live") == {"o/app": "main"}


def test_restarting_one_app_leaves_the_others_worktree_alone(tmp_path: Path) -> None:
    work, remote, clone = setup(tmp_path)
    s = session_for(tmp_path, clone)
    pin(s.parent, "live", "o/app", s.repos[0].path, "feature")
    [(_, tree)] = paths(s, "live")
    git(work, "checkout", "-q", "feature")
    commit(work, "c.txt", "later")
    git(work, "push", "-q", str(remote), "feature")
    git(s.repos[0].path, "fetch", "-q", "origin", "+refs/heads/feature:refs/remotes/origin/feature")

    paths(s, "live", only=["o/other"])
    assert not (tree / "c.txt").exists()
    paths(s, "live", only=["o/app"])
    assert (tree / "c.txt").exists()


def test_a_git_change_restarts_only_the_live_apps_that_moved(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from evariste.api.routers.projects import git as git_routes
    from evariste.services import preview, views

    restarted: list = []
    monkeypatch.setattr(preview, "current", lambda t, p: SimpleNamespace(
        services=[SimpleNamespace(repo="o/api"), SimpleNamespace(repo="o/web")]))
    monkeypatch.setattr(views, "run_live", lambda session, store, t, p, graph, repos: restarted.append(repos))
    s = SimpleNamespace()
    assert git_routes._restart_preview("t", "p", None, s, {}, ["o/api", "o/gone"])
    assert restarted == [["o/api"]]
    assert not git_routes._restart_preview("t", "p", None, s, {}, ["o/gone"])
