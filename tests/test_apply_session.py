"""File tools + diff collection for the dashboard apply session.

No network, no LLM. A temp git repo stands in for the shallow clone.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from evariste.services.apply_session import (
    ApplyRepo,
    ApplySession,
    collect_changes,
    exec_apply_tool,
)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args], cwd=str(repo), check=True,
        capture_output=True, text=True,
    )


def _session(tmp_path: Path) -> ApplySession:
    repo = tmp_path / "demo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "hello.txt").write_text("one\n", encoding="utf-8")
    _git(repo, "add", "hello.txt")
    _git(repo, "commit", "-m", "init")
    _git(repo, "checkout", "-b", "evariste/demo-abc")
    return ApplySession(
        root=repo,
        branch="evariste/demo-abc",
        repos=[ApplyRepo(name="acme/demo", path=repo)],
        parent=tmp_path,
    )


def test_write_then_diff_reports_the_file(tmp_path: Path) -> None:
    session = _session(tmp_path)
    out = exec_apply_tool(session, "write_file", {
        "path": "hello.txt",
        "content": "one\ntwo\n",
    })
    assert out is not None and '"ok": true' in out
    changes = collect_changes(session)
    assert len(changes) == 1
    row = changes[0]
    assert row["path"] == "hello.txt"
    assert row["status"] == "modified"
    assert row["additions"] == 1
    assert "two" in row["patch"]


def test_new_file_is_added(tmp_path: Path) -> None:
    session = _session(tmp_path)
    exec_apply_tool(session, "write_file", {
        "path": "notes.md",
        "content": "# hi\n",
    })
    changes = collect_changes(session)
    assert changes[0]["path"] == "notes.md"
    assert changes[0]["status"] == "added"
    assert changes[0]["additions"] >= 1


def test_edit_file_replaces_one_unique_snippet(tmp_path: Path) -> None:
    session = _session(tmp_path)
    (session.root / "hello.txt").write_text("one\ntwo\none\n", encoding="utf-8")
    twice = exec_apply_tool(session, "edit_file", {"path": "hello.txt", "old_string": "one", "new_string": "1"})
    assert twice is not None and "occurs 2 times" in twice
    ok = exec_apply_tool(session, "edit_file", {"path": "hello.txt", "old_string": "two\none", "new_string": "2\n1"})
    assert ok is not None and '"ok": true' in ok
    assert (session.root / "hello.txt").read_text(encoding="utf-8") == "one\n2\n1\n"


def test_read_file_numbers_lines_and_slices(tmp_path: Path) -> None:
    session = _session(tmp_path)
    (session.root / "hello.txt").write_text("a\nb\nc\n", encoding="utf-8")
    assert exec_apply_tool(session, "read_file", {"path": "hello.txt", "start_line": 2, "end_line": 3}) == "2\tb\n3\tc"


def test_search_greps_every_repo_with_its_folder(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    repos = []
    for name in ("front", "back"):
        repo = root / name
        repo.mkdir(parents=True)
        _git(repo, "init")
        (repo / "env.ts").write_text(f"const KEY = 'VITE_DRIVE_{name.upper()}';\n", encoding="utf-8")
        _git(repo, "add", "env.ts")
        repos.append(ApplyRepo(name=f"acme/{name}", path=repo))
    session = ApplySession(root=root, branch="evariste/x", repos=repos, parent=tmp_path)
    out = exec_apply_tool(session, "search", {"pattern": "VITE_DRIVE_[A-Z]+"})
    assert out is not None
    assert sorted(out.splitlines()) == [
        "back/env.ts:1:const KEY = 'VITE_DRIVE_BACK';",
        "front/env.ts:1:const KEY = 'VITE_DRIVE_FRONT';",
    ]
    only = exec_apply_tool(session, "search", {"pattern": "VITE_DRIVE", "path": "front"})
    assert only == "front/env.ts:1:const KEY = 'VITE_DRIVE_FRONT';"


def test_path_escape_is_refused(tmp_path: Path) -> None:
    session = _session(tmp_path)
    out = exec_apply_tool(session, "read_file", {"path": "../secret"})
    assert out is not None
    assert "escapes" in out


def test_unknown_tool_falls_through(tmp_path: Path) -> None:
    session = _session(tmp_path)
    assert exec_apply_tool(session, "seek", {"query": "x"}) is None


def test_list_dir_hides_git(tmp_path: Path) -> None:
    session = _session(tmp_path)
    out = exec_apply_tool(session, "list_dir", {"path": "."})
    assert out is not None
    assert "hello.txt" in out
    assert ".git" not in out


def test_write_notifies_after_success(tmp_path: Path) -> None:
    session = _session(tmp_path)
    seen: list[tuple[str, str]] = []
    exec_apply_tool(
        session, "write_file",
        {"path": "hello.txt", "content": "one\n"},
        on_work=lambda tool, path: seen.append((tool, path)),
    )
    assert seen == [("write_file", "hello.txt")]


def test_failed_read_does_not_notify(tmp_path: Path) -> None:
    session = _session(tmp_path)
    seen: list[tuple[str, str]] = []
    exec_apply_tool(
        session, "read_file", {"path": "missing.txt"},
        on_work=lambda tool, path: seen.append((tool, path)),
    )
    assert seen == []
