"""Tests for optional MCP background runtime probe."""

from __future__ import annotations

from pathlib import Path

from evariste.runtime.auto_trace import _repo_may_run_pytest, _truthy_auto_trace


def test_auto_trace_pytest_detection(tmp_path: Path) -> None:
    assert _repo_may_run_pytest(tmp_path) is False
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text("def test_a(): pass\n")
    assert _repo_may_run_pytest(tmp_path) is True


def test_auto_trace_env_toggle(monkeypatch) -> None:
    monkeypatch.delenv("EVARISTE_AUTO_TRACE", raising=False)
    assert _truthy_auto_trace() is True
    monkeypatch.setenv("EVARISTE_AUTO_TRACE", "0")
    assert _truthy_auto_trace() is False
