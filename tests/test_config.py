"""Tests for ``evariste.core.config`` — the user-side credentials store.

We exercise the full surface a real user touches:
  * fresh-install path returns an empty Config (no exception)
  * round-trip through ``save`` → ``load`` preserves fields
  * malformed JSON raises a clear error
  * file mode is 0600 on POSIX
  * status_summary masks the API key
  * ``EVARISTE_CONFIG`` env var redirects the default path

The tests use ``monkeypatch.setenv`` for env-var overrides rather
than touching ``os.environ`` directly, so a failure in one test
doesn't leak into the next.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from evariste.core import config as cfg_mod


def _set_config(monkeypatch, path: Path) -> None:
    monkeypatch.setenv("EVARISTE_CONFIG", str(path))


def test_load_missing_returns_empty(tmp_path: Path, monkeypatch) -> None:
    _set_config(monkeypatch, tmp_path / "config.json")
    cfg = cfg_mod.load()
    assert cfg.api_key is None
    assert cfg.server_url == cfg_mod.DEFAULT_SERVER_URL
    assert cfg.is_logged_in() is False


def test_save_then_load_roundtrip(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "config.json"
    _set_config(monkeypatch, target)

    cfg = cfg_mod.Config(
        api_key="sk_live_" + "a" * 24,
        server_url="ws://127.0.0.1:8080/v1/mcp/ws",
        defaults={"scan_timeout": 90},
    )
    written = cfg_mod.save(cfg)
    assert written == target
    assert target.exists()

    loaded = cfg_mod.load()
    assert loaded.api_key == cfg.api_key
    assert loaded.server_url == cfg.server_url
    assert loaded.defaults == {"scan_timeout": 90}
    assert loaded.is_logged_in()
    assert loaded.memory_write is True


def test_memory_write_missing_key_defaults_on(tmp_path: Path, monkeypatch) -> None:
    """Old configs without the key must stamp — enable is the exception."""
    target = tmp_path / "config.json"
    _set_config(monkeypatch, target)
    target.write_text(json.dumps({
        "api_key": "sk_live_" + "m" * 24,
        "server_url": cfg_mod.DEFAULT_SERVER_URL,
    }), encoding="utf-8")
    assert cfg_mod.load().memory_write is True


def test_memory_write_roundtrip(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "config.json"
    _set_config(monkeypatch, target)
    cfg_mod.save(cfg_mod.Config(
        api_key="sk_live_" + "c" * 24,
        memory_write=True,
    ))
    loaded = cfg_mod.load()
    assert loaded.memory_write is True
    assert "write on" in cfg_mod.status_summary(loaded, target)


def test_llm_byok_roundtrip(tmp_path: Path, monkeypatch) -> None:
    """Users bring their own LLM key; we persist it (0600) and never
    invent a default."""
    target = tmp_path / "config.json"
    _set_config(monkeypatch, target)
    cfg_mod.save(cfg_mod.Config(
        api_key="sk_test_" + "b" * 24,
        llm_api_key="sk-user-owned-key-xxxx",
        llm_provider="openai",
    ))
    loaded = cfg_mod.load()
    assert loaded.llm_api_key == "sk-user-owned-key-xxxx"
    assert loaded.llm_provider == "openai"
    summary = cfg_mod.status_summary(loaded, target)
    assert "your key" in summary
    assert "sk-user-owned-key-xxxx" not in summary


@pytest.mark.skipif(os.name != "posix",
                    reason="0600 permission check is POSIX-only")
def test_save_writes_with_0600_perms(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "config.json"
    _set_config(monkeypatch, target)

    cfg_mod.save(cfg_mod.Config(api_key="sk_live_" + "x" * 24))

    mode = stat.S_IMODE(target.stat().st_mode)
    # Owner read+write only — no group, no world.
    assert mode == 0o600, f"expected 0o600, got {oct(mode)}"


def test_load_malformed_raises(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "config.json"
    target.write_text("{this is not json", encoding="utf-8")
    _set_config(monkeypatch, target)

    with pytest.raises(RuntimeError) as exc:
        cfg_mod.load()
    # Error message should mention the path so the user knows where
    # to look. We don't assert on punctuation — just substring.
    assert str(target) in str(exc.value)


def test_load_non_object_raises(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "config.json"
    target.write_text('["not", "an", "object"]', encoding="utf-8")
    _set_config(monkeypatch, target)

    with pytest.raises(RuntimeError):
        cfg_mod.load()


def test_load_ignores_unknown_keys(tmp_path: Path, monkeypatch) -> None:
    """A forward-compat config (written by a newer release with extra
    fields) must not break the older shim that reads it."""
    target = tmp_path / "config.json"
    target.write_text(json.dumps({
        "api_key": "sk_live_" + "y" * 24,
        "server_url": cfg_mod.DEFAULT_SERVER_URL,
        "future_field_we_dont_know_about": {"version": 7},
    }), encoding="utf-8")
    _set_config(monkeypatch, target)

    cfg = cfg_mod.load()
    assert cfg.is_logged_in()


def test_status_summary_masks_key(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "config.json"
    _set_config(monkeypatch, target)

    full = "sk_live_abcdefghij" + "z" * 12 + "WXYZ"
    cfg_mod.save(cfg_mod.Config(api_key=full))

    summary = cfg_mod.status_summary()
    # The full key must NOT appear in the masked output.
    assert full not in summary
    # The prefix and last 4 chars are visible — that's the whole
    # point of masking, you should still recognize *which* key it is.
    assert full[:8] in summary
    assert full[-4:] in summary


def test_status_summary_logged_out(tmp_path: Path, monkeypatch) -> None:
    _set_config(monkeypatch, tmp_path / "config.json")
    summary = cfg_mod.status_summary()
    assert "not logged in" in summary
    assert "evariste login" in summary


def test_require_login_exits_when_missing(tmp_path: Path,
                                          monkeypatch,
                                          capsys) -> None:
    _set_config(monkeypatch, tmp_path / "config.json")
    with pytest.raises(SystemExit) as exc:
        cfg_mod.require_login()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "not logged in" in err
    assert "evariste login" in err


def test_save_atomic_rename(tmp_path: Path, monkeypatch) -> None:
    """If the save crashes mid-write, the existing file should be
    untouched. We simulate by checking the .tmp file is gone after
    a successful save (no leftover sentinel)."""
    target = tmp_path / "config.json"
    _set_config(monkeypatch, target)

    cfg_mod.save(cfg_mod.Config(api_key="sk_live_" + "q" * 24))

    leftovers = list(tmp_path.glob("*.tmp"))
    assert leftovers == []
