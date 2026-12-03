"""``evariste sim``: which simulator it boots, and how it waits for Live's tunnel."""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from evariste.cli.commands import sim

DEVICES = {
    "com.apple.CoreSimulator.SimRuntime.iOS-17-5": [
        {"udid": "old", "name": "iPhone 15", "state": "Shutdown", "isAvailable": True},
    ],
    "com.apple.CoreSimulator.SimRuntime.iOS-18-2": [
        {"udid": "ipad", "name": "iPad Air", "state": "Shutdown", "isAvailable": True},
        {"udid": "new", "name": "iPhone 16 Pro", "state": "Shutdown", "isAvailable": True},
    ],
    "com.apple.CoreSimulator.SimRuntime.watchOS-11-0": [
        {"udid": "watch", "name": "Apple Watch", "state": "Booted", "isAvailable": True},
    ],
}


def test_the_newest_iphone_unless_one_is_booted_or_named() -> None:
    assert sim.pick_device(DEVICES, None)["udid"] == "new"
    assert sim.pick_device(DEVICES, "iPhone 15")["udid"] == "old"
    assert sim.pick_device(DEVICES, "iPhone 99") is None
    booted = {**DEVICES, "com.apple.CoreSimulator.SimRuntime.iOS-17-5": [
        {"udid": "old", "name": "iPhone 15", "state": "Booted", "isAvailable": True}]}
    assert sim.pick_device(booted, None)["udid"] == "old"


class _Resp:
    def __init__(self, body: Dict[str, Any]) -> None:
        self.body = body

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Dict[str, Any]:
        return self.body


class _Client:
    """Live answers with these states in turn; Run calls are recorded."""

    def __init__(self, states: List[Dict[str, Any]]) -> None:
        self.states = states
        self.posted: List[Any] = []

    def get(self, url: str) -> _Resp:
        return _Resp(self.states.pop(0) if len(self.states) > 1 else self.states[0])

    def post(self, url: str, json: Any) -> _Resp:
        self.posted.append(json)
        return _Resp({})


def _state(**app: Any) -> Dict[str, Any]:
    apps = [{"repo": "o/mobile-app", "kind": "expo", "running": True, **app}] if app else []
    return {"repos": [{"name": "o/mobile-app"}], "preview_apps": apps}


def test_it_starts_the_repo_and_waits_for_the_tunnel(monkeypatch) -> None:
    monkeypatch.setattr(sim.time, "sleep", lambda s: None)
    client = _Client([_state(), _state(log="installing"), _state(native_url="exp://x.exp.direct", sdk="58.0.0")])
    app = sim.wait_for_app(client, "https://e", "prj", "mobile-app")
    assert client.posted == [{"repos": ["o/mobile-app"]}]
    assert app["native_url"] == "exp://x.exp.direct"


def test_without_a_repo_nothing_starts(monkeypatch) -> None:
    with pytest.raises(sim.SimError, match="no Expo app"):
        sim.wait_for_app(_Client([_state()]), "https://e", "prj", None)


def test_an_app_that_stops_says_why(monkeypatch) -> None:
    monkeypatch.setattr(sim.time, "sleep", lambda s: None)
    client = _Client([_state(log="x"), _state(running=False, log="Cannot find module")])
    with pytest.raises(sim.SimError, match="Cannot find module"):
        sim.wait_for_app(client, "https://e", "prj", None)
