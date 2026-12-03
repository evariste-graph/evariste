"""Évariste's own actions typed in the chat run directly; anything else is a turn."""
from __future__ import annotations

import pytest

from evariste.services.chat_commands import Command, parse, requested_push_command

REPOS = ["acme/admin-portal", "acme/frontend-mvp"]


@pytest.mark.parametrize("text, expected", [
    ("push", Command("push")),
    ("Push the branch", Command("push")),
    ("commit and push", Command("push")),
    ("please commit and push all branches", Command("push")),
    ("please push my changes to github", Command("push")),
    ("push admin-portal", Command("push", "acme/admin-portal")),
    ("push to main", Command("push_main")),
    ("commit and push all branches and main", Command("push_main")),
    ("push frontend-mvp onto master", Command("push_main", "acme/frontend-mvp")),
    ("start preview", Command("preview_start")),
    ("restart the live preview", Command("preview_restart")),
    ("stop preview", Command("preview_stop")),
    ("fix preview", Command("preview_fix")),
    ("fix live", Command("preview_fix")),
    ("reinfer preview", Command("preview_fix")),
])
def test_commands(text: str, expected: Command) -> None:
    assert parse(text, REPOS) == expected


@pytest.mark.parametrize("text", [
    "why does the push fail",
    "push the login fix and update the tests",
    "add a preview button to the dashboard",
    "push admin-portal and frontend-mvp",
    "fix the payment page",
    "",
])
def test_turns_stay_turns(text: str) -> None:
    assert parse(text, REPOS) is None


def test_requested_push_command_on_compound_turn() -> None:
    msg = "Commit and push all branches and main, and make sure the production branch has all the test data."
    assert parse(msg, REPOS) is None  # still runs an LLM turn to check test data
    assert requested_push_command(msg, REPOS) == Command("push_main")
    assert requested_push_command("why does push fail", REPOS) is None
    assert requested_push_command("do not push yet", REPOS) is None
    assert requested_push_command("update the seed and push admin-portal", REPOS) == Command(
        "push", "acme/admin-portal"
    )
