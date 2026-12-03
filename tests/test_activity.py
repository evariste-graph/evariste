"""Activity bus and path→node matching. No network."""
from __future__ import annotations

import asyncio

from evariste.services.activity import ActivityBus, nodes_for_path


def test_nodes_for_path_matches_scan_suffix() -> None:
    files = [
        ("mod.hello", "/scan/acme/src/hello.py"),
        ("fn.hello", "/scan/acme/src/hello.py"),
        ("fn.other", "/scan/acme/src/other.py"),
    ]
    assert nodes_for_path(files, "src/hello.py") == ["mod.hello", "fn.hello"]
    assert nodes_for_path(files, ".") == []
    assert nodes_for_path(files, "") == []


def test_nodes_for_path_picks_the_repo_in_a_multi_repo_checkout() -> None:
    # Both repos were scanned from temp clones that are gone; both
    # have ``src/index.ts``.
    files = [
        ("web.index", "/tmp/evariste-rescan-r1-x/src/index.ts", "acme/web"),
        ("api.index", "/tmp/evariste-rescan-r2-y/src/index.ts", "acme/api"),
        ("gh.ci", "/tmp/evariste-rescan-r2-y/.github/ci.yml", "acme/api"),
    ]
    checkout = [("acme/web", "acme__web"), ("acme/api", "acme__api")]
    assert nodes_for_path(files, "acme__api/src/index.ts", checkout) == ["api.index"]
    assert nodes_for_path(files, "./acme__web/src/index.ts", checkout) == ["web.index"]
    assert nodes_for_path(files, "acme__api/.github/ci.yml", checkout) == ["gh.ci"]
    assert nodes_for_path(files, "src/index.ts", [("acme/web", "acme__web")]) == ["web.index"]


def test_publish_reaches_subscriber() -> None:
    bus = ActivityBus()

    async def _run() -> None:
        bus.bind_loop(asyncio.get_running_loop())
        queue = bus.subscribe("tenant", "project")
        bus.publish("tenant", "project", {"type": "edit", "path": "a.py"})
        event = await asyncio.wait_for(queue.get(), timeout=1)
        assert event["path"] == "a.py"
        bus.unsubscribe("tenant", "project", queue)
        bus.publish("tenant", "project", {"type": "edit", "path": "b.py"})
        assert queue.empty()

    asyncio.run(_run())
