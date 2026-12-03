"""
Tests for :mod:`evariste.services.scanning` + the
``POST /projects/{id}/rescan`` endpoint.

We never shell out to real ``git clone`` here — that would make the
test flaky on offline CI runners and need real OAuth tokens.
Instead we monkeypatch :func:`_git_shallow_clone` with a function
that drops a fixture tree into the destination and let the rest of
the pipeline (``static.scan`` → merge → ``put_snapshot``) run for
real. That exercises everything that could regress in the critical
path:

* integration-token lookup
* skip rules (no provider, no token, unsupported provider)
* per-repo status aggregation
* snapshot upload + version stamping
* downstream :func:`store.snapshots.load_graph` sees the merged graph
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from evariste.api.errors import install_error_handlers
from evariste.api.routers import make_user_router
from evariste.repositories import Store
from evariste.services.scanning import _CLONE_URL_BUILDERS, rescan_project

# --------------------------------------------------------------------------- #
# Fixtures                                                                    #
# --------------------------------------------------------------------------- #


@pytest.fixture
def store(tmp_path: Path) -> Store:
    """Fresh SQLite-backed store (same shape as ``test_projects_api``
    uses). Migrations run on first open."""
    return Store(db_path=tmp_path / "rescan.db")


@pytest.fixture
def tenant_project(store: Store):
    """Register a tenant, create a project with one GitHub-provider
    repo attached, and upsert an integration row with a fake token.
    Returns ``(tenant_id, project_id, repo_id)``."""
    tenant, _raw = store.tenants.create(
        email="rescan@example.com", display_name="t",
    )
    tenant_id = tenant.id
    project = store.projects.create(
        tenant_id=tenant_id,
        name="demo",
        description="rescan smoke",
    )
    repo = store.repos.create(
        tenant_id=tenant_id,
        name="example/demo",
        provider="github",
        provider_repo_id="99",
        default_branch="main",
    )
    store.repos.attach(
        tenant_id=tenant_id, project_id=project.id, repo_id=repo.id,
    )
    store.integrations.upsert(
        tenant_id=tenant_id,
        provider="github",
        access_token="ghp_faketoken",
        user_login="example",
    )
    return tenant_id, project.id, repo.id


def _write_fake_repo(dest: Path) -> None:
    """Drop a tiny two-module Python tree into ``dest`` so
    :func:`static.scan` has real content to parse. Deterministic
    (same graph every run) and language-neutral — only
    tree-sitter-python is needed at import time, which pytest
    already asserts via ``importorskip`` elsewhere."""
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "pkg").mkdir()
    (dest / "pkg" / "__init__.py").write_text("")
    (dest / "pkg" / "a.py").write_text(textwrap.dedent("""
        def hello():
            return world()

        def world():
            return 1
    """).lstrip("\n"))


# --------------------------------------------------------------------------- #
# Pure-function tests                                                         #
# --------------------------------------------------------------------------- #


def test_clone_url_builders_embed_token_per_provider() -> None:
    gh = _CLONE_URL_BUILDERS["github"]("foo/bar", "TOKEN")
    assert gh == "https://x-access-token:TOKEN@github.com/foo/bar.git"


def test_rescan_project_happy_path(
    monkeypatch: pytest.MonkeyPatch,
    store: Store,
    tenant_project,
) -> None:
    """End-to-end: fake clone drops a tiny Python repo into the
    temp dir, static.scan picks it up, and the merged graph lands
    in the tenant snapshot store with a non-null version."""
    tenant_id, project_id, _ = tenant_project

    def _fake_clone(url: str, dest: Path, *, timeout_s: int) -> None:
        # The real function uses ``subprocess.run`` but we only
        # need the directory to end up populated. Verifies the
        # URL got through the builder (secret in place).
        assert url.startswith("https://x-access-token:")
        _write_fake_repo(dest)

    monkeypatch.setattr(
        "evariste.services.scanning._git_shallow_clone", _fake_clone,
    )

    result = rescan_project(
        tenant_id=tenant_id, project_id=project_id, store=store,
    )
    assert result.snapshot_version is not None
    assert result.nodes > 0
    assert len(result.per_repo) == 1
    status = result.per_repo[0]
    assert status.status == "ok"
    assert status.repo_name == "example/demo"
    assert status.nodes_added > 0

    # Downstream: ``load_graph`` sees the stored payload.
    graph = store.snapshots.load_graph(tenant_id, result.snapshot_version)
    assert graph is not None
    assert len(graph.nodes) == result.nodes


def test_rescan_skips_repo_without_provider(
    monkeypatch: pytest.MonkeyPatch,
    store: Store, tenant_project,
) -> None:
    """A legacy repo (``provider=None``) should be reported as
    ``skipped`` with a human-readable reason — not an error.

    We stub out the clone for the GitHub repo from the fixture
    (so this test doesn't depend on network) and assert on the
    PROVIDER-LESS repo's row specifically.
    """
    tenant_id, project_id, _ = tenant_project
    legacy = store.repos.create(
        tenant_id=tenant_id, name="hand-registered",
        provider=None, default_branch="main",
    )
    store.repos.attach(
        tenant_id=tenant_id, project_id=project_id, repo_id=legacy.id,
    )

    def _fake_clone(url: str, dest: Path, *, timeout_s: int) -> None:
        _write_fake_repo(dest)

    monkeypatch.setattr(
        "evariste.services.scanning._git_shallow_clone", _fake_clone,
    )

    result = rescan_project(
        tenant_id=tenant_id, project_id=project_id, store=store,
    )
    skipped = [r for r in result.per_repo if r.repo_id == legacy.id]
    assert len(skipped) == 1
    assert skipped[0].status == "skipped"
    assert "no provider" in skipped[0].message


def test_rescan_marks_error_when_clone_fails(
    monkeypatch: pytest.MonkeyPatch,
    store: Store,
    tenant_project,
) -> None:
    """A clone subprocess failure should become a per-repo ``error``
    row, not a 500 — one bad repo must not block the project."""
    import subprocess

    def _fail_clone(url: str, dest: Path, *, timeout_s: int) -> None:
        raise subprocess.CalledProcessError(
            128, ["git"], output=b"", stderr=b"fatal: nope",
        )

    monkeypatch.setattr(
        "evariste.services.scanning._git_shallow_clone", _fail_clone,
    )
    tenant_id, project_id, _ = tenant_project
    result = rescan_project(
        tenant_id=tenant_id, project_id=project_id, store=store,
    )
    # ``snapshot_version=None`` → no graph was produced.
    assert result.snapshot_version is None
    assert result.per_repo[0].status == "error"
    assert "git clone failed" in result.per_repo[0].message


# --------------------------------------------------------------------------- #
# HTTP wiring                                                                 #
# --------------------------------------------------------------------------- #


def test_rescan_http_endpoint_returns_per_repo_rows(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One end-to-end HTTP smoke: register a tenant, create a
    project with a provider-less repo, hit ``/rescan``, confirm
    the per-repo status row surfaces."""
    monkeypatch.setenv("EVARISTE_PUBLIC_SIGNUP", "1")
    store = Store(db_path=tmp_path / "http.db")
    app = FastAPI()
    app.state.store = store
    app.include_router(make_user_router())
    install_error_handlers(app)
    client = TestClient(app)

    reg = client.post(
        "/user/register", json={"email": "a@b.c", "display_name": "A"},
    )
    assert reg.status_code == 200
    api_key = reg.json()["api_key"]
    tenant_id = reg.json()["tenant_id"]

    # Create project + attach a provider-less repo (which the
    # rescan logic should report as skipped).
    pr = client.post(
        "/user/projects",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"name": "P"},
    )
    assert pr.status_code == 201
    pid = pr.json()["id"]

    repo = store.repos.create(
        tenant_id=tenant_id, name="local-only",
        provider=None, default_branch="main",
    )
    store.repos.attach(
        tenant_id=tenant_id, project_id=pid, repo_id=repo.id,
    )

    r = client.post(
        f"/user/projects/{pid}/rescan",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["snapshot_version"] is None  # nothing scanned
    assert len(body["per_repo"]) == 1
    assert body["per_repo"][0]["status"] == "skipped"


# --------------------------------------------------------------------------- #
# Incremental snapshots + progress callback                                   #
# --------------------------------------------------------------------------- #


def test_rescan_calls_on_progress_once_per_repo(
    monkeypatch: pytest.MonkeyPatch,
    store: Store,
    tenant_project,
) -> None:
    """``on_progress`` fires once per repo in iteration order with
    the fully-populated status row (including ``snapshot_version``
    on successful incremental writes)."""
    tenant_id, project_id, _ = tenant_project

    def _fake_clone(url: str, dest: Path, *, timeout_s: int) -> None:
        _write_fake_repo(dest)

    monkeypatch.setattr(
        "evariste.services.scanning._git_shallow_clone", _fake_clone,
    )

    seen: list = []
    result = rescan_project(
        tenant_id=tenant_id, project_id=project_id, store=store,
        on_progress=lambda s: seen.append(
            (s.repo_name, s.status, s.snapshot_version),
        ),
    )
    assert len(seen) == 1
    name, status, version = seen[0]
    assert name == "example/demo"
    assert status == "ok"
    # Incremental snapshot wrote during the loop — version
    # matches the final result.
    assert version == result.snapshot_version
    assert version is not None


def test_rescan_progress_callback_exceptions_are_swallowed(
    monkeypatch: pytest.MonkeyPatch,
    store: Store,
    tenant_project,
) -> None:
    """A buggy ``on_progress`` must NOT abort the scan.  The
    snapshot still lands; the exception is logged and absorbed."""
    tenant_id, project_id, _ = tenant_project

    monkeypatch.setattr(
        "evariste.services.scanning._git_shallow_clone",
        lambda url, dest, *, timeout_s: _write_fake_repo(dest),
    )

    def _buggy(status) -> None:
        raise RuntimeError("boom")

    result = rescan_project(
        tenant_id=tenant_id, project_id=project_id, store=store,
        on_progress=_buggy,
    )
    assert result.snapshot_version is not None
    assert result.per_repo[0].status == "ok"


def test_rescan_incremental_writes_snapshot_per_successful_repo(
    monkeypatch: pytest.MonkeyPatch,
    store: Store,
    tenant_project,
) -> None:
    """With two repos attached and both succeeding, the loop must
    write TWO snapshots (one after each merge) — the second strictly
    containing the first.  Verifies "each step of scan is useful":
    even if the second repo had crashed, the first would still be
    queryable as the latest snapshot."""
    tenant_id, project_id, _ = tenant_project

    # Attach a second repo + integration already covers github.
    second = store.repos.create(
        tenant_id=tenant_id, name="example/other",
        provider="github", provider_repo_id="100",
        default_branch="main",
    )
    store.repos.attach(
        tenant_id=tenant_id, project_id=project_id, repo_id=second.id,
    )

    # Count snapshot writes by patching put_snapshot.
    original_put = store.snapshots.put
    writes: list = []

    def _counting_put(tenant, version, payload, **kw):
        meta = original_put(tenant, version, payload, **kw)
        writes.append((version, meta.nodes))
        return meta
    monkeypatch.setattr(store.snapshots, "put", _counting_put)

    # Fake-clone each into distinct content so the two snapshots
    # have different hashes (and different node counts).
    counter = {"n": 0}

    def _fake_clone(url: str, dest: Path, *, timeout_s: int) -> None:
        counter["n"] += 1
        _write_fake_repo(dest)
        # Give the second repo a distinct file so node ids differ.
        (dest / "pkg" / f"extra_{counter['n']}.py").write_text(
            f"def unique_{counter['n']}():\n    return {counter['n']}\n",
        )

    monkeypatch.setattr(
        "evariste.services.scanning._git_shallow_clone", _fake_clone,
    )

    result = rescan_project(
        tenant_id=tenant_id, project_id=project_id, store=store,
    )
    # TWO snapshot writes — one per successful repo.
    assert len(writes) == 2
    v1_nodes, v2_nodes = writes[0][1], writes[1][1]
    # Second is strictly a superset (composite accumulates).
    assert v2_nodes > v1_nodes
    assert result.snapshot_version == writes[-1][0]


def test_rescan_mid_failure_leaves_partial_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    store: Store,
    tenant_project,
) -> None:
    """Two repos; the SECOND fails to clone.  The first repo's
    incremental snapshot must still be queryable as the latest —
    this is the whole point of writing after each successful merge.
    """
    import subprocess
    tenant_id, project_id, _ = tenant_project

    second = store.repos.create(
        tenant_id=tenant_id, name="example/broken",
        provider="github", provider_repo_id="101",
        default_branch="main",
    )
    store.repos.attach(
        tenant_id=tenant_id, project_id=project_id, repo_id=second.id,
    )

    counter = {"n": 0}

    def _flaky_clone(url: str, dest: Path, *, timeout_s: int) -> None:
        counter["n"] += 1
        if counter["n"] == 1:
            _write_fake_repo(dest)
            return
        raise subprocess.CalledProcessError(
            128, ["git"], output=b"", stderr=b"fatal: broken",
        )

    monkeypatch.setattr(
        "evariste.services.scanning._git_shallow_clone", _flaky_clone,
    )

    result = rescan_project(
        tenant_id=tenant_id, project_id=project_id, store=store,
    )
    # Order of iteration is up to list_project_repos (alphabetical
    # today, could change) — assert on the shape, not the pairing.
    statuses = sorted(r.status for r in result.per_repo)
    assert statuses == ["error", "ok"], f"unexpected statuses: {statuses}"
    # The one successful repo's incremental snapshot survives
    # regardless of iteration order.
    assert result.snapshot_version is not None
    graph = store.snapshots.load_graph(tenant_id, result.snapshot_version)
    assert graph is not None
    assert len(graph.nodes) > 0


def test_rescan_incremental_disabled_writes_once(
    monkeypatch: pytest.MonkeyPatch,
    store: Store,
    tenant_project,
) -> None:
    """``incremental_snapshots=False`` falls back to the one-write
    end-of-loop semantics — useful for callers that find per-repo
    write amplification unacceptable."""
    tenant_id, project_id, _ = tenant_project

    second = store.repos.create(
        tenant_id=tenant_id, name="example/other",
        provider="github", provider_repo_id="102",
        default_branch="main",
    )
    store.repos.attach(
        tenant_id=tenant_id, project_id=project_id, repo_id=second.id,
    )

    original_put = store.snapshots.put
    writes: list = []

    def _counting_put(tenant, version, payload, **kw):
        meta = original_put(tenant, version, payload, **kw)
        writes.append(version)
        return meta
    monkeypatch.setattr(store.snapshots, "put", _counting_put)

    monkeypatch.setattr(
        "evariste.services.scanning._git_shallow_clone",
        lambda url, dest, *, timeout_s: _write_fake_repo(dest),
    )

    result = rescan_project(
        tenant_id=tenant_id, project_id=project_id, store=store,
        incremental_snapshots=False,
    )
    # One atomic write only.
    assert len(writes) == 1
    assert result.snapshot_version == writes[0]
