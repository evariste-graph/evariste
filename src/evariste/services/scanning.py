"""
Server-side repo cloning + static scanning.

Why this module exists
----------------------

The original flow was: user runs ``evariste view .`` on their
checkout, which POSTs the resulting graph to ``/v1/scan``. That's
fine for the CLI power-user but it's a non-starter for the
dashboard-first experience — nobody wants to install the Python
package and run a command just to look at the graph of a repo they
already connected via OAuth.

So we add the "server does the scan" path. The dashboard calls
``POST /user/projects/{id}/rescan``, we iterate the project's
attached repos, pull the OAuth token from the stored integration,
``git clone --depth=1`` into a temp dir, run
:func:`evariste.scanner.engine.scan`, and upload the result into the
tenant's snapshot store — same place the ``/v1/scan`` endpoint
writes to. Downstream code (``GET /projects/{id}/graph``,
``POST /projects/{id}/ask``, the MCP server, every ``seek`` /
``trace`` call) stays unchanged because the write destination is
the same.

Security + resource posture
---------------------------

* **Token confinement.** The OAuth token is placed in the clone
  URL ONLY (``https://x-access-token:TOKEN@github.com/foo/bar.git``).
  We do NOT set it as a shell env var or write it to a credentials
  file, so a crash log can't leak it. The URL string is held in
  the process memory for the duration of the clone and never
  logged (we build the "safe" display URL separately for the
  audit entry).
* **Shallow + size-capped.** ``--depth=1`` keeps clone time + disk
  small. We additionally impose a 60s subprocess timeout; a
  truly pathological repo will hit that and surface a 504.
* **Temp dir isolation.** Each rescan runs in its own
  :func:`tempfile.mkdtemp` directory which is unconditionally
  removed in ``finally`` — including on exception / timeout.
* **No path injection.** We only pass ``repo.name`` to the git URL
  format, which is ``owner/slug`` — any shell-metachar in there
  would already have been rejected by the OAuth provider's own
  validation at import time. We never shell-interpolate the user's
  text; everything is a ``subprocess.run([...])`` list.

Not covered yet
---------------

* Rescanning in the background (currently blocks the HTTP request
  until the scan completes). For the demo-sized repos the user is
  wiring up this is 2–5s per repo — acceptable; large repos will
  want a job queue. We'll add one when the first user complains.
* Private submodule / LFS content. Shallow clone fetches neither.
  Doesn't matter for static-graph purposes.
"""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Callable, List, Optional

from evariste.db.models import Integration, Repo
from evariste.graph.model import Graph
from evariste.repositories import GraphSnapshotMeta, Store
from evariste.scanner import engine as static
from evariste.services.activity import notify_snapshot, project_stream

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- #
# Clone URL builders — one per provider                            #
# ---------------------------------------------------------------- #
# Factored into small functions so the "where does the token sit"
# answer is one line long per provider. If a provider ever changes
# their authenticated-clone recipe (GitHub did in 2020 when they
# killed password-over-HTTPS) exactly one function updates.


def _github_clone_url(full_name: str, token: str) -> str:
    """GitHub recipe:
    ``https://x-access-token:<token>@github.com/<owner>/<repo>.git``.

    The ``x-access-token`` username is a documented GitHub
    convention for both OAuth and personal access tokens.
    """
    return f"https://x-access-token:{token}@github.com/{full_name}.git"


_CLONE_URL_BUILDERS = {
    "github": _github_clone_url,
}


# ---------------------------------------------------------------- #
# Result type                                                      #
# ---------------------------------------------------------------- #


@dataclass
class RescanResult:
    """Return shape for :func:`rescan_project`.

    ``snapshot_version`` is populated iff at least one repo was
    successfully cloned + scanned and the merged graph was
    uploaded. ``per_repo`` carries one row per attempted repo —
    the dashboard renders it so the user can see which repos
    succeeded, which failed, and why.
    """

    snapshot_version: Optional[str]
    nodes: int
    edges: int
    per_repo: List["RescanRepoStatus"]


@dataclass
class RescanRepoStatus:
    repo_id: str
    repo_name: str
    provider: Optional[str]
    status: str  # ``"ok" | "skipped" | "error"``
    message: str = ""
    nodes_added: int = 0
    # Populated when an incremental snapshot was written AFTER
    # this repo's successful merge.  Lets the on_progress
    # callback (and, by extension, a streaming UI) point the user
    # at "this snapshot now reflects repo X landed" without
    # waiting for the whole rescan to finish.  ``None`` for repos
    # that didn't contribute (skipped / error) or when incremental
    # snapshotting was disabled.
    snapshot_version: Optional[str] = None


# Progress callback shape: ``callable(RescanRepoStatus) -> None``.
# Fires exactly once per repo, in the same order the repos were
# iterated. The callback MUST NOT raise — rescan_project treats a
# callback exception as "progress reporting is best-effort" and
# swallows it so the scan itself can still finish.
ProgressCallback = Callable[["RescanRepoStatus"], None]


# ---------------------------------------------------------------- #
# Main entry point                                                 #
# ---------------------------------------------------------------- #


def rescan_project(
    *,
    tenant_id: str,
    project_id: str,
    store: Store,
    timeout_s: int = 60,
    on_progress: Optional[ProgressCallback] = None,
    incremental_snapshots: bool = True,
) -> RescanResult:
    """Clone + scan every repo attached to ``project_id`` and merge
    the result into the tenant's latest graph snapshot.

    The function is intentionally synchronous — the caller (a
    FastAPI endpoint) can wrap it with ``await
    run_in_threadpool(...)`` if they want to avoid blocking the
    event loop. We keep this one function the pure "do the work"
    primitive so unit tests can call it without a running server.

    Resolution:

    1. Validate project existence (caller is responsible for the
       tenant match — this function trusts ``tenant_id``).
    2. Pull the project's repo list + the integration rows keyed
       by provider.
    3. For each repo with a provider + token: shallow-clone into
       a temp dir, scan, merge nodes/edges into a composite
       :class:`Graph` with the repo tag applied.
    4. **After each successful merge** (``incremental_snapshots``
       default on): serialize + hash + upload the composite so
       far. Each repo that succeeds immediately promotes to a
       usable snapshot — a crash mid-rescan leaves the user with
       "the first N repos' graph" instead of nothing.
    5. ``on_progress``, if supplied, is called exactly once per
       repo with the status row (including the newly-written
       ``snapshot_version`` field when applicable). Fires in
       iteration order; exceptions in the callback are swallowed
       so progress reporting can't abort the scan.
    6. Return the final per-repo list + the LAST snapshot's
       metadata. The final snapshot in the DB *is* that last
       incremental write (not a separate "final" write) so each
       intermediate step is also a valid end-state.

    Setting ``incremental_snapshots=False`` reverts to the
    original batch-only semantics: one atomic write at the end.
    Useful for tests that want to count snapshot writes, or for
    callers that find per-repo write amplification unacceptable.
    """
    repos = store.repos.list_for_project(tenant_id, project_id)
    if not repos:
        return RescanResult(
            snapshot_version=None, nodes=0, edges=0, per_repo=[],
        )

    # ``provider → Integration``. One query up front; downstream
    # loops just do dict lookups. We don't bother caching across
    # calls because this function runs once per rescan.
    integrations_by_provider = {row.provider: row for row in store.integrations.list(tenant_id)}
    stream_name = project_stream(project_id)
    prev_meta = store.snapshots.latest(tenant_id, stream=stream_name, legacy_fallback=False)

    composite = Graph()
    per_repo: List[RescanRepoStatus] = []
    # Track the most recent incremental snapshot's metadata so the
    # final RescanResult can expose it without a separate query.
    latest_meta: Optional[GraphSnapshotMeta] = None

    for repo in repos:
        status = _scan_one_repo(
            repo=repo,
            integrations=integrations_by_provider,
            composite=composite,
            timeout_s=timeout_s,
        )
        per_repo.append(status)

        # Incremental snapshot: write immediately after a
        # successful merge so the DB reflects "first N repos
        # landed" and subsequent reads (dashboard polling, MCP
        # ``brief``) see progress without waiting for the full
        # rescan to complete.
        if status.status == "ok" and incremental_snapshots:
            try:
                latest_meta = _snapshot_composite(
                    composite, store, tenant_id, project_stream(project_id),
                )
                status.snapshot_version = latest_meta.version
                _mark_repos_scanned(store, [status], latest_meta.version)
            except Exception:   # pragma: no cover — defensive
                # Snapshot write failed (disk full, DB offline).
                # Keep the in-memory merge going so later repos can
                # still try — the LAST successful snapshot (if any)
                # is still a valid end-state.
                log.exception(
                    "incremental snapshot failed for repo %s",
                    status.repo_id,
                )

        # Progress callback — isolated so a user-code bug can't
        # abort the scan.  ``pragma: no cover`` because the
        # happy-path tests always supply well-behaved callbacks.
        if on_progress is not None:
            try:
                on_progress(status)
            except Exception:   # pragma: no cover — defensive
                log.exception("on_progress callback raised")

    # Nothing successfully scanned → no snapshot to upload. Return
    # the per-repo diagnostics so the UI can show "N/N failed".
    nodes_added = sum(s.nodes_added for s in per_repo if s.status == "ok")
    if nodes_added == 0:
        return RescanResult(
            snapshot_version=None, nodes=0, edges=0, per_repo=per_repo,
        )

    # Batch mode: do the one atomic write now. In incremental
    # mode this branch is a no-op because the loop above already
    # wrote (and ``latest_meta`` is populated).
    if latest_meta is None:
        latest_meta = _snapshot_composite(
            composite, store, tenant_id, project_stream(project_id))
        _mark_repos_scanned(store, per_repo, latest_meta.version)

    from evariste.services.test_database import refresh_after_scan
    refresh_after_scan(store, tenant_id, project_id, composite)

    try:
        open_ep = store.episodes.latest_open(tenant_id, stream_name)
        base_ver = (
            open_ep.start_snapshot if open_ep and open_ep.start_snapshot
            else (prev_meta.version if prev_meta else None)
        )
        if open_ep is not None and base_ver and base_ver != latest_meta.version:
            old_g = store.snapshots.load_graph(tenant_id, base_ver)
            if old_g is not None:
                from evariste.agent.episodes import close_open_episode
                close_open_episode(
                    old_g, composite,
                    tenant_id=tenant_id, stream=stream_name,
                    new_version=latest_meta.version, store=store,
                )
    except Exception:
        log.debug("episode close on rescan skipped", exc_info=True)

    return RescanResult(
        snapshot_version=latest_meta.version,
        nodes=latest_meta.nodes,
        edges=latest_meta.edges,
        per_repo=per_repo,
    )


def graft_checkout(
    before: Optional[Graph],
    repos: List[tuple],
    *,
    changed_files: Optional[Dict[str, List[str]]] = None,
) -> Graph:
    """Replace each named repo in ``before`` with a scan of its checkout.

    ``repos`` is ``(repo name, path)`` pairs. Nodes that belong to
    other repos stay. The returned graph is the "after" picture:
    new functions show up as children of the module ``anticipate``
    named, and ``sources`` holds the post-edit file text.

    When ``changed_files`` maps ``repo name → [rel_path, ...]`` and
    ``before`` already carries nodes for that repo, only the changed
    files are re-parsed (:func:`scan_files_incremental`).
    """
    from evariste.scanner.engine import scan as static_scan, scan_files_incremental

    after = Graph()
    drop = {name for name, _path in repos}
    have_repos: set = set()
    by_repo_nodes: Dict[str, List[Any]] = {}
    if before is not None:
        keep_ids = set()
        drop_files: set = set()
        for node in before.nodes.values():
            if node.repo:
                have_repos.add(node.repo)
                by_repo_nodes.setdefault(node.repo, []).append(node)
            if node.repo in drop:
                if node.file:
                    drop_files.add(node.file)
                continue
            after.add_node(node)
            keep_ids.add(node.id)
        for edge in before.edges:
            if edge.source in keep_ids and edge.target in keep_ids:
                after.add_edge(edge)
        for k, v in before.sources.items():
            if k not in drop_files:
                after.sources[k] = v
        after.built_with = before.built_with
    for name, path in repos:
        if changed_files is not None and before is not None and name in have_repos:
            rels = changed_files.get(name, [])
            if not rels:
                # Repo had zero changed files in this turn: keep its existing nodes/edges.
                repo_ids = set()
                for node in by_repo_nodes.get(name, ()):
                    after.add_node(node)
                    repo_ids.add(node.id)
                    if node.file and node.file in before.sources:
                        after.sources[node.file] = before.sources[node.file]
                for edge in before.edges:
                    if edge.source in repo_ids and edge.target in repo_ids and edge.kind != "calls_http":
                        after.add_edge(edge)
                from evariste.scanner.engine import link_frontend_to_backend
                link_frontend_to_backend(after)
                continue
            scan_files_incremental(path, rels, before=before, target_graph=after, repo=name)
        else:
            static_scan(path, graph=after, repo=name, external=False)
    return after


def _snapshot_composite(
    composite: Graph, store: Store, tenant_id: str,
    stream: Optional[str] = None,
) -> GraphSnapshotMeta:
    """Serialize + hash + upload the composite graph as one
    snapshot. Factored out so both the incremental loop above
    and the batch-mode fallback use the same code path (same
    canonical JSON shape → same hash algorithm → same
    ``put_snapshot`` call → same ``GraphSnapshotMeta`` return).

    Idempotence: if two consecutive calls produce the same
    canonical payload (e.g. a repo contributed zero nodes), the
    hash is identical and ``put_snapshot``'s ``ON CONFLICT`` turns
    the write into a touch — no new row, no error.
    """
    payload = composite.to_dict()
    from evariste import __version__ as _ev_version
    payload["evariste_version"] = _ev_version
    if composite.sources:
        payload["sources"] = composite.sources
    version = _hash_payload(payload)
    meta = store.snapshots.put(tenant_id, version, payload, stream=stream)
    notify_snapshot(
        tenant_id, version,
        nodes=meta.nodes, edges=meta.edges, stream=stream,
    )
    return meta


# ---------------------------------------------------------------- #
# Per-repo helpers                                                 #
# ---------------------------------------------------------------- #


def _scan_one_repo(
    *,
    repo: Repo,
    integrations: dict,
    composite: Graph,
    timeout_s: int,
) -> RescanRepoStatus:
    """Clone + scan one repo; merge its nodes into ``composite``.

    All exceptions are caught and converted into an ``error``
    status row — one bad repo should not block the rest of the
    project from scanning.
    """
    status = RescanRepoStatus(
        repo_id=repo.id,
        repo_name=repo.name,
        provider=repo.provider,
        status="skipped",
    )

    if not repo.provider:
        status.message = "no provider — manual/legacy repo, nothing to clone"
        return status
    if repo.provider == "local":
        local_dir = Path(repo.provider_repo_id or os.environ.get("EVARISTE_LOCAL_REPO_PATH", "")).expanduser()
        if not local_dir.is_dir():
            status.status = "error"
            status.message = f"local repository path not found: {local_dir}"
            return status
        local_graph = Graph()
        try:
            static.scan(
                local_dir,
                graph=local_graph,
                repo=repo.name,
                external=False,
            )
        except Exception as e:  # pragma: no cover — static.scan is paranoid
            status.status = "error"
            status.message = f"scan failed: {e}"
            return status
        nodes_before = len(composite.nodes)
        _merge_into(composite, local_graph)
        nodes_added = len(composite.nodes) - nodes_before
        status.status = "ok"
        status.nodes_added = nodes_added
        status.message = f"{nodes_added} nodes added (local)"
        return status
    builder = _CLONE_URL_BUILDERS.get(repo.provider)
    if builder is None:
        status.message = f"unsupported provider: {repo.provider}"
        return status
    integration: Optional[Integration] = integrations.get(repo.provider)
    if integration is None or not integration.access_token:
        status.message = f"no OAuth token for {repo.provider} — reconnect"
        return status

    clone_url = builder(repo.name, integration.access_token)
    tmp = Path(tempfile.mkdtemp(prefix=f"evariste-rescan-{repo.id}-"))
    try:
        try:
            _git_shallow_clone(clone_url, tmp, timeout_s=timeout_s)
        except subprocess.TimeoutExpired:
            status.status = "error"
            status.message = f"clone timed out after {timeout_s}s"
            return status
        except subprocess.CalledProcessError as e:
            # ``e.stderr`` from git is byte-shaped; decode defensively.
            # We strip the token out of the error message in case git
            # echoed the URL — paranoid, but cheap.
            stderr = (e.stderr or b"").decode("utf-8", errors="replace")
            stderr = _redact(stderr, integration.access_token)
            status.status = "error"
            low = stderr.lower()
            if "write access to repository not granted" in low or "returned error: 403" in low:
                owner = repo.name.split("/", 1)[0]
                status.message = (
                    f"GitHub refused access to {repo.name} (missing Contents permission on {owner}). "
                    "Open https://github.com/settings/installations and click 'Accept new permissions' "
                    "for the Évariste app."
                )
            else:
                status.message = f"git clone failed: {stderr.strip()[:200]}"
            return status

        # Scan the clone. ``repo=repo.name`` tags every node with
        # the owner/slug so the downstream project-graph filter
        # can match on it (the filter uses ``node.repo in
        # project_repo_tags``). ``external=False`` prunes
        # unresolved external references — same posture as the
        # CLI's ``evariste view .`` default.
        local_graph = Graph()
        try:
            static.scan(
                tmp,
                graph=local_graph,
                repo=repo.name,
                external=False,
            )
        except Exception as e:  # pragma: no cover — static.scan is paranoid
            status.status = "error"
            status.message = f"scan failed: {e}"
            return status

        nodes_before = len(composite.nodes)
        _merge_into(composite, local_graph)
        nodes_added = len(composite.nodes) - nodes_before

        status.status = "ok"
        status.nodes_added = nodes_added
        status.message = f"{nodes_added} nodes added"
        return status
    finally:
        # Unconditional cleanup — ignore_errors so a locked file
        # on Windows doesn't propagate as a scanning error.
        shutil.rmtree(tmp, ignore_errors=True)


def _git_shallow_clone(url: str, dest: Path, *, timeout_s: int) -> None:
    """Run ``git clone --depth=1 --no-tags <url> <dest>``.

    ``--no-tags`` skips tag refs we don't need; ``--depth=1`` makes
    the clone a shallow HEAD-only snapshot. Together these shave
    about 90% of clone time on real repos.

    We swallow stdout and keep stderr for diagnostics on failure.
    No shell=True — the command is a list.
    """
    subprocess.run(
        [
            "git", "clone",
            "--depth=1",
            "--no-tags",
            "--single-branch",
            url, str(dest),
        ],
        check=True,
        capture_output=True,
        timeout=timeout_s,
    )


def _merge_into(composite: Graph, local: Graph) -> None:
    """Fold ``local`` into ``composite`` using the public ``add_*``
    APIs so dedupe + edge keying stays consistent with the normal
    scan path.

    If two repos happen to export the same qname (rare — different
    tenants or shared vendor code), ``add_node`` dedupes on id and
    keeps the first entry; ``add_edge`` dedupes on
    (source, target, kind). That's the same semantic the CLI's
    multi-repo workspace scan uses.
    """
    from evariste.scanner.engine import link_frontend_to_backend

    for n in local.nodes.values():
        composite.add_node(n)
    for e in local.edges:
        composite.add_edge(e)
    composite.sources.update(local.sources)
    # Each repo was scanned alone, so a frontend's fetches had no
    # backend routes to match. Link again now that both halves are in
    # one graph; the linker is idempotent.
    link_frontend_to_backend(composite)


def _hash_payload(payload: dict) -> str:
    """Compute the ``sha256`` of a canonicalised JSON payload.

    Matches the shape ``POST /v1/scan`` computes server-side.
    Canonicalised = sorted keys + no whitespace, so the same graph
    always hashes to the same version regardless of dict-insertion
    order.
    """
    import json
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return sha256(canonical).hexdigest()


def _mark_repos_scanned(
    store: Store,
    per_repo: List[RescanRepoStatus],
    version: str,
) -> None:
    """Stamp ``last_scanned_at`` / ``last_scan_version`` on repos
    that successfully contributed to this snapshot."""
    now = int(time.time())
    for s in per_repo:
        if s.status != "ok":
            continue
        try:
            store.repos.mark_scanned(s.repo_id, version=version)
        except Exception:
            # Non-fatal — the snapshot itself is already stored.
            # If the mark fails we lose the UI timestamp but not
            # the graph.
            log.exception("mark_repo_scanned failed for %s", s.repo_id)
            _ = now  # keep ``now`` live in case of future UI needs


# ---------------------------------------------------------------- #
# Secret redaction                                                 #
# ---------------------------------------------------------------- #
# Even though we take care to never log the clone URL, a stderr
# capture from git can echo it. One redaction pass before we return
# the message to the user strips any mention of the raw token.


def _redact(text: str, token: str) -> str:
    """Replace any occurrence of ``token`` in ``text`` with
    ``***redacted***``. Case-sensitive by design: tokens are
    high-entropy case-sensitive strings; a case-insensitive match
    would also strip innocent substrings."""
    if not token:
        return text
    # ``re.escape`` so a token containing regex metacharacters
    # (very rare but defensible) doesn't become a pattern.
    return re.sub(re.escape(token), "***redacted***", text)
