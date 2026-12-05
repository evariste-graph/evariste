"""Server-side repo cloning + static scanning."""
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


# Clone URL builders — one per provider


def _github_clone_url(full_name: str, token: str) -> str:
    """GitHub recipe: ``https://x-access-token:<token>@github.com/<owner>/<repo>.git``."""
    return f"https://x-access-token:{token}@github.com/{full_name}.git"


_CLONE_URL_BUILDERS = {
    "github": _github_clone_url,
}


# Result type


@dataclass
class RescanResult:
    """Return shape for :func:`rescan_project`."""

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
    # Populated when an incremental snapshot was written AFTER this repo's successful merge.
    snapshot_version: Optional[str] = None


# Progress callback shape: ``callable(RescanRepoStatus) -> None``.
ProgressCallback = Callable[["RescanRepoStatus"], None]


# Main entry point


def rescan_project(
    *,
    tenant_id: str,
    project_id: str,
    store: Store,
    timeout_s: int = 60,
    on_progress: Optional[ProgressCallback] = None,
    incremental_snapshots: bool = True,
) -> RescanResult:
    """Clone + scan every repo attached to ``project_id`` and merge the result into the tenant's latest graph snapshot."""
    repos = store.repos.list_for_project(tenant_id, project_id)
    if not repos:
        return RescanResult(
            snapshot_version=None, nodes=0, edges=0, per_repo=[],
        )

    # ``provider → Integration``.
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

        # Incremental snapshot: write immediately after a successful merge so the DB reflects "first N repos landed".
        if status.status == "ok" and incremental_snapshots:
            try:
                latest_meta = _snapshot_composite(
                    composite, store, tenant_id, project_stream(project_id),
                )
                status.snapshot_version = latest_meta.version
                _mark_repos_scanned(store, [status], latest_meta.version)
            except Exception:   # pragma: no cover — defensive
                # Snapshot write failed (disk full, DB offline).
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

    # Batch mode: do the one atomic write now.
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
    """Replace each named repo in ``before`` with a scan of its checkout."""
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
    """Serialize + hash + upload the composite graph as one snapshot."""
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


# Per-repo helpers


def _scan_one_repo(
    *,
    repo: Repo,
    integrations: dict,
    composite: Graph,
    timeout_s: int,
) -> RescanRepoStatus:
    """Clone + scan one repo; merge its nodes into ``composite``."""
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

        # Scan the clone.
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
    """Run ``git clone --depth=1 --no-tags <url> <dest>``."""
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
    """Fold ``local`` into ``composite`` using the public ``add_*`` APIs so dedupe + edge keying stays consistent with the."""
    from evariste.scanner.engine import link_frontend_to_backend

    for n in local.nodes.values():
        composite.add_node(n)
    for e in local.edges:
        composite.add_edge(e)
    composite.sources.update(local.sources)
    # Each repo was scanned alone, so a frontend's fetches had no backend routes to match.
    link_frontend_to_backend(composite)


def _hash_payload(payload: dict) -> str:
    """Compute the ``sha256`` of a canonicalised JSON payload."""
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
    """Stamp ``last_scanned_at`` / ``last_scan_version`` on repos that successfully contributed to this snapshot."""
    now = int(time.time())
    for s in per_repo:
        if s.status != "ok":
            continue
        try:
            store.repos.mark_scanned(s.repo_id, version=version)
        except Exception:
            # Non-fatal — the snapshot itself is already stored.
            log.exception("mark_repo_scanned failed for %s", s.repo_id)
            _ = now  # keep ``now`` live in case of future UI needs


# Secret redaction


def _redact(text: str, token: str) -> str:
    """Replace any occurrence of ``token`` in ``text`` with ``***redacted***``."""
    if not token:
        return text
    # ``re.escape`` so a token containing regex metacharacters
    # (very rare but defensible) doesn't become a pattern.
    return re.sub(re.escape(token), "***redacted***", text)
