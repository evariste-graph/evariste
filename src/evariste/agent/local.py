"""Customer-side scan + upload helpers for ``evariste-agent``.

This module sits on the *agent* side of the wire (i.e. it runs on the
customer's machine, alongside Cursor / Claude Desktop). It owns:

1. Scanning a local repo into the in-memory call graph.
2. Computing the canonical content hash (``version``) of that graph.
3. Asking the gateway "do you already have this version?" via
   ``HEAD /v1/scan`` — and skipping the upload if so. This is the
   "cheap reconnect" path: a Cursor restart or an MCP re-init does
   *zero* network bytes beyond the ~150-byte HEAD on a quiet repo.
4. Uploading the serialized graph via ``POST /v1/scan`` if the
   gateway's missing it.

We deliberately keep this module **client-only**: no fastapi, no
uvicorn, no pydantic. That keeps the eventual PyInstaller bundle
small (~15 MB instead of ~80 MB) and means the customer-facing
binary doesn't ship the gateway code we'd rather keep server-side.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
# NOTE: urlparse/urlunparse were used only by ``_ws_url_to_http_base``,
# which now lives in :mod:`.config`.  Imports dropped as part of the
# layer-violation cleanup.


# --------------------------------------------------------------------------- #
# URL plumbing                                                                #
# --------------------------------------------------------------------------- #
# Re-exported from :mod:`.config` under the old private name so the
# single internal use-site (line ~154 below) and any out-of-tree
# importers keep working.  The real definition moved to config.py so
# ``auto_trace`` and ``coding_agent`` could stop importing from this
# agent-tier module (that import closed a layer violation flagged by
# the self-scan).
from evariste.core.config import ws_url_to_http_base as _ws_url_to_http_base


# --------------------------------------------------------------------------- #
# Graph serialization                                                         #
# --------------------------------------------------------------------------- #
def upload_sources() -> bool:
    """Whether uploads carry the scanned file text (on unless
    ``EVARISTE_UPLOAD_SOURCE=0``). Without it the hosted ``excerpt``
    has nothing to show and agents fall back to reading files."""
    import os

    return os.environ.get("EVARISTE_UPLOAD_SOURCE", "1").strip().lower() not in {"0", "false", "no", "off"}


def _scan_repo_to_payload(repo_path: str, graph: Any = None) -> Dict[str, Any]:
    """Run the AST analyzer over ``repo_path`` and emit the upload payload.

    We import lazily so a ``--no-upload`` agent run never pays the cost
    of pulling the analyzer module tree (relevant for a PyInstaller
    bundle: ~30 MB of dependent stdlib touched on first import).

    The serialized shape is exactly what the gateway's
    :func:`evariste.graph.digest.canonical_version` hashes — same
    function on both sides, identical bytes either way.
    """
    from evariste.scanner.cache import serialize_graph
    from evariste.scanner.engine import Graph, scan as _scan

    # A fresh Graph per call: the MCP shim rescans in-process, and a
    # shared one would keep functions that were deleted since. A caller
    # that wants the graph afterwards passes its own empty one.
    graph = Graph() if graph is None else graph
    _scan(repo_path, graph=graph)
    return serialize_graph(graph, sources=upload_sources())


def _scan_workspace_to_payload(repos: List[tuple], graph: Any = None) -> Dict[str, Any]:
    """Scan several checkouts into one namespaced graph.

    Each pair is ``(repo_name, path)``. Node ids become
    ``{repo_name}::{qname}`` so two trees that both contain
    ``utils.helper`` do not collide — the product-manager sandbox
    is the first caller, but any multi-root workspace can use this.
    """
    from evariste.scanner.cache import serialize_graph
    from evariste.scanner.engine import Graph, scan as _scan

    graph = Graph() if graph is None else graph
    for name, path in repos:
        _scan(path, graph=graph, repo=str(name))
    return serialize_graph(graph, sources=upload_sources())


def _payload_version(payload: Dict[str, Any]) -> str:
    """Compute the canonical version hash, matching the server's logic.

    Imported from the server package only because that's where the
    canonical implementation lives — the function is ~5 lines of pure
    json+hashlib so importing it doesn't pull in fastapi.
    """
    from evariste.graph.digest import canonical_version

    return canonical_version(payload)


# --------------------------------------------------------------------------- #
# HEAD-then-POST upload                                                       #
# --------------------------------------------------------------------------- #
def scan_and_upload(
    *,
    repo_path: str,
    ws_url: str,
    api_key: str,
    timeout: float = 30.0,
    repos: Optional[Sequence[Tuple[str, str]]] = None,
    stats: Optional[Dict[str, Any]] = None,
    stream: Optional[str] = None,
    graph: Any = None,
    allow_offline: bool = False,
) -> str:
    """Scan ``repo_path``, ensure the gateway has it, return the version.

    ``graph``, when given, is an empty :class:`~evariste.graph.model.Graph`
    the scan fills, so the caller keeps the local graph (with file
    text on disk) after the upload.

    Returns the canonical version hash on success. The caller is
    expected to thread that hash into the WS handshake's ``?version=``
    query so the gateway pins the connection to the snapshot we just
    confirmed.

    Raises on any failure: missing dependency (``httpx``), HTTP error,
    hash mismatch, network timeout. The CLI catches and prints to
    stderr — bridge_stdio_ws never starts in those cases, so the
    editor sees a clean stdio close rather than a half-broken MCP.
    """
    try:
        import httpx
    except ImportError as e:   # pragma: no cover — install hygiene
        raise RuntimeError(
            "agent upload requires the 'httpx' package — "
            "install with: pip install evariste-core[agent]"
        ) from e

    if repos:
        names = ", ".join(n for n, _ in repos)
        print(f"evariste-agent: scanning workspace [{names}] ...",
              file=sys.stderr)
        payload = _scan_workspace_to_payload(list(repos), graph)
    else:
        print(f"evariste-agent: scanning {repo_path} ...", file=sys.stderr)
        payload = _scan_repo_to_payload(repo_path, graph)
    version = _payload_version(payload)
    if stats is not None:
        stats["nodes"] = len(payload.get("nodes", []))
        stats["edges"] = len(payload.get("edges", []))
        stats["uploaded"] = False
    print(
        f"evariste-agent: scan complete: "
        f"{len(payload.get('nodes', []))} nodes, "
        f"{len(payload.get('edges', []))} edges, "
        f"version={version[:12]}…",
        file=sys.stderr,
    )

    base = _ws_url_to_http_base(ws_url)
    head_url = f"{base}/v1/scan?version={version}"
    post_url = f"{base}/v1/scan"
    headers = {"Authorization": f"Bearer {api_key}"}

    # Single HTTPX client — connection-pooled across HEAD + POST
    # (TLS handshake amortized) and explicit close on exit.
    effective_timeout = min(timeout, 12.0) if allow_offline else timeout
    try:
        with httpx.Client(timeout=effective_timeout) as client:
            head = client.head(head_url, headers=headers)

            if head.status_code == 200:
                # Server already has this snapshot — skip upload entirely.
                # This is the hot path for a Cursor restart / MCP re-init
                # on an unchanged repo: ~one TLS round-trip and we're done.
                print("evariste-agent: gateway has snapshot — skipping upload.",
                      file=sys.stderr)
                return version

            if head.status_code == 404:
                # Server doesn't have it — upload now. We send the version
                # both as a header (so the server can verify) and let the
                # server compute its own to cross-check.
                up_headers = dict(headers)
                up_headers["X-Evariste-Version"] = version
                if stream:
                    up_headers["X-Evariste-Stream"] = stream
                up_headers["Content-Type"] = "application/json"

                import gzip

                body_bytes = json.dumps(payload).encode("utf-8")
                packed = gzip.compress(body_bytes, compresslevel=6)
                print(
                    f"evariste-agent: uploading "
                    f"{len(body_bytes) // 1024} KB ({len(packed) // 1024} KB gzipped) ...",
                    file=sys.stderr,
                )
                # Keep offline-capable callers (MCP rescan / watcher) under Cursor's
                # tool timeout; if the server is busy, watch() will finish uploading.
                read_budget = 15.0 if allow_offline else max(90.0, timeout * 3)
                upload_timeout = httpx.Timeout(
                    effective_timeout,
                    read=read_budget,
                    write=max(effective_timeout, len(packed) / 50_000),
                )
                resp = client.post(post_url, content=packed, timeout=upload_timeout,
                                   headers={**up_headers, "Content-Encoding": "gzip"})
                if resp.status_code in (400, 415, 422):
                    # A gateway older than gzip uploads reads the body as JSON.
                    resp = client.post(post_url, content=body_bytes, headers=up_headers,
                                       timeout=httpx.Timeout(timeout, write=max(timeout, len(body_bytes) / 50_000)))
                if resp.status_code in (200, 201):
                    if stats is not None:
                        stats["uploaded"] = True
                    meta = resp.json()
                    # Defensive: if the server hashed something different,
                    # bail loudly. This shouldn't happen because both sides
                    # run identical canonical_version, but a JSON encoding
                    # divergence (e.g. NaN handling) would surface here.
                    if meta.get("version") != version:
                        raise RuntimeError(
                            f"version mismatch: client={version}, "
                            f"server={meta.get('version')}"
                        )
                    return version

                if allow_offline and resp.status_code >= 500:
                    if stats is not None:
                        stats["offline"] = True
                    print(
                        f"evariste-agent: gateway restarting (HTTP {resp.status_code}); "
                        f"serving local graph until upload succeeds.",
                        file=sys.stderr,
                    )
                    return version

                # Any other status is fatal. Print the body so the user
                # can see "subscription_inactive" / "invalid_api_key" /
                # rate-limit messages without having to enable verbose
                # logging.
                raise RuntimeError(
                    f"upload failed: HTTP {resp.status_code}: {resp.text}"
                )

            if head.status_code == 401:
                raise RuntimeError(
                    "invalid API key — check EVARISTE_API_KEY")
            if head.status_code == 402:
                raise RuntimeError(
                    "subscription inactive — visit the dashboard to "
                    "reactivate your account")

            if allow_offline and head.status_code >= 500:
                if stats is not None:
                    stats["offline"] = True
                print(
                    f"evariste-agent: gateway restarting (HTTP {head.status_code}); "
                    f"serving local graph until upload succeeds.",
                    file=sys.stderr,
                )
                return version

            # Unknown status — surface it verbatim. We don't try to be
            # clever about partial responses; the agent's job is to fail
            # fast and let the customer's logs tell the story.
            raise RuntimeError(
                f"HEAD /v1/scan returned unexpected status "
                f"{head.status_code}: {head.text}"
            )
    except httpx.HTTPError as exc:
        if allow_offline:
            if stats is not None:
                stats["offline"] = True
            print(
                f"evariste-agent: gateway unreachable ({exc.__class__.__name__}); "
                f"serving local graph until upload succeeds.",
                file=sys.stderr,
            )
            return version
        raise


# --------------------------------------------------------------------------- #
# Live rescans (MCP ``rescan`` tool + file watcher)                           #
# --------------------------------------------------------------------------- #
def source_fingerprint(paths: Sequence[str]) -> str:
    """Hash of (path, mtime, size) for every file the scanner would read.

    Cheap enough to poll every few seconds: one ``stat`` per source
    file, same skip rules as the scan (no ``node_modules``, ``.venv``…).
    """
    import hashlib
    import os
    from pathlib import Path

    from evariste.scanner.engine import _iter_source_files

    h = hashlib.sha256()
    for root in paths:
        files = sorted(str(f) for f in _iter_source_files(Path(root).resolve()))
        for f in files:
            try:
                st = os.stat(f)
            except OSError:
                continue
            h.update(f"{f}\0{st.st_mtime_ns}\0{st.st_size}\n".encode())
    return h.hexdigest()


def workspace_stream(paths: Sequence[str]) -> str:
    """Stable id of one local workspace: ``local:<hash of its roots>``.

    The gateway keeps one "latest graph" per stream, so two editor
    windows on two repos never swap each other's graph.
    """
    import hashlib
    import os

    roots = sorted(os.path.realpath(p) for p in paths)
    return "local:" + hashlib.sha256("\n".join(roots).encode()).hexdigest()[:16]


class LiveScanner:
    """Keeps the gateway's snapshot in step with the files on disk.

    ``refresh()`` rescans only when the source fingerprint moved (or
    when forced), uploads when the gateway lacks that version, and
    reports what changed. One lock serialises the ``rescan`` tool and
    the watcher thread so two scans never overlap.
    """

    def __init__(self, *, repo_path: str, ws_url: str, api_key: str,
                 repos: Optional[Sequence[Tuple[str, str]]] = None) -> None:
        import threading

        self.repo_path = repo_path
        self.ws_url = ws_url
        self.api_key = api_key
        self.repos = list(repos) if repos else None
        self.version: Optional[str] = None
        self.fingerprint: Optional[str] = None
        self.scanned_at: Optional[float] = None
        # The last scanned graph. The bridge answers source-bearing tools
        # (excerpt, trace, pinpoint) from it, because the gateway holds
        # no file text for a local workspace.
        self.graph: Any = None
        self._lock = threading.Lock()
        # ``evariste link`` in this checkout: each new version is merged
        # into that dashboard project and the socket is attributed to it.
        from evariste.runtime.live_link import current_branch, read_link

        self.link = None if self.repos else read_link(repo_path)
        self.branch = current_branch(repo_path) if self.link else None
        self.synced: Optional[str] = None
        self.needs_upload: bool = False
        self._last_info: Optional[Dict[str, Any]] = None

    @property
    def paths(self) -> List[str]:
        return [p for _, p in self.repos] if self.repos else [self.repo_path]

    @property
    def stream(self) -> str:
        return workspace_stream(self.paths)

    def pinned_url(self) -> str:
        """Gateway WS URL pinned to this workspace and its snapshot."""
        from urllib.parse import quote

        sep = "&" if "?" in self.ws_url else "?"
        url = f"{self.ws_url}{sep}stream={quote(self.stream, safe='')}"
        if self.version:
            url += f"&version={self.version}"
        if self.link:
            from evariste.runtime.live_link import session_query

            url += "&" + session_query(self.link, self.branch)
        return url

    def _sync_link(self, version: str) -> None:
        """Merge ``version`` into the linked project. A failure is logged,
        not raised: the developer's own MCP session must keep working."""
        if not self.link or version == self.synced:
            return
        from evariste.runtime.live_link import current_branch, sync

        self.branch = current_branch(self.repo_path) or self.branch
        try:
            sync(self.ws_url, self.api_key, self.link, version, branch=self.branch)
            self.synced = version
        except Exception as e:
            print(f"evariste: project sync failed: {e}", file=sys.stderr)

    def is_stale(self) -> bool:
        return self.needs_upload or self.fingerprint != source_fingerprint(self.paths)

    def refresh(self, *, force: bool = False) -> Dict[str, Any]:
        import time

        t_wait = time.time()
        with self._lock:
            started = time.time()
            fp = source_fingerprint(self.paths)
            previous = self.version
            # If another thread (e.g. watch()) just finished scanning while we waited
            # on _lock, reuse its result instead of running a duplicate scan back-to-back.
            if (
                self._last_info is not None
                and self.scanned_at is not None
                and self.scanned_at >= t_wait
                and fp == self.fingerprint
                and previous
            ):
                return dict(self._last_info)
            if not force and fp == self.fingerprint and previous and not self.needs_upload:
                return {"changed": False, "version": previous,
                        "previous_version": previous, "scanned": False,
                        "seconds": round(time.time() - started, 2),
                        "scanned_at": self.scanned_at}
            from evariste.graph.model import Graph

            stats: Dict[str, Any] = {}
            graph = Graph()
            try:
                version = scan_and_upload(
                    repo_path=self.repo_path, ws_url=self.ws_url,
                    api_key=self.api_key, repos=self.repos, stats=stats,
                    stream=self.stream, graph=graph, allow_offline=True,
                )
            except TypeError:
                version = scan_and_upload(
                    repo_path=self.repo_path, ws_url=self.ws_url,
                    api_key=self.api_key, repos=self.repos, stats=stats,
                    stream=self.stream, graph=graph,
                )
            self.graph = graph
            self.version = version
            self.fingerprint = fp
            self.scanned_at = time.time()
            self.needs_upload = bool(stats.get("offline"))
            if not self.needs_upload:
                self._sync_link(version)
            info = {
                "changed": version != previous, "version": version,
                "previous_version": previous, "scanned": True,
                "uploaded": stats.get("uploaded", False),
                "offline": self.needs_upload,
                "nodes": stats.get("nodes"), "edges": stats.get("edges"),
                "seconds": round(time.time() - started, 2),
                "scanned_at": self.scanned_at,
            }
            self._last_info = info
            return info
