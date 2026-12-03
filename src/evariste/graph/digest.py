"""Content digest of a serialized graph: the snapshot version the agent and the server agree on."""

from __future__ import annotations

import hashlib
import json


def canonical_version(graph_payload: dict) -> str:
    """Compute the canonical sha256 hex digest of a serialized graph.

    "Canonical" means we hash a JSON encoding with sorted keys and no
    whitespace, so the agent (running on macOS / Linux / Windows in
    different Python builds) and the server arrive at the same digest
    bit-for-bit. The agent calls this same function on its scanned
    graph; the server calls it on the received body to verify
    integrity.

    We hash *only* the ``nodes`` + ``edges`` payload, not the wrapper
    metadata (``format``, ``ev_version``) — those change between
    Évariste releases and would pointlessly invalidate every cached
    graph on every server upgrade. The graph data itself is what the
    cache key is identifying, so that's what we hash.
    """
    body = {
        "nodes": graph_payload.get("nodes", []),
        "edges": graph_payload.get("edges", []),
    }
    # File text is part of what the snapshot serves: an edit inside a
    # body (a comment, a literal) moves no node but must re-upload.
    # Only added when present, so graphs without text keep their hash.
    sources = graph_payload.get("sources")
    if sources:
        digest = hashlib.sha256()
        for path in sorted(sources):
            digest.update(str(path).encode("utf-8") + b"\0")
            digest.update(str(sources[path]).encode("utf-8") + b"\0")
        body["sources_sha"] = digest.hexdigest()
    # ``sort_keys`` cascades into nested dicts; that plus the
    # tight separators makes this output independent of the Python
    # version's dict iteration order (which has been insertion-order
    # stable since 3.7 but we're not relying on it here).
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
