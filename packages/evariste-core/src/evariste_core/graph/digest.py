"""Content digest of a serialized graph: the snapshot version the agent and the server agree on."""

from __future__ import annotations

import hashlib
import json


def canonical_version(graph_payload: dict) -> str:
    """Compute the canonical sha256 hex digest of a serialized graph."""
    body = {
        "nodes": graph_payload.get("nodes", []),
        "edges": graph_payload.get("edges", []),
    }
    # File text is part of what the snapshot serves: an edit inside a body (a comment, a literal) moves no node.
    sources = graph_payload.get("sources")
    if sources:
        digest = hashlib.sha256()
        for path in sorted(sources):
            digest.update(str(path).encode("utf-8") + b"\0")
            digest.update(str(sources[path]).encode("utf-8") + b"\0")
        body["sources_sha"] = digest.hexdigest()
    # ``sort_keys`` cascades into nested dicts; that plus the tight separators makes this output independent of.
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
