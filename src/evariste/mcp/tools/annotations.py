"""Agent-writable memory: annotate, forget and flag."""

from __future__ import annotations

import json
import re
from typing import Any, Dict

from evariste.mcp.context import Context, log_stderr
from evariste.mcp.graph_ops import ensure_node

# These tools let an LLM agent leave breadcrumbs that survive across sessions: "this is the validator, I.


_VALID_LABEL_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


def tool_annotate(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Persist one agent-authored annotation against a graph node OR directed edge."""
    if ctx.annotation_writer is None:
        raise ValueError(
            "annotation persistence not configured (single-tenant "
            "or dev deployment); the gateway must wire "
            "Store.put_annotations into register_ws_route's "
            "annotation_writer parameter")
    if ctx.snapshot_version is None or ctx.tenant_id is None:
        raise ValueError(
            "no active snapshot bound to this connection — "
            "annotations require a tenant + version context")

    # --- shared field validation ---------------------------------
    source_node = ensure_node(args["id"])
    label = str(args.get("label", "")).strip()
    if not _VALID_LABEL_RE.match(label):
        raise ValueError(
            f"invalid label {label!r}: must match "
            "^[a-z][a-z0-9_]{0,63}$ (lowercase, digits, underscores)")
    notes = args.get("notes")
    if notes is not None:
        notes = str(notes)
        if len(notes) > 1024:
            raise ValueError(
                f"notes too long: {len(notes)} bytes (cap is 1024)")
    confidence = float(args.get("confidence", 1.0))
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(
            f"confidence {confidence} out of range [0.0, 1.0]")

    # edge vs node dispatch Both ``target`` and ``edge_kind`` must be supplied together.
    raw_target = args.get("target")
    raw_edge_kind = args.get("edge_kind")
    is_edge = raw_target is not None or raw_edge_kind is not None
    if is_edge and (raw_target is None or raw_edge_kind is None):
        raise ValueError(
            "edge annotations require BOTH 'target' and 'edge_kind'; "
            f"got target={raw_target!r}, edge_kind={raw_edge_kind!r}")

    if is_edge:
        from evariste.graph.annotations import KNOWN_EDGE_KINDS, EdgeAnnotation
        target_node = ensure_node(str(raw_target))
        edge_kind = str(raw_edge_kind).strip()
        if edge_kind not in KNOWN_EDGE_KINDS:
            raise ValueError(
                f"unknown edge_kind {edge_kind!r}: must be one of "
                f"{sorted(KNOWN_EDGE_KINDS)}")
        ann = EdgeAnnotation(
            source_id=source_node.id,
            target_id=target_node.id,
            edge_kind=edge_kind,
            label=label,
            confidence=confidence,
            source="agent",
            notes=notes,
        )
        # Writer is polymorphic — the gateway closure dispatches on isinstance(ann, EdgeAnnotation) to pick the.
        ctx.annotation_writer(ctx.tenant_id, ctx.snapshot_version, ann)

        # Same-session mirror: append so a subsequent ``trace`` / ``callers`` / ``callees`` in this connection sees.
        try:
            from evariste.scanner.engine import current_edge_annotations
            idx = current_edge_annotations()
            key = (ann.source_id, ann.target_id, ann.edge_kind)
            idx.setdefault(key, []).append(ann)
        except Exception:   # pragma: no cover — degenerate install
            pass

        return {
            "ok": True,
            "annotation": ann.to_dict(),
            "snapshot_version": ctx.snapshot_version,
        }

    # Node annotation (historical path).
    from evariste.graph.annotations import Annotation
    ann = Annotation(
        node_id=source_node.id,
        label=label,
        confidence=confidence,
        source="agent",
        notes=notes,
    )

    ctx.annotation_writer(ctx.tenant_id, ctx.snapshot_version, ann)

    # In-memory mirror: append so a subsequent ``inspect`` in the same connection sees the write without a.
    try:
        from evariste.scanner.engine import current_annotations
        idx = current_annotations()
        idx.setdefault(source_node.id, []).append(ann)
    except Exception:   # pragma: no cover — degenerate install
        pass

    return {
        "ok": True,
        "annotation": ann.to_dict(),
        "snapshot_version": ctx.snapshot_version,
    }


def tool_forget(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Retract a previously-written agent annotation."""
    if ctx.annotation_deleter is None:
        raise ValueError(
            "annotation persistence not configured; cannot forget")
    if ctx.snapshot_version is None or ctx.tenant_id is None:
        raise ValueError(
            "no active snapshot bound to this connection")
    node_id = str(args["id"])
    label = str(args.get("label", "")).strip()
    if not _VALID_LABEL_RE.match(label):
        raise ValueError(f"invalid label {label!r}")

    removed = bool(ctx.annotation_deleter(
        ctx.tenant_id, ctx.snapshot_version, node_id, label, "agent",
    ))

    # Mirror the deletion into the in-memory index — same rationale as ``tool_annotate``.
    try:
        from evariste.scanner.engine import current_annotations
        idx = current_annotations()
        existing = idx.get(node_id, [])
        idx[node_id] = [
            a for a in existing
            if not (a.label == label and a.source == "agent")
        ]
        if not idx[node_id]:
            idx.pop(node_id, None)
    except Exception:   # pragma: no cover — degenerate install
        pass

    return {"ok": True, "removed": removed,
            "id": node_id, "label": label}


def tool_flag(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Record what the graph was missing for this task."""
    from evariste.mcp.menu import FLAG_KINDS

    kind = str(args.get("kind") or "").strip()
    if kind not in FLAG_KINDS:
        raise ValueError(f"kind must be one of {', '.join(FLAG_KINDS)}")
    subject = str(args.get("subject") or "").strip()
    if not subject:
        raise ValueError("subject is required (node id, route, file or symbol)")
    record = {
        "kind": kind,
        "subject": subject[:300],
        "detail": (str(args.get("detail") or "")[:2000]) or None,
        "tool": (str(args.get("tool") or "")[:40]) or None,
    }
    if ctx.flag_writer is not None and ctx.tenant_id:
        flag_id = ctx.flag_writer(ctx.tenant_id, ctx.stream, ctx.snapshot_version, record)
        stored = "gateway"
    else:
        import time
        import uuid
        from pathlib import Path

        flag_id = uuid.uuid4().hex
        path = Path.home() / ".evariste" / "flags.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"id": flag_id, "at": int(time.time()),
                                 "source": ctx.source_path, **record}) + "\n")
        stored = str(path)
    log_stderr(f"flag {kind}: {subject[:120]}")
    return {"ok": True, "id": flag_id, "stored": stored,
            "next": "Continue with Grep/Read for what the graph lacked."}
