"""Graph snapshots, node and edge annotations, and agent flags."""
from __future__ import annotations

import gzip
import json
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Tuple

from sqlalchemy import delete, func, select, update

from evariste.db.base import now
from evariste.db.models import (AgentEpisode, AgentFlag, DiffusionState,
                                EdgeAnnotation, GraphSnapshot, NodeAnnotation)
from evariste.repositories.base import Repository, upsert

if TYPE_CHECKING:
    from evariste.graph.annotations import Annotation
    from evariste.graph.annotations import EdgeAnnotation as EdgeLabel
    from evariste.graph.model import Graph


@dataclass(frozen=True)
class GraphSnapshotMeta:
    """A snapshot without its payload (what ``HEAD /v1/scan`` answers with)."""

    tenant_id: str
    version: str
    nodes: int
    edges: int
    uploaded_at: int


_META = (GraphSnapshot.tenant_id, GraphSnapshot.version, GraphSnapshot.nodes,
         GraphSnapshot.edges, GraphSnapshot.uploaded_at)


def _meta(row) -> GraphSnapshotMeta:
    return GraphSnapshotMeta(*row)


# Snapshots kept per (tenant, stream). Every file save can upload a new
# version, and annotations are only read for the version being served.
KEEP_PER_STREAM = 10


def _in_stream(stream: Optional[str]):
    return GraphSnapshot.stream.is_(None) if stream is None else GraphSnapshot.stream == stream


_LOADED_GRAPHS: "OrderedDict[Tuple[int, str, str], Graph]" = OrderedDict()
_LOADED_GRAPHS_MAX = 16


class SnapshotRepository(Repository):

    def exists(self, tenant_id: str, version: str) -> bool:
        return self.meta(tenant_id, version) is not None

    def meta(self, tenant_id: str, version: str) -> Optional[GraphSnapshotMeta]:
        with self.db.session() as s:
            row = s.execute(select(*_META).where(GraphSnapshot.tenant_id == tenant_id,
                                                 GraphSnapshot.version == version)).first()
            return _meta(row) if row else None

    def put(self, tenant_id: str, version: str, graph_payload_json: dict,
            stream: Optional[str] = None, keep: int = KEEP_PER_STREAM) -> GraphSnapshotMeta:
        """Store the serialized graph gzipped. Re-uploading a version replaces it;
        a re-upload without a stream keeps the stream it had. Older snapshots of
        the same stream beyond ``keep`` are deleted, annotations included."""
        nodes = len(graph_payload_json.get("nodes", []))
        edges = len(graph_payload_json.get("edges", []))
        blob = gzip.compress(json.dumps(graph_payload_json, separators=(",", ":")).encode(),
                             compresslevel=1)
        uploaded = now()
        with self.db.session() as s:
            existing = s.execute(
                select(GraphSnapshot.stream).where(
                    GraphSnapshot.tenant_id == tenant_id,
                    GraphSnapshot.version == version,
                )
            ).first()
            if existing is None:
                s.add(GraphSnapshot(tenant_id=tenant_id, version=version, payload=blob,
                                    nodes=nodes, edges=edges, stream=stream,
                                    uploaded_at=uploaded))
            else:
                stream = stream or existing[0]
                s.execute(
                    update(GraphSnapshot)
                    .where(GraphSnapshot.tenant_id == tenant_id, GraphSnapshot.version == version)
                    .values(payload=blob, nodes=nodes, edges=edges, stream=stream, uploaded_at=uploaded)
                )
        _LOADED_GRAPHS.pop((id(self.db), tenant_id, version), None)
        self.prune(tenant_id, stream, keep=keep, protect=version)
        return GraphSnapshotMeta(tenant_id, version, nodes, edges, uploaded)

    def prune(self, tenant_id: str, stream: Optional[str], keep: int = KEEP_PER_STREAM,
              protect: Optional[str] = None) -> int:
        """Delete all but the ``keep`` newest snapshots of one stream (``None`` is
        uploads made without a stream). ``protect`` is never deleted. Returns the count."""
        stmt = (select(GraphSnapshot.version)
                .where(GraphSnapshot.tenant_id == tenant_id, _in_stream(stream))
                .order_by(GraphSnapshot.uploaded_at.desc(), GraphSnapshot.version.desc()))
        with self.db.session() as s:
            versions = list(s.scalars(stmt))
            kept = set(versions[:max(keep, 1)]) | {protect}
            stale = [v for v in versions if v not in kept]
            if stale:
                s.execute(delete(GraphSnapshot).where(GraphSnapshot.tenant_id == tenant_id,
                                                      GraphSnapshot.version.in_(stale)))
                for v in stale:
                    _LOADED_GRAPHS.pop((id(self.db), tenant_id, v), None)
            return len(stale)

    def prune_all(self, keep: int = KEEP_PER_STREAM) -> int:
        """:meth:`prune` every (tenant, stream). Returns the total deleted."""
        with self.db.session() as s:
            pairs = s.execute(select(GraphSnapshot.tenant_id, GraphSnapshot.stream).distinct()).all()
        return sum(self.prune(tenant_id, stream, keep=keep) for tenant_id, stream in pairs)

    def payload(self, tenant_id: str, version: str) -> Optional[bytes]:
        """The stored gzip blob as-is."""
        with self.db.session() as s:
            return s.scalar(select(GraphSnapshot.payload).where(
                GraphSnapshot.tenant_id == tenant_id, GraphSnapshot.version == version))

    def load_graph(self, tenant_id: str, version: str, *, fresh: bool = False) -> Optional["Graph"]:
        from evariste.graph.model import Graph
        from evariste.scanner.cache import deserialize_graph

        key = (id(self.db), tenant_id, version)
        if not fresh and key in _LOADED_GRAPHS:
            _LOADED_GRAPHS.move_to_end(key)
            return _LOADED_GRAPHS[key]
        blob = self.payload(tenant_id, version)
        if blob is None:
            return None
        graph = Graph()
        deserialize_graph(json.loads(gzip.decompress(blob)), graph)
        if not fresh:
            _LOADED_GRAPHS[key] = graph
            if len(_LOADED_GRAPHS) > _LOADED_GRAPHS_MAX:
                _LOADED_GRAPHS.popitem(last=False)
        return graph

    def delete(self, tenant_id: str, version: str) -> bool:
        _LOADED_GRAPHS.pop((id(self.db), tenant_id, version), None)
        with self.db.session() as s:
            result = s.execute(delete(GraphSnapshot).where(GraphSnapshot.tenant_id == tenant_id,
                                                           GraphSnapshot.version == version))
            return result.rowcount > 0

    def latest(self, tenant_id: str, stream: Optional[str] = None,
               legacy_fallback: bool = True) -> Optional[GraphSnapshotMeta]:
        """Newest snapshot. With ``stream``, only that stream's uploads count,
        then (unless ``legacy_fallback=False``) uploads made before streams existed."""
        base = (select(*_META).where(GraphSnapshot.tenant_id == tenant_id)
                .order_by(GraphSnapshot.uploaded_at.desc()).limit(1))
        if stream is None:
            queries = [base]
        else:
            queries = [base.where(GraphSnapshot.stream == stream)]
            if legacy_fallback:
                queries.append(base.where(GraphSnapshot.stream.is_(None)))
        with self.db.session() as s:
            for stmt in queries:
                row = s.execute(stmt).first()
                if row is not None:
                    return _meta(row)
        return None

    def recent(self, tenant_id: str, limit: int = 10) -> List[GraphSnapshotMeta]:
        """Newest first, across every stream."""
        with self.db.session() as s:
            rows = s.execute(select(*_META).where(GraphSnapshot.tenant_id == tenant_id)
                             .order_by(GraphSnapshot.uploaded_at.desc()).limit(int(limit)))
            return [_meta(r) for r in rows]

    def for_stream(self, tenant_id: str, stream: str, limit: int = 6) -> List[GraphSnapshotMeta]:
        with self.db.session() as s:
            rows = s.execute(select(*_META).where(GraphSnapshot.tenant_id == tenant_id,
                                                  GraphSnapshot.stream == stream)
                             .order_by(GraphSnapshot.uploaded_at.desc()).limit(int(limit)))
            return [_meta(r) for r in rows]

    def count(self, tenant_id: str, streams: List[str]) -> int:
        with self.db.session() as s:
            return int(s.scalar(select(func.count()).select_from(GraphSnapshot).where(
                GraphSnapshot.tenant_id == tenant_id, GraphSnapshot.stream.in_(streams))) or 0)

    def set_uploaded_at(self, tenant_id: str, version: str, uploaded_at: int) -> None:
        """Pin an upload time (tests and backfills)."""
        with self.db.session() as s:
            row = s.get(GraphSnapshot, (tenant_id, version))
            if row is not None:
                row.uploaded_at = uploaded_at


_NODE_KEYS = ("tenant_id", "snapshot_ver", "node_id", "label", "source")
_EDGE_KEYS = ("tenant_id", "snapshot_ver", "source_id", "target_id", "edge_kind", "label",
              "source")
_REFRESHED = ("confidence", "notes", "created_at")


class AnnotationRepository(Repository):
    """Labels per snapshot. Re-writing the same key refreshes confidence, notes and time.
    Deletes need the label's ``source`` so an agent can never remove a detector's label."""

    def put(self, tenant_id: str, snapshot_version: str,
            annotations: Iterable["Annotation"]) -> int:
        stamp = now()
        rows = [dict(tenant_id=tenant_id, snapshot_ver=snapshot_version, node_id=a.node_id,
                     label=a.label, source=a.source, confidence=float(a.confidence),
                     notes=a.notes, created_at=stamp) for a in annotations]
        with self.db.session() as s:
            upsert(s, NodeAnnotation, rows, keys=_NODE_KEYS, update=_REFRESHED)
        return len(rows)

    def list(self, tenant_id: str, snapshot_version: str) -> List["Annotation"]:
        from evariste.graph.annotations import Annotation

        with self.db.session() as s:
            rows = s.scalars(select(NodeAnnotation)
                             .where(NodeAnnotation.tenant_id == tenant_id,
                                    NodeAnnotation.snapshot_ver == snapshot_version)
                             .order_by(NodeAnnotation.node_id, NodeAnnotation.label,
                                       NodeAnnotation.source))
            return [Annotation(node_id=r.node_id, label=r.label, confidence=float(r.confidence),
                               source=r.source, notes=r.notes) for r in rows]

    def delete(self, tenant_id: str, snapshot_version: str, node_id: str, label: str,
               source: str) -> bool:
        with self.db.session() as s:
            result = s.execute(delete(NodeAnnotation).where(
                NodeAnnotation.tenant_id == tenant_id,
                NodeAnnotation.snapshot_ver == snapshot_version,
                NodeAnnotation.node_id == node_id, NodeAnnotation.label == label,
                NodeAnnotation.source == source))
            return result.rowcount > 0

    def counts(self, tenant_id: str, snapshot_version: str) -> Dict[str, int]:
        return self._counts(NodeAnnotation, tenant_id, snapshot_version)

    def put_edges(self, tenant_id: str, snapshot_version: str,
                  annotations: Iterable["EdgeLabel"]) -> int:
        stamp = now()
        rows = [dict(tenant_id=tenant_id, snapshot_ver=snapshot_version, source_id=a.source_id,
                     target_id=a.target_id, edge_kind=a.edge_kind, label=a.label,
                     source=a.source, confidence=float(a.confidence), notes=a.notes,
                     created_at=stamp) for a in annotations]
        with self.db.session() as s:
            upsert(s, EdgeAnnotation, rows, keys=_EDGE_KEYS, update=_REFRESHED)
        return len(rows)

    def list_edges(self, tenant_id: str, snapshot_version: str) -> List["EdgeLabel"]:
        from evariste.graph.annotations import EdgeAnnotation as EdgeLabel

        with self.db.session() as s:
            rows = s.scalars(select(EdgeAnnotation)
                             .where(EdgeAnnotation.tenant_id == tenant_id,
                                    EdgeAnnotation.snapshot_ver == snapshot_version)
                             .order_by(EdgeAnnotation.source_id, EdgeAnnotation.target_id,
                                       EdgeAnnotation.edge_kind, EdgeAnnotation.label,
                                       EdgeAnnotation.source))
            return [EdgeLabel(source_id=r.source_id, target_id=r.target_id,
                              edge_kind=r.edge_kind, label=r.label,
                              confidence=float(r.confidence), source=r.source, notes=r.notes)
                    for r in rows]

    def delete_edge(self, tenant_id: str, snapshot_version: str, source_id: str,
                    target_id: str, edge_kind: str, label: str, source: str) -> bool:
        with self.db.session() as s:
            result = s.execute(delete(EdgeAnnotation).where(
                EdgeAnnotation.tenant_id == tenant_id,
                EdgeAnnotation.snapshot_ver == snapshot_version,
                EdgeAnnotation.source_id == source_id, EdgeAnnotation.target_id == target_id,
                EdgeAnnotation.edge_kind == edge_kind, EdgeAnnotation.label == label,
                EdgeAnnotation.source == source))
            return result.rowcount > 0

    def edge_counts(self, tenant_id: str, snapshot_version: str) -> Dict[str, int]:
        return self._counts(EdgeAnnotation, tenant_id, snapshot_version)

    def authored_count(self, tenant_id: str, snapshot_versions: List[str],
                       *, distinct: bool = False) -> int:
        """Node and edge labels an agent or a person wrote; detector labels
        are recomputed on every scan and are not memories.

        ``distinct``: count each (node, label) / edge label once across
        versions, so a rescan that keeps old snapshots does not drop the
        Knowledge tile to zero just because the newest version has none yet.
        """
        if not snapshot_versions:
            return 0
        versions = list(dict.fromkeys(snapshot_versions))
        total = 0
        with self.db.session() as s:
            if distinct:
                total += int(s.scalar(
                    select(func.count()).select_from(
                        select(NodeAnnotation.node_id, NodeAnnotation.label)
                        .where(NodeAnnotation.tenant_id == tenant_id,
                               NodeAnnotation.snapshot_ver.in_(versions),
                               NodeAnnotation.source != "detector")
                        .distinct().subquery())) or 0)
                total += int(s.scalar(
                    select(func.count()).select_from(
                        select(EdgeAnnotation.source_id, EdgeAnnotation.target_id,
                               EdgeAnnotation.edge_kind, EdgeAnnotation.label)
                        .where(EdgeAnnotation.tenant_id == tenant_id,
                               EdgeAnnotation.snapshot_ver.in_(versions),
                               EdgeAnnotation.source != "detector")
                        .distinct().subquery())) or 0)
            else:
                for model in (NodeAnnotation, EdgeAnnotation):
                    total += int(s.scalar(select(func.count()).select_from(model).where(
                        model.tenant_id == tenant_id, model.snapshot_ver.in_(versions),
                        model.source != "detector")) or 0)
        return total

    def _counts(self, model, tenant_id: str, snapshot_version: str) -> Dict[str, int]:
        with self.db.session() as s:
            rows = s.execute(select(model.label, func.count())
                             .where(model.tenant_id == tenant_id,
                                    model.snapshot_ver == snapshot_version)
                             .group_by(model.label).order_by(model.label))
            return {label: int(n) for label, n in rows}


class FlagRepository(Repository):

    def put(self, tenant_id: str, *, kind: str, subject: str, detail: Optional[str] = None,
            tool: Optional[str] = None, stream: Optional[str] = None,
            snapshot_version: Optional[str] = None) -> AgentFlag:
        flag = AgentFlag(id=uuid.uuid4().hex, tenant_id=tenant_id, stream=stream,
                         snapshot_version=snapshot_version, kind=kind, subject=subject[:300],
                         detail=(detail or None) and detail[:2000], tool=tool,
                         created_at=now())
        with self.db.session() as s:
            s.add(flag)
        return flag

    def count(self, tenant_id: str, streams: List[str]) -> int:
        with self.db.session() as s:
            return int(s.scalar(select(func.count()).select_from(AgentFlag).where(
                AgentFlag.tenant_id == tenant_id, AgentFlag.stream.in_(streams))) or 0)

    def list(self, tenant_id: str, *, stream: Optional[str] = None,
             limit: int = 50) -> List[AgentFlag]:
        stmt = select(AgentFlag).where(AgentFlag.tenant_id == tenant_id)
        if stream:
            stmt = stmt.where(AgentFlag.stream == stream)
        with self.db.session() as s:
            return list(s.scalars(stmt.order_by(AgentFlag.created_at.desc()).limit(int(limit))))


class EpisodeRepository(Repository):
    """Server-side memory of recall-to-diff trajectories and learned motifs."""

    def start(self, tenant_id: str, *, query: str, predicted_nodes: List[str],
              confidence: float = 0.0, motif: Optional[str] = None,
              stream: Optional[str] = None,
              start_snapshot: Optional[str] = None) -> AgentEpisode:
        ep = AgentEpisode(
            id=uuid.uuid4().hex,
            tenant_id=tenant_id,
            stream=stream,
            start_snapshot=start_snapshot,
            query=query[:4000],
            status="open",
            motif=motif,
            confidence=float(confidence),
            predicted_nodes=list(predicted_nodes),
            tool_calls=[{"tool": "recall", "ids": list(predicted_nodes[:12]), "ts": now()}],
            created_at=now(),
        )
        with self.db.session() as s:
            s.add(ep)
        return ep

    def latest_open(self, tenant_id: str, stream: Optional[str] = None) -> Optional[AgentEpisode]:
        stmt = select(AgentEpisode).where(
            AgentEpisode.tenant_id == tenant_id,
            AgentEpisode.status == "open",
            AgentEpisode.stream == stream if stream is not None else AgentEpisode.stream.is_(None),
        ).order_by(AgentEpisode.created_at.desc()).limit(1)
        with self.db.session() as s:
            return s.scalars(stmt).first()

    def append_call(self, episode_id: str, step: Dict[str, Any], *, max_steps: int = 64) -> None:
        with self.db.session() as s:
            ep = s.get(AgentEpisode, episode_id)
            if ep is None or ep.status != "open":
                return
            calls = list(ep.tool_calls or [])
            if len(calls) < max_steps:
                calls.append(step)
                ep.tool_calls = calls

    def close(self, episode_id: str, *, end_snapshot: Optional[str],
              changed_nodes: List[str], motif: str,
              precision: float, recall_rate: float) -> Optional[AgentEpisode]:
        with self.db.session() as s:
            ep = s.get(AgentEpisode, episode_id)
            if ep is None:
                return None
            ep.status = "closed"
            ep.end_snapshot = end_snapshot
            ep.changed_nodes = list(changed_nodes)
            ep.motif = motif
            ep.precision = float(precision)
            ep.recall_rate = float(recall_rate)
            ep.closed_at = now()
            return ep

    def list_closed(self, tenant_id: str, *, stream: Optional[str] = None,
                    limit: int = 100) -> List[AgentEpisode]:
        stmt = select(AgentEpisode).where(
            AgentEpisode.tenant_id == tenant_id,
            AgentEpisode.status == "closed",
        )
        if stream is not None:
            stmt = stmt.where(AgentEpisode.stream == stream)
        with self.db.session() as s:
            return list(s.scalars(stmt.order_by(AgentEpisode.closed_at.desc()).limit(int(limit))))


class DiffusionRepository(Repository):
    """Persisted runtime hypergraph transition counts per (tenant, stream)."""

    @staticmethod
    def _key(stream: Optional[str]) -> str:
        return (stream or "default")[:120]

    def get_state(self, tenant_id: str, stream: Optional[str] = None) -> Optional[DiffusionState]:
        key = self._key(stream)
        with self.db.session() as s:
            return s.get(DiffusionState, (tenant_id, key))

    def save_state(self, tenant_id: str, stream: Optional[str], *,
                   total_runs: int, edges: Dict[str, Any],
                   node_df: Dict[str, int]) -> None:
        key = self._key(stream)
        values = {
            "tenant_id": tenant_id,
            "stream_key": key,
            "total_runs": int(total_runs),
            "edges": edges,
            "node_df": node_df,
            "updated_at": now(),
        }
        with self.db.session() as s:
            upsert(
                s, DiffusionState, [values],
                keys=["tenant_id", "stream_key"],
                update=["total_runs", "edges", "node_df", "updated_at"],
            )
