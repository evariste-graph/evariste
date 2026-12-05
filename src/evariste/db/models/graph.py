"""Uploaded graph snapshots and the labels (annotations) attached to them."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy import (JSON, BigInteger, Float, ForeignKey, Index,
                        Integer, LargeBinary, String, Text)
from sqlalchemy.orm import Mapped, mapped_column

from evariste.db.base import Base, created_at


class GraphSnapshot(Base):
    """One scan upload: ``version`` is the sha256 of the canonical graph, ``payload`` the gzipped JSON."""

    __tablename__ = "graph_snapshots"
    __table_args__ = (
        Index("ix_graph_snapshots_stream", "stream", "uploaded_at"),
    )

    version: Mapped[str] = mapped_column(String(64), primary_key=True)
    payload: Mapped[bytes] = mapped_column(LargeBinary)
    nodes: Mapped[int] = mapped_column(Integer)
    edges: Mapped[int] = mapped_column(Integer)
    stream: Mapped[Optional[str]] = mapped_column(String(120))
    uploaded_at: Mapped[int] = mapped_column(BigInteger, index=True)


class NodeAnnotation(Base):
    """A label on one node of one snapshot (detector, agent or human)."""

    __tablename__ = "node_annotations"
    __table_args__ = (
        Index("ix_node_annotations_label", "snapshot_ver", "label"),
    )

    snapshot_ver: Mapped[str] = mapped_column(
        ForeignKey("graph_snapshots.version", ondelete="CASCADE"), primary_key=True)
    node_id: Mapped[str] = mapped_column(Text, primary_key=True)
    label: Mapped[str] = mapped_column(String(120), primary_key=True)
    source: Mapped[str] = mapped_column(String(64), primary_key=True)
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    notes: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[int] = created_at()


class EdgeAnnotation(Base):
    """A label on one edge (source → target of a kind) of one snapshot."""

    __tablename__ = "edge_annotations"
    __table_args__ = (
        Index("ix_edge_annotations_source", "snapshot_ver", "source_id"),
        Index("ix_edge_annotations_target", "snapshot_ver", "target_id"),
    )

    snapshot_ver: Mapped[str] = mapped_column(
        ForeignKey("graph_snapshots.version", ondelete="CASCADE"), primary_key=True)
    source_id: Mapped[str] = mapped_column(Text, primary_key=True)
    target_id: Mapped[str] = mapped_column(Text, primary_key=True)
    edge_kind: Mapped[str] = mapped_column(String(32), primary_key=True)
    label: Mapped[str] = mapped_column(String(120), primary_key=True)
    source: Mapped[str] = mapped_column(String(64), primary_key=True)
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    notes: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[int] = created_at()


class AgentFlag(Base):
    """A gap in the graph an agent reported through the ``flag`` tool."""

    __tablename__ = "agent_flags"
    __table_args__ = (Index("ix_agent_flags_created", "created_at"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    stream: Mapped[Optional[str]] = mapped_column(String(120))
    snapshot_version: Mapped[Optional[str]] = mapped_column(String(64))
    kind: Mapped[str] = mapped_column(String(32))
    subject: Mapped[str] = mapped_column(String(300))
    detail: Mapped[Optional[str]] = mapped_column(Text)
    tool: Mapped[Optional[str]] = mapped_column(String(64))
    created_at: Mapped[int] = created_at()

    def to_dict(self) -> dict:
        return {c.key: getattr(self, c.key) for c in self.__table__.columns}


class AgentEpisode(Base):
    """Workspace trajectory from initial ``recall`` query to ground-truth AST diff."""

    __tablename__ = "agent_episodes"
    __table_args__ = (
        Index("ix_agent_episodes_stream", "stream", "status", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    stream: Mapped[Optional[str]] = mapped_column(String(120))
    start_snapshot: Mapped[Optional[str]] = mapped_column(String(64))
    end_snapshot: Mapped[Optional[str]] = mapped_column(String(64))
    query: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(16), default="open")
    motif: Mapped[Optional[str]] = mapped_column(String(64))
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    predicted_nodes: Mapped[List[str]] = mapped_column(JSON, default=list)
    tool_calls: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list)
    changed_nodes: Mapped[Optional[List[str]]] = mapped_column(JSON)
    precision: Mapped[Optional[float]] = mapped_column(Float)
    recall_rate: Mapped[Optional[float]] = mapped_column(Float)
    created_at: Mapped[int] = created_at()
    closed_at: Mapped[Optional[int]] = mapped_column(BigInteger)

    def to_dict(self) -> dict:
        return {c.key: getattr(self, c.key) for c in self.__table__.columns}


class DiffusionState(Base):
    """Aggregated runtime diffusion hypergraph state per stream."""

    __tablename__ = "diffusion_states"

    stream_key: Mapped[str] = mapped_column(String(120), primary_key=True)
    total_runs: Mapped[int] = mapped_column(Integer, default=0)
    edges: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    node_df: Mapped[Dict[str, int]] = mapped_column(JSON, default=dict)
    updated_at: Mapped[int] = created_at()

    def to_dict(self) -> dict:
        return {c.key: getattr(self, c.key) for c in self.__table__.columns}
