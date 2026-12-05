"""Read models for the dashboard's graph views: graph, node detail, audit, architecture, flags."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class FlagRead(BaseModel):
    """A graph gap an agent reported with the ``flag`` tool."""

    id: str
    kind: str
    subject: str
    detail: Optional[str] = None
    tool: Optional[str] = None
    stream: Optional[str] = None
    created_at: int


class AuditBreak(BaseModel):
    kind: str
    where: Optional[str] = None
    node: str
    line: Optional[int] = None


class AuditChain(BaseModel):
    route: Optional[str] = None
    handler: str
    db_path: List[str] = Field(default_factory=list)
    models: Dict[str, str] = Field(default_factory=dict)
    fetchers: List[str] = Field(default_factory=list)
    ui: List[str] = Field(default_factory=list)
    breaks: List[str] = Field(default_factory=list)


class AuditSummary(BaseModel):
    routes: int = 0
    models: int = 0
    routes_with_front: int = 0
    routes_with_db: int = 0
    breaks: Dict[str, int] = Field(default_factory=dict)


class AuditReport(BaseModel):
    """``GET /projects/{id}/audit`` — UI → fetch → route → model chains."""

    template: str
    version: Optional[str] = None
    scope: Optional[str] = None
    summary: AuditSummary = Field(default_factory=AuditSummary)
    chains: List[AuditChain] = Field(default_factory=list)
    truncated: int = 0
    breaks: List[AuditBreak] = Field(default_factory=list)
    next: List[str] = Field(default_factory=list)


class ArchField(BaseModel):
    """A column of a table or a field of a schema."""

    name: str
    type: str = ""
    pk: bool = False
    fk: Optional[str] = None


class ArchMember(BaseModel):
    id: str
    label: str
    kind: str
    route: Optional[str] = None
    file: Optional[str] = None
    line: Optional[int] = None
    labels: List[str] = Field(default_factory=list)
    fields: List[ArchField] = Field(default_factory=list)


class ArchDatabase(BaseModel):
    """A database the backend talks to; ``also`` lists engines seen for
    dev or tests (``SQLite`` next to ``PostgreSQL``)."""

    id: str
    engine: str
    repo: Optional[str] = None
    also: List[str] = Field(default_factory=list)
    tables: int = 0


class ArchCluster(BaseModel):
    id: str
    layer: str
    label: str
    module: str = ""
    repo: Optional[str] = None
    count: int = 0
    members: List[ArchMember] = Field(default_factory=list)
    labels: Dict[str, int] = Field(default_factory=dict)
    table: Optional[str] = None
    fields: List[ArchField] = Field(default_factory=list)
    db: Optional[str] = None


class ArchEdge(BaseModel):
    source: str
    target: str
    kind: str
    weight: int = 1


class ArchitectureView(BaseModel):
    """``GET /projects/{id}/architecture`` — module clusters per layer.

    ``index`` maps every classified symbol id to its cluster, so live
    activity (which names symbols) can light the right box."""

    version: Optional[str] = None
    layers: List[str] = Field(default_factory=list)
    nodes: List[ArchCluster] = Field(default_factory=list)
    edges: List[ArchEdge] = Field(default_factory=list)
    symbols: Dict[str, int] = Field(default_factory=dict)
    index: Dict[str, str] = Field(default_factory=dict)
    databases: List[ArchDatabase] = Field(default_factory=list)


class NodeLink(BaseModel):
    id: str
    label: str
    kind: str
    route: Optional[str] = None
    edge: str


class NodeAnnotation(BaseModel):
    label: str
    notes: Optional[str] = None
    source: Optional[str] = None
    confidence: Optional[float] = None


class NodeImpact(BaseModel):
    symbols: int = 0
    routes: List[str] = Field(default_factory=list)


class ContractDep(BaseModel):
    name: Optional[str] = None
    provider: Optional[str] = None


class ContractModel(BaseModel):
    model: str
    fields: List[str] = Field(default_factory=list)


class NodeContract(BaseModel):
    """An endpoint's request story: injected dependencies, body and
    response models, the functions on its database path, audit breaks."""

    injected: List[ContractDep] = Field(default_factory=list)
    body: Optional[ContractModel] = None
    returns: Optional[ContractModel] = None
    db_path: List[str] = Field(default_factory=list)
    models: Dict[str, str] = Field(default_factory=dict)
    breaks: List[str] = Field(default_factory=list)


class NodeDetail(BaseModel):
    """``GET /projects/{id}/node?id=`` — the panel behind one click."""

    id: str
    label: str
    kind: str
    repo: Optional[str] = None
    route: Optional[str] = None
    file: Optional[str] = None
    line: Optional[int] = None
    signature: Optional[str] = None
    docstring: Optional[str] = None
    layer: Optional[str] = None
    annotations: List[NodeAnnotation] = Field(default_factory=list)
    callers: List[NodeLink] = Field(default_factory=list)
    callees: List[NodeLink] = Field(default_factory=list)
    http_in: List[NodeLink] = Field(default_factory=list)
    http_out: List[NodeLink] = Field(default_factory=list)
    models: Dict[str, str] = Field(default_factory=dict)
    impact: NodeImpact = Field(default_factory=NodeImpact)
    # ``None`` when the scan holds no test files, so "no tests" is not claimed.
    tests: Optional[List[str]] = None
    contract: Optional[NodeContract] = None


class GraphNode(BaseModel):
    """One node for the react-flow graph viz.

    Trimmed down from :class:`evariste.graph.model.Node` to the fields
    the frontend actually renders — everything else bloats the
    wire payload. The ``repo`` tag matters for colour-coding.
    """

    id: str
    label: str
    kind: str
    repo: Optional[str] = None
    file: Optional[str] = None
    line: Optional[int] = None
    route: Optional[str] = None
    parent: Optional[str] = None
    # Detector + agent stamps (http_gate, verified, …). Empty list
    # when this snapshot has no memory bound yet.
    labels: List[str] = Field(default_factory=list)


class GraphEdge(BaseModel):
    """One edge for the react-flow graph viz."""

    source: str
    target: str
    kind: str
    # Highlight these in the frontend with a dashed orange line.
    cross_repo: bool = False


class ProjectGraph(BaseModel):
    """``GET /projects/{id}/graph`` — the slim graph payload.

    ``version`` is the uploaded snapshot hash; the frontend uses
    it as a cache key so re-renders on the same snapshot are free.
    ``repos`` lists every repo tag seen so the frontend can
    allocate a colour per cluster.
    """

    version: Optional[str] = None
    repos: List[str] = Field(default_factory=list)
    nodes: List[GraphNode] = Field(default_factory=list)
    edges: List[GraphEdge] = Field(default_factory=list)
    endpoint_count: int = 0
    cross_repo_edge_count: int = 0
    bookmark_counts: Dict[str, int] = Field(default_factory=dict)
    verified_count: int = 0


class KnowledgeConcept(BaseModel):
    """A high-level conceptual node in the Knowledge Graph."""

    id: str
    name: str
    kind: str  # "domain" | "feature" | "invariant" | "intent" | "doc"
    summary: str = ""
    keywords: List[str] = Field(default_factory=list)
    source: str = "scan"
    weight: float = 1.0
    node_count: int = 0
    repo: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class KnowledgeFactEdge(BaseModel):
    """A weighted edge from a concept to a code/AST node or another concept."""

    source: str
    target: str
    relation: str
    weight: float = 1.0
    evidence: str = ""


class KnowledgeCodeNode(BaseModel):
    """A Code Graph symbol linked from a Knowledge Graph concept, with its AST address."""

    id: str
    label: str
    kind: str
    repo: Optional[str] = None
    route: Optional[str] = None
    file: Optional[str] = None
    line: Optional[int] = None
    end_line: Optional[int] = None
    signature: Optional[str] = None
    ast_kind: Optional[str] = None
    ast_path: Optional[str] = None
    start_byte: Optional[int] = None
    end_byte: Optional[int] = None


class KnowledgeStats(BaseModel):
    concept_count: int = 0
    edge_count: int = 0
    code_node_count: int = 0
    ast_addressed_count: int = 0
    by_kind: Dict[str, int] = Field(default_factory=dict)


class KnowledgeGraphView(BaseModel):
    """``GET /projects/{id}/knowledge`` — conceptual Knowledge Graph → AST-addressed Code Nodes."""

    version: Optional[str] = None
    concepts: List[KnowledgeConcept] = Field(default_factory=list)
    edges: List[KnowledgeFactEdge] = Field(default_factory=list)
    code_nodes: List[KnowledgeCodeNode] = Field(default_factory=list)
    stats: KnowledgeStats = Field(default_factory=KnowledgeStats)
