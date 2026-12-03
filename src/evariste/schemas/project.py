"""API shapes for projects, repos and VCS integrations."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from evariste.schemas.account import ReadModel


class RepoCreate(BaseModel):
    """``POST /user/repos``."""

    name: str = Field(..., min_length=1, max_length=200)
    provider: Optional[str] = Field(default=None, max_length=32)
    provider_repo_id: Optional[str] = Field(default=None, max_length=200)
    default_branch: str = Field(default="main", max_length=100)
    project_id: Optional[str] = None


class RepoRead(ReadModel):
    id: str
    name: str
    provider: Optional[str] = None
    provider_repo_id: Optional[str] = None
    default_branch: str = "main"
    project_id: Optional[str] = None
    created_at: int
    last_scanned_at: Optional[int]
    last_scan_version: Optional[str]


class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: Optional[str] = Field(default=None, max_length=4000)


class ProjectPatch(BaseModel):
    """Every field optional, but ``name`` still rejects the empty string."""

    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    description: Optional[str] = Field(default=None, max_length=4000)

    @field_validator("name")
    @classmethod
    def _name_not_null(cls, value: Optional[str]) -> str:
        if value is None or not value.strip():
            raise ValueError("a project needs a name")
        return value.strip()

    @field_validator("description")
    @classmethod
    def _blank_is_none(cls, value: Optional[str]) -> Optional[str]:
        return (value or "").strip() or None


class ProjectRead(ReadModel):
    id: str
    name: str
    description: Optional[str] = None
    # ``"example"`` for the built-in self-scan, ``None`` otherwise.
    kind: Optional[str] = None
    created_at: int
    updated_at: Optional[int]
    repo_count: int = 0


class IntegrationRead(ReadModel):
    """Tokens never appear here."""

    id: str
    provider: str
    user_login: Optional[str] = None
    scopes: Optional[str] = None
    connected_at: int
    expires_at: Optional[int]


# Read models for the ``/user/projects`` routers.


class ProjectSavings(BaseModel):
    """Running total of graph-vs-file savings for one project."""

    tokens_saved: int = 0
    seconds_saved: int = 0
    turns: int = 0
    tool_calls: int = 0


class ProjectListItem(ProjectRead):
    """One row of ``GET /projects``: the project plus its savings."""

    savings: ProjectSavings = Field(default_factory=ProjectSavings)


class SavingsLogRow(BaseModel):
    """One agent turn in the savings ledger."""

    id: str
    question: Optional[str] = None
    model: Optional[str] = None
    tokens_saved: int = 0
    seconds_saved: float = 0
    tool_calls: int = 0
    tools: Dict[str, int] = Field(default_factory=dict)
    files_changed: int = 0
    nodes_touched: int = 0
    snapshot_version: Optional[str] = None
    created_at: int
    # How the numbers were reached: graph tokens measured by the
    # provider, the file text they stood in for, and each call.
    detail: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("detail", mode="before")
    @classmethod
    def _no_detail(cls, value: Any) -> Any:
        # Rows logged before the column existed hold NULL.
        return {} if value is None else value


class SavingsDay(BaseModel):
    """One UTC day of graph turns. ``tokens_spent`` is what the graph
    reads cost; without the graph the agent would have paid
    ``tokens_spent + tokens_saved`` opening the files."""

    day: int
    tokens_saved: int = 0
    tokens_spent: int = 0
    seconds_saved: int = 0
    seconds_spent: int = 0
    turns: int = 0


class KnowledgeStats(BaseModel):
    """What the graph store holds for the projects in scope."""

    memories: int = 0
    flags: int = 0
    snapshots: int = 0
    nodes: int = 0
    edges: int = 0


class SavingsHistory(BaseModel):
    """``GET /user/savings/history``: a daily histogram plus totals."""

    days: List[SavingsDay] = Field(default_factory=list)
    tokens_saved: int = 0
    tokens_spent: int = 0
    seconds_saved: int = 0
    seconds_spent: int = 0
    turns: int = 0
    knowledge: KnowledgeStats = Field(default_factory=KnowledgeStats)


class ProjectDetail(ProjectRead):
    """``GET /projects/{id}`` — the full project envelope.

    Inherits every field from :class:`ProjectRead` and adds the
    attached repos list. The ``repo_count`` field from
    :class:`ProjectRead` is still populated so the dashboard can
    show it in the header without peeking at ``len(repos)``.
    """

    repos: List[RepoRead] = Field(default_factory=list)
    savings: ProjectSavings = Field(default_factory=ProjectSavings)


class Development(BaseModel):
    """What one scan changed in a project's code, against the scan before."""

    project_id: str
    project_name: str
    version: str
    at: int
    repos_added: List[str] = Field(default_factory=list)
    repos_removed: List[str] = Field(default_factory=list)
    routes_added: List[str] = Field(default_factory=list)
    routes_removed: List[str] = Field(default_factory=list)
    routes_changed: List[str] = Field(default_factory=list)
    symbols_added: List[str] = Field(default_factory=list)
    symbols_removed: List[str] = Field(default_factory=list)
    symbols_changed: List[str] = Field(default_factory=list)
    files: List[str] = Field(default_factory=list)


# One-click "Scan now" for a project. Clones every attached repo
# via the stored OAuth token, scans each with evariste.scanner.engine.scan,
# merges into a single Graph, and writes it to the tenant snapshot
# store under the same key the CLI's ``POST /v1/scan`` uses. The
# response gives per-repo status so the frontend can show which
# repos succeeded, failed, or were skipped (no provider, no token).


class RescanRepoRow(BaseModel):
    repo_id: str
    repo_name: str
    provider: Optional[str] = None
    status: Literal["ok", "skipped", "error"]
    message: str = ""
    nodes_added: int = 0


class RescanResponse(BaseModel):
    """``POST /projects/{id}/rescan`` return envelope."""

    snapshot_version: Optional[str] = Field(
        default=None,
        description=(
            "Hash of the merged graph. ``None`` iff NO repo was "
            "successfully scanned — the UI should surface the "
            "``per_repo`` diagnostics."
        ),
    )
    nodes: int = 0
    edges: int = 0
    per_repo: List[RescanRepoRow] = Field(default_factory=list)
