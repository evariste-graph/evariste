"""API shapes for the account's usage and spending pages."""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

# Who paid the model vendor for a turn: Évariste's key (billed to the
# account), the user's own key, or the owner's Cursor plan.
UsageSource = Literal["hosted", "byok", "cursor"]


class ModelUsage(BaseModel):
    """One model under one payer. ``cost_usd`` is the vendor list price,
    whoever paid it; ``billed_usd`` is what Évariste charged."""

    model: str
    provider: str
    source: UsageSource
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    billed_usd: float = 0.0


class UsageDay(BaseModel):
    """One UTC day; ``day`` is epoch seconds at 00:00 UTC."""

    day: int
    input_tokens: int = 0
    output_tokens: int = 0
    turns: int = 0
    files_changed: int = 0


class EditRow(BaseModel):
    """A chat turn that leaned on the graph or changed files."""

    at: int
    project_id: str
    project_name: Optional[str] = None
    question: Optional[str] = None
    model: Optional[str] = None
    files_changed: int = 0
    tool_calls: int = 0
    tokens_saved: int = 0


class CommitRow(BaseModel):
    """A commit the chat wrote into a project's checkout."""

    at: int
    project_id: str
    project_name: Optional[str] = None
    repo: str
    sha: str
    message: str = ""


class UsageReport(BaseModel):
    """``GET /user/account/usage``."""

    since: int
    until: int
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    billed_usd: float = 0.0
    files_changed: int = 0
    commit_count: int = 0
    models: List[ModelUsage] = Field(default_factory=list)
    days: List[UsageDay] = Field(default_factory=list)
    edits: List[EditRow] = Field(default_factory=list)
    commits: List[CommitRow] = Field(default_factory=list)


class SpendMonth(BaseModel):
    """One calendar month (UTC). ``month`` is epoch seconds at its first day."""

    month: int
    billed_usd: float = 0.0
    cost_usd: float = 0.0
    hosted_turns: int = 0
    turns: int = 0


class SpendingReport(BaseModel):
    """``GET /user/account/spending``: what Évariste billed, month by month, next
    to what every turn would cost at the vendors' list prices."""

    owner: bool = False
    markup: float = 1.0
    months: List[SpendMonth] = Field(default_factory=list)
    this_month: List[ModelUsage] = Field(default_factory=list)
