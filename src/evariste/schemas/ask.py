"""Request and response bodies of ``POST /user/projects/{id}/ask``."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

# agent edits; ask and plan only read; debug finds the cause, then fixes.
ChatMode = Literal["agent", "ask", "plan", "debug"]
READ_ONLY_MODES = ("ask", "plan")
_BRANCH = re.compile(r"[A-Za-z0-9._/-]{1,200}")


def valid_branch(name: str) -> str:
    """A git branch name that cannot read as an option or a range."""
    if not _BRANCH.fullmatch(name) or name.startswith(("-", "/")) or ".." in name or "//" in name:
        raise ValueError(f"not a branch name: {name!r}")
    return name


class AskMessage(BaseModel):
    """Single chat turn — ``role`` + ``content`` only.

    Shape-compatible with the ``messages`` field of
    :class:`.agent_gateway.AgentTurnRequest` so the proxy below is
    a one-line splat. We intentionally don't support ``tool_calls``
    on the frontend yet — that's a v2.
    """

    role: Literal["system", "user", "assistant"]
    content: str


class Attachment(BaseModel):
    """A file joined to the turn, from exactly one source: the checkout
    (``path``, read on the server), an upload (``file_id`` from
    ``POST /user/projects/{id}/files``), or inline text (``content``)."""

    name: str = Field(..., min_length=1, max_length=300)
    path: Optional[str] = Field(default=None, max_length=1000)
    file_id: Optional[str] = Field(default=None, pattern=r"^file_[0-9a-f]{16}$")
    content: Optional[str] = Field(default=None, max_length=200_000)

    @model_validator(mode="after")
    def _one_source(self) -> "Attachment":
        if sum(v is not None for v in (self.path, self.file_id, self.content)) != 1:
            raise ValueError("an attachment has one of path, file_id or content")
        return self


class AskRequest(BaseModel):
    """``POST /projects/{id}/ask`` body."""

    provider: Literal["openai", "anthropic", "gemini", "openrouter", "cursor"] = Field(
        ..., description="``cursor``: owner accounts on a server with ``CURSOR_API_KEY``.")
    model: str = Field(..., min_length=1, max_length=200)
    llm_api_key: Optional[str] = Field(
        default=None,
        min_length=8,
        description=(
            "BYOK. Forwarded to the vendor; never stored. Omit to use "
            "Évariste's hosted key (paid plans, billed per token)."
        ),
    )
    messages: List[AskMessage] = Field(..., min_length=1)
    reasoning: Literal["off", "low", "medium", "high"] = "off"
    temperature: Optional[float] = Field(default=None, ge=0, le=2)
    branch: Optional[str] = Field(
        default=None,
        pattern=r"^evariste/[A-Za-z0-9._-]{1,80}$",
        description=(
            "The conversation's branch from an earlier reply. Omit on "
            "the first turn: a new branch is cut from each repo's "
            "default branch."
        ),
    )
    repo_branches: Optional[Dict[str, str]] = Field(
        default=None,
        description=(
            "An existing branch per repo, by repo name; wins over "
            "``branch``. Omit both for a new ``evariste/…`` branch in "
            "every repo (agent and debug) or the current branches "
            "(ask and plan)."
        ),
    )
    mode: ChatMode = "agent"
    attachments: List[Attachment] = Field(default_factory=list, max_length=10)
    auto_model: bool = Field(
        default=True,
        description=(
            "Let the change map's local cost score pick the model: small and "
            "medium turns run on the provider's cheap model, hard turns on ``model``."
        ),
    )
    turn_id: Optional[str] = Field(
        default=None, pattern=r"^[A-Za-z0-9_-]{8,64}$",
        description=(
            "The browser's id for this turn. With it the turn is saved as it runs and "
            "keeps running if the request drops; read it back at "
            "``GET /projects/{id}/chat/turns/{turn_id}``."
        ),
    )
    chat_id: Optional[str] = Field(default=None, max_length=64)

    @field_validator("repo_branches")
    @classmethod
    def _branch_names(cls, value: Optional[Dict[str, str]]) -> Optional[Dict[str, str]]:
        return {repo: valid_branch(name) for repo, name in value.items()} if value else None


class FileChange(BaseModel):
    """One file the chat turn edited in the project checkout."""

    path: str
    additions: int = 0
    deletions: int = 0
    status: Literal["added", "modified", "deleted", "renamed"] = "modified"
    patch: str = ""


class RepoRevision(BaseModel):
    repo: str
    sha: str
    message: str = ""


class TurnRouting(BaseModel):
    """Which model ran the turn and the local score that chose it."""
    model: str
    tier: str = ""
    score: int = 0
    routed: bool = False


class AskResponse(BaseModel):
    reply: str
    mode: ChatMode = "agent"
    # Repos whose edits a read-only turn set aside with ``git stash``.
    stashed: List[str] = Field(default_factory=list)
    tool_rounds_used: int = 0
    finish_reason: str = "stop"
    branch: Optional[str] = None
    changes: List[FileChange] = Field(default_factory=list)
    tokens_saved: int = 0
    seconds_saved: int = 0
    revisions: List[RepoRevision] = Field(default_factory=list)
    snapshot_version: Optional[str] = None
    preview_url: Optional[str] = None
    routing: Optional[TurnRouting] = None
    # Front-to-back findings on what the turn touched (route with no fetch, …).
    checks: List[str] = Field(default_factory=list)


class ChatTurnState(BaseModel):
    """``GET /projects/{id}/chat/turns/{turn_id}``: a turn as saved so far."""

    id: str
    status: Literal["running", "done", "error", "interrupted", "cancelled"]
    question: str = ""
    chat_id: Optional[str] = None
    # The chat's trace items: thinking, text, step and status.
    trace: List[Dict[str, Any]] = Field(default_factory=list)
    response: Optional[AskResponse] = None
    error: Optional[str] = None
    created_at: int = 0
    updated_at: int = 0
