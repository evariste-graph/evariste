"""Bodies for a project's hosted workspace, preview and test database."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from evariste.schemas.ask import RepoRevision


class WorkspaceRepoState(BaseModel):
    name: str
    sha: str = ""
    branch: str = ""
    dirty: bool = False
    history: List[RepoRevision] = Field(default_factory=list)


class PreviewApp(BaseModel):
    """One app of a running preview. Frontends have a ``url``; backends
    are reached through it, by the ``routes`` the scan found in them."""

    repo: str
    kind: str
    url: Optional[str] = None
    running: bool = True
    # Its port answers. Running but not ready: still installing or compiling.
    ready: bool = True
    # Compile/start failed while the process is still up (e.g. ``dotnet watch``
    # waiting after ``error CS…``). Not "starting" — show as failed and fix.
    failed: bool = False
    # The newest line of its log, for what it is doing while not ready.
    # When ``failed``, a short multi-line error summary.
    log: str = ""
    routes: int = 0
    branch: str = ""
    sha: str = ""
    # "phone": a mobile app. Flutter shows as its web build in a phone frame;
    # Expo runs natively and has a ``native_url`` instead of a ``url``.
    device: Optional[str] = None
    # ``exp://…``: opened by Expo Go on a phone (QR code) or by ``evariste sim``
    # in the iOS Simulator. Set once the tunnel is up.
    native_url: Optional[str] = None
    # The app's Expo SDK (``58.0.0``): the Expo Go build the simulator needs.
    sdk: Optional[str] = None


class WorkspaceState(BaseModel):
    branch: Optional[str] = None
    repos: List[WorkspaceRepoState] = Field(default_factory=list)
    preview_url: Optional[str] = None
    # Permanent public Live path ``/p/{preview_hash}/`` — stable across restarts.
    preview_hash: Optional[str] = None
    preview_running: bool = False
    # Why the last preview stopped, one ``repo: log line`` per app.
    preview_errors: List[str] = Field(default_factory=list)
    preview_apps: List[PreviewApp] = Field(default_factory=list)


class RepoBranchList(BaseModel):
    """One repo's branches. ``remote`` comes live from the remote's heads."""

    repo: str
    current: str = ""
    default: str = ""
    local: List[str] = Field(default_factory=list)
    remote: List[str] = Field(default_factory=list)


class BranchList(BaseModel):
    """``GET /projects/{id}/workspace/branches``."""

    repos: List[RepoBranchList] = Field(default_factory=list)


class GitCommit(BaseModel):
    sha: str
    subject: str = ""
    author: str = ""
    at: int = 0
    evariste: bool = False


class GitBranch(BaseModel):
    """A branch here, on the remote, or both. ``ahead``/``behind`` count
    commits only here / only on the remote."""

    name: str
    current: bool = False
    local: bool = False
    remote: bool = False
    ahead: int = 0
    behind: int = 0
    commits: List[GitCommit] = Field(default_factory=list)


class GitSide(BaseModel):
    """Where the graph or the preview stands in a repo. ``source`` is
    ``checkout`` when it was built from this checkout, ``import`` when it
    is the first scan of the default branch."""

    branch: str = ""
    sha: str = ""
    source: Literal["checkout", "import"] = "checkout"


class GitFile(BaseModel):
    """One uncommitted path. ``status`` is git's short code (``M``, ``??``, ``D``)."""

    path: str
    status: str


class RepoGit(BaseModel):
    repo: str
    current: str = ""
    default: str = ""
    sha: str = ""
    dirty: bool = False
    changes: List[GitFile] = Field(default_factory=list)
    fetched_at: Optional[float] = None
    branches: List[GitBranch] = Field(default_factory=list)
    graph: Optional[GitSide] = None
    preview: Optional[GitSide] = None
    # The branch the graph or Live is pinned to; ``None`` follows the chat.
    graph_pin: Optional[str] = None
    live_pin: Optional[str] = None


View = Literal["chat", "graph", "live"]


class GitState(BaseModel):
    """``GET /projects/{id}/git``: each repo's checkout, branches, and the
    versions the graph and the preview are on."""

    repos: List[RepoGit] = Field(default_factory=list)
    graph_version: Optional[str] = None
    # The graph is being redrawn from the branches it should show.
    graph_drawing: bool = False


class GitMove(BaseModel):
    """Switch to ``branch``, or pull when it is omitted. ``repo`` omitted
    means every repo; ``create`` makes the branch where it is missing.
    ``views`` says who moves: the chat's checkout, and the graph and Live
    (which then follow the chat). A view left out stays where it was."""

    branch: Optional[str] = None
    repo: Optional[str] = None
    create: bool = False
    views: List[View] = Field(default_factory=lambda: ["chat", "graph", "live"], min_length=1)


class GitCommitBody(BaseModel):
    """Commit uncommitted edits. ``repo`` omitted means every checkout."""

    message: str = Field(..., min_length=1, max_length=200)
    repo: Optional[str] = None


class GitRepoBody(BaseModel):
    """Push or discard. ``repo`` omitted means every checkout."""

    repo: Optional[str] = None


class GitView(BaseModel):
    """Point the graph or Live of one repo (or all) at ``branch``, or back
    at the chat's branch with ``branch`` omitted."""

    view: Literal["graph", "live"]
    branch: Optional[str] = None
    repo: Optional[str] = None


class GitMoveRepo(BaseModel):
    repo: str
    ok: bool
    message: str = ""
    branch: str = ""
    sha: str = ""


class GitCheck(BaseModel):
    """Évariste's check after a move: the graph before and after, and the
    frontend calls that no longer reach any route."""

    before: Optional[Dict[str, int]] = None
    after: Optional[Dict[str, int]] = None
    unmatched: int = 0
    new_unmatched: List[Dict[str, Any]] = Field(default_factory=list)
    version: Optional[str] = None


class GitMoveResult(BaseModel):
    repos: List[GitMoveRepo] = Field(default_factory=list)
    check: Optional[GitCheck] = None
    graph_rebuilt: bool = False
    preview_restarted: bool = False
    state: GitState


class FileList(BaseModel):
    """``GET /projects/{id}/workspace/files``: paths from the checkout root."""

    files: List[str] = Field(default_factory=list)


class RevertBody(BaseModel):
    repo: str
    sha: str


class RunAppsBody(BaseModel):
    """The repos whose apps Live starts, or restarts if they run."""

    repos: List[str] = Field(min_length=1, max_length=50)


class PushBody(BaseModel):
    repo: Optional[str] = None
    # Push the checkout's branch onto the default branch (fast-forward only).
    onto_default: bool = False


class TestTable(BaseModel):
    name: str
    model: str = ""
    columns: List[str] = Field(default_factory=list)
    rows: int = 0
    sample: List[Dict[str, Any]] = Field(default_factory=list)


class TestDbView(BaseModel):
    """``GET /projects/{id}/test-db`` — what previews run against.

    ``url`` is the generated SQLite file's URL. ``custom`` shows the
    team's variables with passwords masked; values never come back."""

    mode: Literal["generated", "custom"] = "generated"
    engine: Optional[str] = None
    url: Optional[str] = None
    built_at: Optional[int] = None
    tables: List[TestTable] = Field(default_factory=list)
    custom: Dict[str, str] = Field(default_factory=dict)
    env_names: List[str] = Field(default_factory=list)


DataKind = Literal["production", "test", "local", "generated"]


class DataSource(BaseModel):
    """One database a service points at. No credentials, ever."""

    service: str
    var: str
    file: str = ""
    engine: str = ""
    host: str = ""
    database: str = ""
    kind: DataKind = "production"
    # ``detected`` (guessed from the name and host) or ``brief`` (the team said so).
    source: Literal["detected", "brief"] = "detected"
    role: str = ""


class DataPlanRule(BaseModel):
    match: str
    kind: DataKind = "test"
    role: str = ""


class DataPlan(BaseModel):
    summary: str = ""
    sources: List[DataPlanRule] = Field(default_factory=list)
    accounts: str = ""
    migrations: Literal["ask", "allowed", "never"] = "ask"
    rules: List[str] = Field(default_factory=list)
    # True when production and test databases share one SQL server.
    same_instance: Optional[bool] = None
    # Which model read the brief (empty when keyword-only).
    read_with: str = ""


class DataEnvironmentView(BaseModel):
    """``GET /projects/{id}/data-environment``."""

    brief: str = ""
    plan: Optional[DataPlan] = None
    sources: List[DataSource] = Field(default_factory=list)
    mode: Literal["generated", "custom"] = "generated"
    generated_tables: int = 0
    generated_at: Optional[int] = None
    # Echo of plan.same_instance for the panel badge.
    same_instance: Optional[bool] = None


class DataEnvironmentUpdate(BaseModel):
    """Save the team's description. Prefer the chat's model (``model`` /
    ``provider`` / optional BYOK); without them the plan is keyword-only."""

    brief: str = Field(min_length=1, max_length=4000)
    provider: Optional[Literal["openai", "anthropic", "gemini"]] = None
    model: Optional[str] = Field(default=None, min_length=1, max_length=200)
    llm_api_key: Optional[str] = Field(default=None, min_length=8)
    # Manual overrides applied after the model/keyword read.
    same_instance: Optional[bool] = None
    patterns: Optional[List[DataPlanRule]] = None


DbEngine = Literal["sqlserver", "postgres", "mysql", "sqlite"]
DbPolicy = Literal["open", "approve", "read"]


class DbBinding(BaseModel):
    """``service`` (a repo) reads this database from the variable ``var``."""

    service: str
    var: str


class DatabaseView(BaseModel):
    """One named database. The connection string itself is never returned."""

    id: str
    name: str
    engine: DbEngine
    kind: Literal["production", "test"]
    policy: DbPolicy
    bindings: List[DbBinding] = Field(default_factory=list)
    notes: str = ""
    host: str = ""
    port: Optional[int] = None
    database: str = ""
    user: str = ""
    updated_at: int = 0


class DatabaseUpsert(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    # Required to create; left out to keep the sealed one on an edit.
    url: Optional[str] = Field(default=None, max_length=4000)
    engine: Optional[DbEngine] = None
    kind: Literal["production", "test"] = "test"
    policy: Optional[DbPolicy] = None
    bindings: List[DbBinding] = Field(default_factory=list)
    notes: str = Field(default="", max_length=2000)


class DbApprovalView(BaseModel):
    """A write or migration on a guarded database, as the chat card shows it."""

    id: str
    database_id: str
    database: str = ""
    kind: str = ""
    action: Literal["sql", "migrate"]
    payload: Dict[str, Any] = Field(default_factory=dict)
    sql: Optional[str] = None
    reason: str = ""
    status: Literal["pending", "approved", "rejected", "done", "failed"]
    result: Optional[Dict[str, Any]] = None
    requested_by: Optional[str] = None
    decided_by: Optional[str] = None
    created_at: int = 0
    decided_at: Optional[int] = None


class DatabasesView(BaseModel):
    """``GET /projects/{id}/databases``."""

    databases: List[DatabaseView] = Field(default_factory=list)
    services: List[str] = Field(default_factory=list)
    approvals: List[DbApprovalView] = Field(default_factory=list)


class DatabaseDiscoverItem(BaseModel):
    """A connection string already in Secrets — ready to seal as a named DB."""

    var: str
    service: str = ""
    engine: str = ""
    host: str = ""
    database: str = ""
    kind: Literal["production", "test", "local"] = "test"
    imported: bool = False
    suggested_name: str = ""


class DatabasesDiscoverView(BaseModel):
    items: List[DatabaseDiscoverItem] = Field(default_factory=list)


class DatabaseImportItem(BaseModel):
    var: str = Field(min_length=1, max_length=200)
    name: Optional[str] = Field(default=None, max_length=64)
    kind: Optional[Literal["production", "test"]] = None
    notes: str = Field(default="", max_length=2000)


class DatabaseImportBody(BaseModel):
    items: List[DatabaseImportItem] = Field(min_length=1, max_length=40)


class DatabaseCatalogsView(BaseModel):
    """Databases listed on the same SQL host as a sealed connection."""

    host: str = ""
    engine: str = ""
    databases: List[str] = Field(default_factory=list)


class DatabaseFromCatalog(BaseModel):
    """Seal another catalog on the same host, cloning credentials from ``database_id``."""

    catalog: str = Field(min_length=1, max_length=200)
    name: str = Field(min_length=1, max_length=64)
    kind: Literal["production", "test"] = "test"
    notes: str = Field(default="", max_length=2000)
    bindings: List[DbBinding] = Field(default_factory=list)


class SqlRun(BaseModel):
    sql: str = Field(min_length=1, max_length=200_000)
    # A write from the console on a guarded database: the person typing it confirmed.
    confirm: bool = False


class SqlResult(BaseModel):
    database: str
    status: Literal["ok", "approval_required"] = "ok"
    columns: List[str] = Field(default_factory=list)
    rows: List[List[Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    affected: int = 0
    ms: int = 0
    committed: bool = False
    approval_id: Optional[str] = None
    message: str = ""


class DbApprovalDecision(BaseModel):
    approve: bool


class TestDbUpdate(BaseModel):
    mode: Literal["generated", "custom"]
    env: Optional[Dict[str, str]] = None


class EnvironmentVar(BaseModel):
    """One env key a service declares. Value is masked; never read from disk."""

    name: str
    value: Optional[str] = None
    source: str
    is_set: bool = False
    # Human label for the Environment panel (e.g. ``Login DB``).
    label: str = ""
    # ``connection`` | ``url`` | ``secret`` | ``other`` — how to edit it.
    category: Literal["connection", "url", "secret", "other"] = "other"
    # When this URL still points at production: Live rewrites it onto this sibling.
    live_service: Optional[str] = None
    live_url: Optional[str] = None


class EnvironmentApp(BaseModel):
    """One repo: role + detected env vars for Live."""

    repo: str
    role: Literal["frontend", "backend", "mobile", "unknown"] = "unknown"
    kind: Optional[str] = None
    routes: List[str] = Field(default_factory=list)
    expected_keys: List[str] = Field(default_factory=list)
    missing_keys: List[str] = Field(default_factory=list)
    vars: List[EnvironmentVar] = Field(default_factory=list)
    # Hardcoded Live launch (Cursor-inferred + URL-tested), when known.
    launch_cmd: Optional[str] = None
    health_path: Optional[str] = None
    recipe_source: Optional[str] = None
    recipe_verified: bool = False


class RuntimeEntry(BaseModel):
    """One language row in Environment → Runtimes."""

    language: str
    label: str
    version: str
    detected: Optional[str] = None
    source: Literal["manual", "detected", "default"] = "default"
    options: List[str] = Field(default_factory=list)
    installed: bool = False
    present: bool = False


class RuntimesView(BaseModel):
    runtimes: List[RuntimeEntry] = Field(default_factory=list)


class RuntimesUpdate(BaseModel):
    """Manual version picks; empty string clears an override."""

    versions: Dict[str, str] = Field(default_factory=dict)


class EnvironmentVarsUpdate(BaseModel):
    """Set or clear sealed Live env keys (overrides appsettings / .env on disk)."""

    set: Dict[str, str] = Field(default_factory=dict)
    unset: List[str] = Field(default_factory=list)


class EnvironmentLink(BaseModel):
    """A front→back HTTP edge from the graph."""

    from_repo: str
    to_repo: str
    route: str


class EnvironmentView(BaseModel):
    """``GET /projects/{id}/environment`` — database + sealed vars per service."""

    mode: Literal["generated", "custom"] = "generated"
    engine: Optional[str] = None
    url: Optional[str] = None
    built_at: Optional[int] = None
    tables: List[TestTable] = Field(default_factory=list)
    custom: Dict[str, str] = Field(default_factory=dict)
    applied: Dict[str, str] = Field(default_factory=dict)
    applied_names: List[str] = Field(default_factory=list)
    apps: List[EnvironmentApp] = Field(default_factory=list)
    links: List[EnvironmentLink] = Field(default_factory=list)
    sources: List[str] = Field(default_factory=list)
    preview_restarted: bool = False
    # Auto-rewritten URL keys on this read (``["ApiBaseUrl → http://127.0.0.1:19001"]``).
    live_url_changes: List[str] = Field(default_factory=list)


class EnvironmentImport(BaseModel):
    """Paste a ``.env`` or ``appsettings.json``; values are sealed, never written to disk."""

    content: str
    format: Literal["auto", "env", "appsettings"] = "auto"
    merge: bool = True
