"""Pieces of a dashboard ask turn: LLM key choice, graph context, landing the
edits, hosted billing, savings and live progress events."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

from evariste.graph.model import Graph
from evariste.repositories import Store
from evariste.schemas.ask import READ_ONLY_MODES, AskMessage, AskRequest, Attachment
from evariste.schemas.graph_view import ProjectGraph
from evariste.services.errors import NotFound, PaymentRequired, ServiceError, Unavailable

if TYPE_CHECKING:
    from evariste.services.chat_files import Media

log = logging.getLogger(__name__)


# A safety net against a model that loops, not a budget: a real
# change can take dozens of reads and writes.
CHAT_TOOL_ROUNDS = 25
_MAX_LIT = 24  # node ids one activity event lights
# Functions first, so a busy file lights its functions before the module
# node uses up the cap.
_KIND_ORDER = {"function": 0, "class": 1, "endpoint": 2, "module": 3, "global": 4}
_READ_RULES = (
    "Work graph first, file second:\n"
    "- Find: recall, then seek. search (git grep) only for text the "
    "graph does not model: env names, config keys, strings, CSS.\n"
    "- Read: excerpt <id> for one symbol, trace for its call sites, "
    "links mode=impact for the blast radius. read_file with "
    "start_line/end_line around what you need. Never a whole file: "
    "it is re-sent every later step and blows the token budget.\n"
    "- Front and back: contracts scope=<router id prefix> for "
    "route paths, bodies and response fields before touching a "
    "fetch or a route.\n"
)
_WRITE_RULES = (
    "- Write: edit_file for existing files, write_file for new "
    "ones. Before a new symbol, anticipate with its file and name. "
    "After React edits, react_hooks on the changed file.\n"
    "Do not claim an edit unless the tool returned ok."
)
_MODE_RULES = {
    "agent": "",
    "ask": (
        "ASK MODE: read only. Answer from the graph and the files, citing "
        "file:line. Do not edit, create or delete files."
    ),
    "plan": (
        "PLAN MODE: read only; do not edit files. Write the plan the user "
        "approves before any code changes: the goal in one line; numbered "
        "steps, each naming the files and symbols (file:line) it touches; "
        "the blast radius from links mode=impact, and contracts for any "
        "route or fetch; risks and open questions; how to verify. Short "
        "enough to review in a minute."
    ),
    "debug": (
        "DEBUG MODE: find the root cause before changing code. Restate the "
        "symptom; list hypotheses; test each against the graph (trace, "
        "links, logs, streams) and the files; name the root cause with its "
        "evidence (file:line). Then make the smallest fix that removes the "
        "cause, not the symptom, and say how to verify it. If the evidence "
        "is not conclusive, say what to instrument instead of guessing."
    ),
}
_MAX_ATTACHED = 200_000  # characters read from one checkout file


def last_user_text(messages: Sequence[Any], default: Optional[str] = "") -> Optional[str]:
    return next((m.content for m in reversed(messages) if m.role == "user"), default)


@dataclass
class AskContext:
    """What the model sees of the project before its first tool call."""
    graph: Optional[Graph] = None
    version: Optional[str] = None
    annotations: List[Any] = field(default_factory=list)
    summary: str = ""
    # (node id, file, repo) over the whole graph, not the capped view, so
    # an edited file in a big repo still lights its nodes.
    file_index: List[Tuple[str, str, Optional[str]]] = field(default_factory=list)


def load_context(store: Store, tenant_id: str, project_id: str, project: Any) -> AskContext:
    """The project's graph (the self-scan for the example project, else its
    latest snapshot), its memory, and a text summary for the system prompt."""
    from evariste.services.example_project import resolve_view
    from evariste.services.project_graph import (
        example_stamp_root, filter_and_shape, memory_for_view, project_snapshot,
    )

    ctx = AskContext(summary=(f"No graph scan uploaded yet for tenant {tenant_id}. "
                              "Ask the user to run `evariste agent` on their checkout."))
    repo_tags = {r.name for r in store.repos.list_for_project(tenant_id, project_id)}
    example = resolve_view(project)
    if example is not None:
        ctx.graph, repo_tags, ctx.version = example
        ctx.annotations = memory_for_view(ctx.graph, stored=None, stamps_root=example_stamp_root())
    else:
        meta = project_snapshot(store, tenant_id, project_id, repo_tags)
        if meta is not None:
            ctx.graph = store.snapshots.load_graph(tenant_id, meta.version)
            ctx.version = meta.version
            if ctx.graph is not None:
                ctx.annotations = memory_for_view(
                    ctx.graph, stored=store.annotations.list(tenant_id, meta.version))
    if ctx.graph is not None:
        projected = filter_and_shape(ctx.graph, repo_tags, snapshot_version=ctx.version,
                                     annotations=ctx.annotations)
        ctx.summary = summarize_for_llm(project.name, projected)
        ordered = sorted((n for n in ctx.graph.nodes.values()
                          if n.file and (not repo_tags or n.repo in repo_tags)),
                         key=lambda n: _KIND_ORDER.get(n.kind, 9))
        ctx.file_index = [(n.id, n.file, n.repo) for n in ordered]
    return ctx


CARD_IN_PROMPT = 10000


@dataclass
class TurnPlan:
    """The change map run before the turn, and the model it picked."""
    card: str = ""
    tier: str = ""
    score: int = 0
    model: str = ""
    routed: bool = False
    shown_excerpts: List[Dict[str, Any]] = field(default_factory=list)


def plan_turn(ctx: AskContext, request: str, provider: str, chosen: str, *,
              auto_model: bool, available: Sequence[str] = ()) -> TurnPlan:
    """Ask the graph first: the budgeted change map for the system prompt and,
    with ``auto_model``, the model its local cost score picks. No model call;
    a failure leaves the turn on ``chosen`` with no card."""
    plan = TurnPlan(model=chosen)
    if ctx.graph is None or not request.strip():
        return plan
    try:
        from evariste.agent.recall import format_recall_card, recall

        payload = recall(request, graph=ctx.graph, stamps=ctx.annotations)
        plan.card = format_recall_card(
            payload, budget=CARD_IN_PROMPT, shown_out=plan.shown_excerpts,
        )
        cost = payload.get("plan") or {}
        plan.tier, plan.score = str(cost.get("tier") or ""), int(cost.get("score") or 0)
    except Exception:
        log.warning("change map before the turn failed", exc_info=True)
        return plan
    if auto_model and plan.tier:
        from evariste.agent.complexity import pick_model
        conf = cost.get("confidence")
        pick = pick_model(
            provider, chosen, plan.tier, available,
            confidence=float(conf) if conf is not None else None,
        )
        plan.model, plan.routed = pick["model"], pick["routed"]
    return plan


def system_prompt(summary: str, branch: Optional[str], mode: str = "agent",
                  change_map: str = "") -> str:
    """Project brief, the checkout rules when the turn has a checkout (no
    write rules in a read-only mode), then the mode's rules."""
    from evariste.agent.gps import GPS_MAPPED_RULE, GPS_RULE

    read_only = mode in READ_ONLY_MODES
    # A mapped turn already has the card: GPS_RULE's "call recall first"
    # is how Cursor then greps the whole repo on top of the map.
    rule = GPS_MAPPED_RULE if change_map else GPS_RULE
    text = ("You are the project assistant for Évariste. "
            f"{rule} "
            "Keep responses concise and cite file:line when you point at code. "
            "Do not paste source: a fenced block restates the sentence above it. "
            "Name the file and the lines. A few identifiers in backticks are enough. "
            "Paste a fence only when the user asked to see the code. "
            "When the user asks to commit, push, or push to main/production alongside "
            "checking or editing code/data, do the code/data check or edit first; "
            "Évariste automatically commits and executes the requested push right after "
            "your turn, so never tell the user that you cannot commit or push.\n\n"
            f"PROJECT CONTEXT:\n{summary}")
    if branch is not None:
        text += (f"\n\nCHECKOUT: a real clone on branch `{branch}`; paths "
                 "are relative to the checkout root, one folder per repo. Each "
                 "repo keeps its own git history; the user reverts and pushes.\n"
                 + _READ_RULES + ("" if read_only else _WRITE_RULES))
    if change_map:
        text += ("\n\nCHANGE MAP (Évariste ran recall on this request before the turn; "
                 "start from these places and their 'can break' lists. Do not recall "
                 "again. Do not grep. Do not read a whole file.):\n" + change_map)
    if _MODE_RULES[mode]:
        text += f"\n\n{_MODE_RULES[mode]}"
    return text


def with_attachments(messages: Sequence[AskMessage], attachments: Sequence[Attachment],
                     session: Any, store: Optional[Store] = None,
                     tenant_id: Optional[str] = None) -> Tuple[List[AskMessage], List["Media"]]:
    """The turn's messages with the joined text files appended to the last
    one, and the uploaded images and PDFs that go to the model beside it.
    Checkout files are read now, on the branch the turn runs on."""
    out = list(messages)
    if not attachments:
        return out, []
    from evariste.agent.coding import _safe_path
    from evariste.services.chat_files import load_turn_files

    uploads = [(a.file_id, a.name) for a in attachments if a.file_id is not None]
    texts, media = (load_turn_files(store, tenant_id, uploads)
                    if uploads and store is not None and tenant_id is not None else ({}, []))
    blocks = []
    for item in attachments:
        if item.file_id is not None:
            if item.file_id in texts:
                blocks.append(f'<file name="{item.name}">\n{texts[item.file_id]}\n</file>')
            continue
        text = item.content
        if item.path is not None:
            if session is None:
                raise Unavailable(f"{item.path}: project files need the checkout.")
            try:
                path = _safe_path(session.root, item.path)
            except ValueError:
                raise ServiceError(f"{item.path}: outside the checkout.") from None
            if not path.is_file():
                raise NotFound(f"{item.path}: no such file in the checkout.")
            text = path.read_text(encoding="utf-8", errors="replace")[:_MAX_ATTACHED]
        blocks.append(f'<file name="{item.path or item.name}">\n{text}\n</file>')
    blocks += [f'<file name="{m.name}" kind="{m.kind}">attached beside this message</file>'
               for m in media]
    last = out[-1]
    out[-1] = AskMessage(role=last.role,
                         content=f"{last.content}\n\nATTACHED FILES:\n" + "\n".join(blocks))
    return out, media


def _checkout(session: Any) -> List[Tuple[str, str]]:
    """(repo name, its folder in the checkout): a path lights only its repo's nodes."""
    return [(r.name, r.path.name) for r in session.repos]


_GRAPH_ARG_KEYS = ("id", "node", "node_id", "symbol", "target", "source", "start")


def graph_tool_names() -> frozenset:
    from evariste.mcp.registry import TOOLS
    return frozenset(t.name for t in TOOLS)


class Lighter:
    """Publish what the agent is touching so the map lights it: a file it
    reads or edits lights that file's nodes, a graph tool lights the
    symbol it was asked about."""

    def __init__(self, session: Any, tenant_id: str, project_id: str, ctx: AskContext) -> None:
        self._session, self._ctx = session, ctx
        self._key = (tenant_id, project_id)
        self._checkout = _checkout(session)

    def file(self, tool: str, path: str) -> None:
        from evariste.services.activity import BUS, nodes_for_path
        BUS.publish(*self._key, {
            "type": "edit" if tool in ("write_file", "edit_file") else "focus",
            "tool": tool,
            "path": path,
            "node_ids": nodes_for_path(self._ctx.file_index, path, self._checkout),
            "branch": self._session.branch,
        })

    def graph(self, tool: str, args: Any) -> None:
        from evariste.services.activity import BUS
        nodes = getattr(self._ctx.graph, "nodes", None) or {}
        ids = []
        if isinstance(args, dict):
            for key in _GRAPH_ARG_KEYS:
                val = args.get(key)
                if isinstance(val, str) and val in nodes:
                    ids.append(val)
        label = args.get("label") if isinstance(args, dict) and tool == "annotate" else None
        BUS.publish(*self._key, {
            "type": "focus",
            "tool": tool,
            "path": ids[0] if ids else "",
            "node_ids": ids,
            "branch": self._session.branch,
            "via": "evariste",
            "label": label if isinstance(label, str) else None,
        })


def file_tool_runner(session: Any, tenant_id: str, project_id: str, ctx: AskContext,
                     read_only: bool = False) -> Optional[Callable[[str, Dict[str, Any]], Any]]:
    """Run the model's file tools in the checkout, lighting each touched file's
    nodes on the project socket; a graph tool lights the symbol it names and
    falls through. None when the turn has no checkout; a read-only turn's
    writes are refused."""
    if session is None:
        return None
    from evariste.services.apply_session import FILE_TOOL_NAMES, exec_apply_tool

    light = Lighter(session, tenant_id, project_id, ctx)
    graph_tools = graph_tool_names()

    def run(name: str, args: Dict[str, Any]) -> Any:
        if read_only and name in ("write_file", "edit_file"):
            return json.dumps({"error": "read-only mode: files are not edited this turn"})
        if name not in FILE_TOOL_NAMES and name in graph_tools:
            light.graph(name, args)
        return exec_apply_tool(session, name, args, on_work=light.file)

    return run


@dataclass
class Landed:
    """What an edit turn left behind."""
    changes: List[dict] = field(default_factory=list)
    revisions: List[dict] = field(default_factory=list)
    version: Optional[str] = None
    node_ids: List[str] = field(default_factory=list)
    # Front-to-back findings on the touched nodes, from the graph after the rescan.
    checks: List[str] = field(default_factory=list)


def _changed_by_repo(session: Any, changes: Sequence[Dict[str, Any]]) -> Dict[str, List[str]]:
    """Map ``repo.name → [rel_path, ...]`` from ``collect_changes`` rows."""
    out: Dict[str, List[str]] = {r.name: [] for r in getattr(session, "repos", ()) or ()}
    multi = len(out) > 1
    for row in changes:
        raw = str(row.get("path") or "").lstrip("./")
        if not raw:
            continue
        if multi:
            for r in session.repos:
                prefix = f"{r.name}/"
                if raw.startswith(prefix):
                    out.setdefault(r.name, []).append(raw[len(prefix):])
                    break
        elif session.repos:
            out.setdefault(session.repos[0].name, []).append(raw)
    return out


def _finish_land_rescan(
    session: Any,
    store: Store,
    tenant_id: str,
    project_id: str,
    ctx: AskContext,
    landed: Landed,
    touched: List[str],
    note: str,
) -> None:
    """Rescan changed files, stamp verified memory, notify BUS, and start Live."""
    from evariste.core.telemetry import span
    from evariste.services.activity import BUS
    from evariste.services.repo_workspace import rescan_workspace

    after, appeared, by_repo = ctx.graph, [], {}
    try:
        by_repo = _changed_by_repo(session, landed.changes)
        with span("evariste.ask", "rescan_workspace", incremental=bool(by_repo)):
            try:
                meta, after = rescan_workspace(
                    session, store, tenant_id, before=ctx.graph, changed_files=by_repo,
                )
            except TypeError:
                # Test doubles for rescan_workspace may not accept ``changed_files``.
                meta, after = rescan_workspace(session, store, tenant_id, before=ctx.graph)
        landed.version = getattr(meta, "version", None) or landed.version
        for rev in landed.revisions:
            if rev.get("repo") and rev.get("sha") and landed.version:
                try:
                    store.revisions.put(
                        tenant_id, project_id, rev["repo"], rev["sha"],
                        rev.get("message") or "", landed.version,
                    )
                except Exception:
                    pass
        before_ids = set(ctx.graph.nodes) if ctx.graph is not None else set()
        if after is not None:
            appeared = [{"id": n.id, "kind": n.kind, "parent": n.parent, "file": n.file}
                        for n in after.nodes.values() if n.id not in before_ids][:_MAX_LIT]
    except Exception:
        log.exception("rescan after ask failed for %s", project_id)
        appeared = []

    landed.node_ids = [row["id"] for row in appeared] or touched[:_MAX_LIT]
    if (after or ctx.graph) is not None:
        from evariste.agent.complexity import landed_checks
        try:
            landed.checks = landed_checks(
                after or ctx.graph, list(dict.fromkeys(touched + landed.node_ids)),
            )
        except Exception:
            log.warning("landed checks failed for %s", project_id, exc_info=True)
    stamped = 0
    if landed.node_ids and note:
        stamped = _stamp_verified(
            store, tenant_id, project_id, session, landed.node_ids, note,
            version=landed.version or ctx.version, graph=after or ctx.graph,
        )
    try:
        from evariste.services.preview import current, routes_by_repo, sync_after_edit
        from evariste.services.test_database import preview_env
        from evariste.services.views import labels, paths, start_live

        # Sync any pinned Live worktree first so running dev servers see new commits.
        paths(session, "live")
        was_running = current(tenant_id, project_id) is not None
        live_graph = after or ctx.graph
        start_live(session, store, tenant_id, project_id, live_graph)
        if was_running:
            sync_after_edit(
                tenant_id, project_id,
                changed_files=by_repo,
                routes=routes_by_repo(live_graph),
                branches=labels(session, "live"),
                env=preview_env(store, tenant_id, project_id),
            )
    except Exception:
        log.warning("auto-start preview failed for %s", project_id, exc_info=True)
    BUS.publish(tenant_id, project_id, {
        "type": "done",
        "tool": "diff",
        "path": "",
        "node_ids": landed.node_ids,
        "appeared": appeared,
        "verified": stamped,
        "branch": session.branch if landed.changes else None,
        "version": landed.version,
    })


def land_changes(session: Any, store: Store, tenant_id: str, project_id: str,
                 ctx: AskContext, messages: Sequence[Any]) -> Landed:
    """After a turn: commit immediately and return so `/ask` answers without
    waiting on the rescan. Persistent workspaces rescan incrementally in a
    background thread; ephemeral test sessions finish inline."""
    landed = Landed(version=ctx.version)
    if session is None:
        return landed
    from evariste.services.activity import BUS, nodes_for_path
    from evariste.services.apply_session import collect_changes

    landed.changes = collect_changes(session)
    touched = [nid for row in landed.changes for nid in nodes_for_path(
        ctx.file_index, str(row.get("path") or ""), _checkout(session))]
    landed.node_ids = touched[:_MAX_LIT]
    note = next((m.content.strip() for m in reversed(messages)
                 if m.role == "user" and m.content.strip()), "")
    if not landed.changes:
        if landed.node_ids and note:
            stamped = _stamp_verified(store, tenant_id, project_id, session, landed.node_ids, note,
                                      version=landed.version or ctx.version, graph=ctx.graph)
        else:
            stamped = 0
        BUS.publish(tenant_id, project_id, {
            "type": "done",
            "tool": "diff",
            "path": "",
            "node_ids": landed.node_ids,
            "appeared": [],
            "verified": stamped,
            "branch": None,
            "version": landed.version,
        })
        return landed

    try:
        from evariste.services.repo_workspace import commit_session

        landed.revisions = commit_session(session, session.note, store=store,
                                          snapshot_version=landed.version)
    except Exception:
        log.exception("commit after ask failed for %s", project_id)
        landed.revisions = []

    if getattr(session, "persistent", False):
        import threading
        threading.Thread(
            target=_finish_land_rescan,
            args=(session, store, tenant_id, project_id, ctx, landed, touched, note),
            name=f"land-rescan-{project_id}",
            daemon=True,
        ).start()
        return landed

    _finish_land_rescan(session, store, tenant_id, project_id, ctx, landed, touched, note)
    return landed


def _stamp_verified(store: Store, tenant_id: str, project_id: str, session: Any,
                    node_ids: List[str], note: str, *, version: Optional[str],
                    graph: Optional[Graph]) -> int:
    """Verified stamps on the landed nodes, in the snapshot and in each repo
    of the checkout, so CLI recall sees dashboard memory without ``enable``.
    Returns how many stamps were saved."""
    if not version:
        return 0
    try:
        from evariste.agent.recall import save_local_stamps, stamp_verified

        anns = stamp_verified(node_ids, notes=note, graph=graph)
        if not anns:
            return 0
        store.annotations.put(tenant_id, version, anns)
        for repo in session.repos:
            try:
                save_local_stamps(repo.path, anns)
            except OSError:
                continue
        return len(anns)
    except Exception:
        log.warning("verified stamp after ask failed for %s", project_id, exc_info=True)
        return 0


def usd_saved(model: str, once: int, resent: int) -> Optional[float]:
    """The spared tokens at ``model``'s input price: the first read written to
    the cache, each re-send read from it. None for a model with no price."""
    from evariste.services.pricing import CACHE_READ_RATE, CACHE_WRITE_RATE, price_for

    pair = price_for(model)
    if pair is None or (once <= 0 and resent <= 0):
        return None
    return round((once * CACHE_WRITE_RATE + resent * CACHE_READ_RATE) * pair[0] / 1_000_000, 4)


def record_turn(store: Store, tenant_id: str, user_id: Optional[str], project_id: str,
                body: AskRequest, tool_log: List[dict], usage_log: List[dict],
                graph: Optional[Graph], landed: Landed, tool_rounds: int,
                estimate: bool = False) -> Dict[str, Any]:
    """Credit the tokens and time the graph saved, log the turn and audit it.
    ``estimate``: the provider gave no per-request token counts (Cursor).
    Returns the savings."""
    from evariste.analysis.savings import credit_turn

    saved = credit_turn(tool_log, graph, usage_log, estimate=estimate)
    usd = usd_saved(body.model, saved["once_tokens"], saved["resent_tokens"])
    if usd is not None:
        saved["detail"]["usd_saved"] = usd
    if saved["tool_calls"]:
        store.savings.add_turn(tenant_id, project_id, tokens_saved=saved["tokens_saved"],
                               seconds_saved=saved["seconds_saved"],
                               tool_calls=saved["tool_calls"])
    if saved["tool_calls"] or landed.changes:
        tools: Dict[str, int] = {}
        for call in tool_log:
            name = str(call.get("name") or "")
            if name:
                tools[name] = tools.get(name, 0) + 1
        try:
            store.savings.log(
                tenant_id, project_id,
                tokens_saved=saved["tokens_saved"], seconds_saved=saved["seconds_saved"],
                tool_calls=saved["tool_calls"], tools=tools,
                question=last_user_text(body.messages, None), model=body.model,
                files_changed=len(landed.changes), nodes_touched=len(landed.node_ids),
                snapshot_version=landed.version, detail=saved.get("detail"),
            )
        except Exception:
            log.warning("savings log failed for %s", project_id, exc_info=True)
    store.audit.record(
        tenant_id=tenant_id, user_id=user_id, event="project.ask",
        metadata={
            "project_id": project_id,
            "provider": body.provider,
            "model": body.model,
            "tool_rounds": tool_rounds,
            "tokens_saved": saved["tokens_saved"],
            "seconds_saved": saved["seconds_saved"],
            "graph_calls": saved["tool_calls"],
        },
    )
    return saved


def resolve_llm_key(body: AskRequest, tenant_id: str, store: Store) -> Tuple[str, bool]:
    """The key for this turn and whether it came from the server environment."""
    del tenant_id, store
    if body.llm_api_key:
        return body.llm_api_key, False
    from evariste.services.pricing import hosted_key

    key = hosted_key(body.provider)
    if key is None:
        raise Unavailable(f"No {body.provider} API key configured. Provide your own key under Keys.")
    return key, True


def log_turn_usage(
    store: Store, tenant_id: str, project_id: str,
    body: AskRequest, usage_log: List[dict], *, source: str,
) -> None:
    """Record a turn's token usage."""
    from evariste.services.pricing import turn_cost

    if not usage_log:
        return
    t_in, t_out, cost = turn_cost(body.model, usage_log)
    try:
        with store.transaction():
            store.llm_usage.log(
                tenant_id, project_id=project_id,
                provider=body.provider, model=body.model, source=source,
                input_tokens=t_in, output_tokens=t_out,
                cost_usd=cost, billed_usd=0.0,
            )
    except Exception:
        log.exception("llm usage ledger failed for %s", project_id)


def bill_hosted_turn(
    store: Store, tenant_id: str, project_id: str,
    body: AskRequest, usage_log: List[dict],
) -> None:
    log_turn_usage(store, tenant_id, project_id, body, usage_log, source="hosted")


class LiveTurn:
    """Relay a turn to the project socket as ``type: chat`` events.

    Token deltas are joined into about a frame of text. Larger pieces
    would arrive as a jump; holding them longer would leave a pause.
    The chat paints one frame at a time and spreads a real burst over
    the next few frames.
    """

    FLUSH_CHARS = 6
    FLUSH_S = 0.015

    def __init__(self, tenant_id: str, project_id: str,
                 trace: Optional[List[Dict[str, Any]]] = None) -> None:
        self._key = (tenant_id, project_id)
        # What the chat shows so far, item for item, saved for a reload.
        self.trace: List[Dict[str, Any]] = trace if trace is not None else []
        self._kind: Optional[str] = None
        self._buf: List[str] = []
        self._size = 0
        self._last = time.monotonic()
        self._graph_tools = graph_tool_names()

    def event(self, ev: Dict[str, Any]) -> None:
        kind = ev.get("type")
        if kind in ("thinking", "text"):
            if kind != self._kind:
                self.flush()
                self._kind = kind
            self._buf.append(str(ev.get("text") or ""))
            self._size += len(self._buf[-1])
            if self._size >= self.FLUSH_CHARS or time.monotonic() - self._last >= self.FLUSH_S:
                self.flush()
            return
        self.flush()
        if kind == "step" and "evariste" not in ev:
            ev = {**ev, "evariste": ev.get("tool") in self._graph_tools}
        self._publish({**ev, "kind": kind, "type": "chat"})

    def status(self, text: str) -> None:
        """What the turn is doing before and around the model's own stream."""
        self.flush()
        self._kind = None
        self._publish({"type": "chat", "kind": "status", "text": text})

    def flush(self) -> None:
        if self._buf and self._kind:
            self._publish({"type": "chat", "kind": self._kind, "text": "".join(self._buf)})
        self._buf, self._size = [], 0
        self._last = time.monotonic()

    def _publish(self, ev: Dict[str, Any]) -> None:
        from evariste.services.activity import BUS
        self._keep(ev)
        BUS.publish(*self._key, ev)

    def _keep(self, ev: Dict[str, Any]) -> None:
        """Fold an event into ``trace`` the way the chat folds it on screen."""
        kind, last = ev.get("kind"), (self.trace[-1] if self.trace else None)
        if kind == "step":
            self.trace.append({"kind": "step", "tool": ev.get("tool"),
                               "target": ev.get("target"), "evariste": ev.get("evariste")})
        elif kind == "status":
            if last and last["kind"] == "status":
                self.trace.pop()
            self.trace.append({"kind": "status", "text": ev.get("text", "")})
        elif kind in ("thinking", "text"):
            if last and last["kind"] == kind:
                last["text"] += ev.get("text", "")
            else:
                self.trace.append({"kind": kind, "text": ev.get("text", "")})


def summarize_for_llm(project_name: str, g: ProjectGraph) -> str:
    """Compact text block describing the project graph.

    Hand-written (vs. json.dumps) so it fits the LLM's "I see
    structure" prior. 300-500 tokens for a typical project.
    """
    lines: List[str] = []
    lines.append(f"Project: {project_name}")
    lines.append(f"Snapshot version: {g.version or '(none yet)'}")
    lines.append(f"Repos attached: {', '.join(g.repos) or '(none)'}")
    lines.append(f"Endpoints: {g.endpoint_count}")
    lines.append(f"Cross-repo edges: {g.cross_repo_edge_count}")
    # List the endpoints — this is usually the first thing anyone
    # asks about ("what routes does this project expose").
    endpoints = [
        n for n in g.nodes
        if n.kind == "endpoint" and n.route
    ][:40]
    if endpoints:
        lines.append("")
        lines.append("Endpoints (first 40):")
        for n in endpoints:
            tag = f"[{n.repo}] " if n.repo else ""
            lines.append(f"  {tag}{n.route}  ({n.id})")
    return "\n".join(lines)
