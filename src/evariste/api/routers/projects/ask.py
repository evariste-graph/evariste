"""``POST /user/projects/{id}/ask`` (one agent turn) and the live activity socket."""

from __future__ import annotations

import asyncio
import logging
from typing import List, Optional, Tuple

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    WebSocket,
    WebSocketDisconnect,
)

from evariste.api.deps import _get_store, _user_dep
from evariste.auth.tenancy import Tenant
from evariste.repositories import Store
from evariste.schemas.ask import (
    READ_ONLY_MODES, AskRequest, AskResponse, ChatTurnState, FileChange, RepoRevision,
    TurnRouting,
)
from evariste.services.activity import project_stream
from evariste.services.chat_turns import TurnRecord, active_turns, cancel_turn, detached, state_of
from evariste.services.errors import Unavailable
from evariste.services.project_ask import (
    CHAT_TOOL_ROUNDS,
    Lighter,
    LiveTurn,
    log_turn_usage,
    file_tool_runner,
    land_changes,
    last_user_text,
    load_context,
    plan_turn,
    record_turn,
    resolve_llm_key,
    system_prompt,
    with_attachments,
)

log = logging.getLogger(__name__)

# Module-level router — see sibling modules for the rationale.
router = APIRouter(prefix="/user", tags=["user"])


@router.post("/projects/{project_id}/ask", response_model=AskResponse)
async def ask_project(
    project_id: str,
    body: AskRequest,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> AskResponse:
    """One agent turn on this project: the graph brief as system context,
    the graph tools, and file tools in a fresh checkout branch.

    With ``turn_id`` the turn is saved as it runs and finishes even if
    this request drops (a reload, a closed tab).

    A user's own LLM key is forwarded to the provider and never stored.
    """
    if not body.turn_id:
        return await _ask(project_id, body, auth, store, None)
    tenant, _ = auth
    if await asyncio.to_thread(store.projects.get, tenant.id, project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    record = TurnRecord(store, tenant.id, project_id, body.turn_id, body.chat_id,
                        last_user_text(body.messages) or "")
    if not await asyncio.to_thread(record.start):
        raise HTTPException(status_code=409, detail="This turn was already sent.")
    try:
        return await detached(record, _ask(project_id, body, auth, store, record))
    except asyncio.CancelledError:
        if record.cancelled:
            raise HTTPException(status_code=409, detail="Stopped by user.")
        raise


def _turn_state(row) -> ChatTurnState:
    return ChatTurnState(
        id=row.id,
        status=row.status,
        question=row.question,
        chat_id=row.chat_id,
        trace=row.trace or [],
        response=row.response,
        error=row.error,
        created_at=row.created_at or 0,
        updated_at=row.updated_at or 0,
    )


@router.get("/projects/{project_id}/chat/turns", response_model=List[ChatTurnState])
def list_chat_turns(
    project_id: str,
    limit: int = Query(100, ge=1, le=200),
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> List[ChatTurnState]:
    """Recent turns for this project so any device or reloaded tab can restore
    full conversation history and pick up running jobs."""
    tenant, _ = auth
    rows = active_turns(store, tenant.id, project_id, limit=limit)
    return [_turn_state(row) for row in rows]


@router.get("/projects/{project_id}/chat/turns/{turn_id}", response_model=ChatTurnState)
def get_chat_turn(
    project_id: str,
    turn_id: str,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> ChatTurnState:
    """A turn as saved so far: its trace while it runs, its answer once done."""
    tenant, _ = auth
    row = state_of(store, tenant.id, project_id, turn_id)
    if row is None:
        raise HTTPException(status_code=404, detail="turn not found")
    return _turn_state(row)


@router.post("/projects/{project_id}/chat/turns/{turn_id}/cancel", response_model=ChatTurnState)
async def cancel_chat_turn(
    project_id: str,
    turn_id: str,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> ChatTurnState:
    """Stop a running chat turn cleanly and return its updated state."""
    tenant, _ = auth
    row = await asyncio.to_thread(cancel_turn, store, tenant.id, project_id, turn_id)
    if row is None:
        raise HTTPException(status_code=404, detail="turn not found")
    return _turn_state(row)


async def _ask(
    project_id: str,
    body: AskRequest,
    auth: Tuple[Tenant, Optional[str]],
    store: Store,
    record: Optional[TurnRecord],
) -> AskResponse:
    from evariste.api.routers.agent_gateway import AgentTurnRequest, run_agent_turn
    from evariste.api.routers.agent_gateway import ChatMessage as GwChatMessage
    from evariste.core.telemetry import span
    from evariste.services.apply_session import (
        FILE_TOOL_SPECS, READ_TOOL_SPECS, close_apply_session, open_apply_session,
    )
    from evariste.services.events import EventStore
    from evariste.services.graph_cache import GraphCache
    from evariste.services.preview import current as preview_current
    from evariste.services.repo_workspace import new_branch_name, stash_changes

    tenant, user_id = auth
    project = store.projects.get(tenant.id, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    from evariste.services.teams import require_branch, require_project_access
    access = require_project_access(store, tenant.id, user_id, project_id,
                                    "write" if body.mode not in READ_ONLY_MODES else "read")
    for asked in [body.branch, *(body.repo_branches or {}).values()]:
        require_branch(access, asked)
    off = asyncio.to_thread
    command = await off(_command_reply, body, store, tenant.id, user_id, project_id)
    if command is not None:
        return command
    live = LiveTurn(tenant.id, project_id, trace=record.trace if record else None)
    live.status("Reading the project's graph")
    with span("evariste.ask", "load_context", project_id=project_id):
        ctx = await off(load_context, store, tenant.id, project_id, project)
    live.status("Mapping the request on the graph")
    with span("evariste.ask", "plan_turn", provider=body.provider, model=body.model):
        turn_plan = await off(lambda: plan_turn(
            ctx, last_user_text(body.messages) or "", body.provider, body.model,
            auto_model=body.auto_model, available=()))
    if turn_plan.model != body.model:
        body = body.model_copy(update={"model": turn_plan.model})
    llm_key, hosted = await off(resolve_llm_key, body, tenant.id, store)
    read_only = body.mode in READ_ONLY_MODES
    branch = None if body.repo_branches else (
        body.branch or (None if read_only else new_branch_name(last_user_text(body.messages))))
    require_branch(access, branch)
    live.status(f"Opening the checkout on {branch}" if branch else "Opening the checkout")
    with span("evariste.ask", "open_apply_session", branch=branch):
        session = await off(lambda: open_apply_session(
            tenant_id=tenant.id, project_id=project_id, store=store,
            branch=branch, repo_branches=body.repo_branches))
    if session is not None:
        session.note = last_user_text(body.messages, "edit")
    system = system_prompt(ctx.summary, session.branch if session else None, body.mode,
                           change_map=turn_plan.card)
    from evariste.services import databases as project_dbs
    from evariste.services.data_environment import prompt_block
    from evariste.services.project_tools import (
        chain, project_tool_runner, project_tool_specs,
    )
    for block in (prompt_block(store, tenant.id, project_id),
                  await off(project_dbs.prompt_block, store, tenant.id, project_id)):
        if block:
            system += f"\n\n{block}"
    project_tools = project_tool_runner(store, tenant.id, project_id, session, user_id, read_only)
    live.status(f"{turn_plan.tier.capitalize()} change mapped · asking {body.model}")
    tool_log: List[dict] = []
    usage_log: List[dict] = []
    stashed: List[str] = []
    try:
        messages, media = await off(with_attachments, body.messages, body.attachments, session,
                                    store, tenant.id)
        turn_req = AgentTurnRequest(
            provider=body.provider,
            model=body.model,
            llm_api_key=llm_key,
            messages=[GwChatMessage(role=m.role, content=m.content) for m in messages[:-1]]
            + [GwChatMessage(role=messages[-1].role, content=messages[-1].content,
                             media=[m.wire() for m in media] or None)],
            max_tool_rounds=CHAT_TOOL_ROUNDS,
            reasoning=body.reasoning,
            temperature=body.temperature,
        )
        with span("evariste.ask", "run_agent_turn", provider=body.provider, model=body.model):
            turn_resp = await run_agent_turn(
                turn_req,
                tenant_id=tenant.id,
                store=store,
                cache=GraphCache(),
                events=EventStore(),
                extra_system=system,
                extra_tool_specs=([] if session is None
                                  else READ_TOOL_SPECS if read_only else FILE_TOOL_SPECS)
                + project_tool_specs(read_only, checkout=session is not None),
                active_graph=ctx.graph,
                annotations=ctx.annotations,
                stream=project_stream(project_id),
                local_exec=chain(project_tools,
                                 file_tool_runner(session, tenant.id, project_id, ctx, read_only)),
                tool_log=tool_log,
                usage_log=usage_log,
                on_event=live.event,
                mapped=bool(turn_plan.card),
                initial_shown=turn_plan.shown_excerpts,
            )
        reply = turn_resp.message.content or ""
        rounds, finish = turn_resp.tool_rounds_used, turn_resp.finish_reason
        live.flush()
        if read_only and session is not None:
            stashed = await off(stash_changes, session,
                                f"Évariste {body.mode} turn: {session.note}"[:120])
        if session is not None and not read_only:
            live.status("Committing changes")
        with span("evariste.ask", "land_changes"):
            landed = await off(land_changes, session, store, tenant.id, project_id, ctx, body.messages)
        if not read_only:
            from evariste.services import chat_commands
            from evariste.services.repo_workspace import ensure_workspace
            repo_names = [r.name for r in store.repos.list_for_project(tenant.id, project_id)]
            push_cmd = chat_commands.requested_push_command(
                last_user_text(body.messages) or "", repo_names,
            )
            if push_cmd is not None:
                live.status(
                    "Pushing to main" if push_cmd.action == "push_main" else "Pushing branches"
                )
                try:
                    ws = await off(
                        lambda: ensure_workspace(
                            tenant_id=tenant.id, project_id=project_id, store=store,
                        )
                    )
                    if ws is not None:
                        push_note = await off(
                            lambda: chat_commands.run(
                                push_cmd,
                                store=store,
                                tenant_id=tenant.id,
                                user_id=user_id,
                                project_id=project_id,
                                access=access,
                                session=ws,
                            )
                        )
                        if push_note:
                            reply = f"{reply.rstrip()}\n\n{push_note}".strip()
                except Exception as exc:
                    reply = f"{reply.rstrip()}\n\nPush failed: {exc}".strip()
    finally:
        live.flush()
        await off(close_apply_session, session)
        await off(log_turn_usage, store, tenant.id, project_id, body, usage_log,
                  source="hosted" if hosted else "byok")

    saved = await off(record_turn, store, tenant.id, user_id, project_id, body, tool_log,
                      usage_log, ctx.graph, landed, rounds,
                      estimate=False)
    live_preview = preview_current(tenant.id, project_id) is not None
    from evariste.services.views import _live_public_base
    return AskResponse(
        reply=reply,
        mode=body.mode,
        stashed=stashed,
        tool_rounds_used=rounds,
        finish_reason=finish,
        branch=session.branch if session is not None else None,
        changes=[FileChange(**row) for row in landed.changes],
        tokens_saved=saved["tokens_saved"],
        seconds_saved=saved["seconds_saved"],
        revisions=[RepoRevision(**row) for row in landed.revisions],
        snapshot_version=landed.version,
        preview_url=_live_public_base(store, tenant.id, project_id) if live_preview else None,
        routing=TurnRouting(model=body.model, tier=turn_plan.tier, score=turn_plan.score,
                            routed=turn_plan.routed),
        checks=landed.checks,
    )


def _command_reply(body: AskRequest, store: Store, tenant_id: str, user_id: Optional[str],
                   project_id: str) -> Optional[AskResponse]:
    """Push or preview asked in plain words runs here, like its button:
    no model, no change map. ``None`` when the message is a turn."""
    from evariste.services import chat_commands
    from evariste.services.preview import current as preview_current
    from evariste.services.repo_workspace import ensure_workspace
    from evariste.services.teams import require_project_access

    if body.attachments:
        return None
    repos = [r.name for r in store.repos.list_for_project(tenant_id, project_id)]
    cmd = chat_commands.parse(last_user_text(body.messages) or "", repos)
    if cmd is None:
        return None
    access = require_project_access(store, tenant_id, user_id, project_id, "write")
    session = ensure_workspace(tenant_id=tenant_id, project_id=project_id, store=store)
    if session is None:
        raise Unavailable("No local repository checkout found.")
    graph = None
    if cmd.action.startswith("preview"):
        from evariste.services.project_graph import graph_with_memory
        graph = graph_with_memory(store, tenant_id, project_id)[0]
    try:
        reply = chat_commands.run(cmd, store=store, tenant_id=tenant_id, user_id=user_id,
                                  project_id=project_id, access=access, session=session,
                                  graph=graph)
    except ValueError as exc:
        reply = str(exc)
    live = preview_current(tenant_id, project_id) is not None
    from evariste.services.views import _live_public_base
    return AskResponse(reply=reply, mode=body.mode, finish_reason="command",
                       branch=body.branch,
                       preview_url=_live_public_base(store, tenant_id, project_id) if live else None)


@router.websocket("/projects/{project_id}/activity")
async def project_activity(websocket: WebSocket, project_id: str) -> None:
    """Stream the files the ask turn is touching."""
    from evariste.auth.tenancy import (
        TenantNotFound,
        TenantSuspended,
        resolve_bearer_any,
    )
    from evariste.services.activity import BUS

    store = getattr(websocket.app.state, "store", None)
    token = websocket.query_params.get("token")
    if store is None or not token:
        await websocket.close(code=1008)
        return
    def _auth_ws():
        t, uid = resolve_bearer_any(token, store=store)
        from evariste.services.teams import project_access
        allowed = (
            store.projects.get(t.id, project_id) is not None
            and project_access(store, t.id, uid, project_id).level != "none"
        )
        return t, uid, allowed

    try:
        tenant, user_id, allowed = await asyncio.to_thread(_auth_ws)
    except (TenantNotFound, TenantSuspended):
        await websocket.close(code=1008)
        return
    if not allowed:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    from evariste.services.activity import GRAPH_WATCH
    loop = asyncio.get_running_loop()
    BUS.bind_loop(loop)
    GRAPH_WATCH.bind_loop(loop)
    queue = BUS.subscribe(tenant.id, project_id)
    from evariste.services.live_link import PRESENCE
    try:
        await websocket.send_json({
            "type": "presence", "tool": "", "path": "", "node_ids": [],
            "sessions": PRESENCE.list(tenant.id, project_id),
        })
        while True:
            # A quiet socket is closed by proxies on the way; a ping keeps it.
            try:
                event = await asyncio.wait_for(queue.get(), timeout=20)
            except asyncio.TimeoutError:
                event = {"type": "ping"}
            await websocket.send_json(event)
    except WebSocketDisconnect:
        return
    finally:
        BUS.unsubscribe(tenant.id, project_id, queue)
