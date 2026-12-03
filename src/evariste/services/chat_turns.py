"""Chat turns that outlive the request that started them.

The browser names a turn before sending it. The turn runs as its own task:
closing the tab or reloading the page drops the HTTP request, not the turn.
Every second the streamed trace is written to the ``chat_turns`` row; the
answer (or the error) is written when the turn ends. A reloaded page reads
the row and carries on from there.
"""
from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Dict, List, Optional, Set

from evariste.repositories import Store

SAVE_EVERY_S = 1.0

# Turns running in this process, by id. A ``running`` row missing here was
# cut off by a restart.
RUNNING: Dict[str, "TurnRecord"] = {}
# Strong references: the event loop only keeps weak ones to its tasks.
_TASKS: Set["asyncio.Task[Any]"] = set()


class TurnRecord:
    def __init__(self, store: Store, tenant_id: str, project_id: str, turn_id: str,
                 chat_id: Optional[str], question: str) -> None:
        self.store, self.tenant_id, self.project_id = store, tenant_id, project_id
        self.id, self.chat_id, self.question = turn_id, chat_id, question
        self.trace: List[Dict[str, Any]] = []
        self.task: Optional[asyncio.Task[Any]] = None
        self.cancelled: bool = False

    def start(self) -> bool:
        return self.store.chat_turns.start(self.tenant_id, self.project_id, self.id,
                                           chat_id=self.chat_id, question=self.question)

    async def run(self, turn: Awaitable[Any]) -> Any:
        """Await ``turn``, saving the trace as it grows and the outcome at the end."""
        RUNNING[self.id] = self
        saver = asyncio.create_task(self._save_while_running())
        try:
            resp = await turn
        except asyncio.CancelledError:
            if self.cancelled:
                await self._end(lambda t: self.store.chat_turns.fail(
                    self.id, t, "Stopped by user.", status="cancelled"))
            else:
                # The server is shutting down; the turn did not fail on its own.
                await self._end(lambda t: self.store.chat_turns.fail(
                    self.id, t, "The server restarted during this turn. Ask again.",
                    status="interrupted"))
            raise
        except Exception as exc:
            if self.cancelled:
                await self._end(lambda t: self.store.chat_turns.fail(
                    self.id, t, "Stopped by user.", status="cancelled"))
                raise asyncio.CancelledError() from exc
            # An HTTP error carries its message in ``detail``.
            said = str(getattr(exc, "detail", "") or exc) or type(exc).__name__
            await self._end(lambda t: self.store.chat_turns.fail(self.id, t, said))
            raise
        else:
            if self.cancelled:
                await self._end(lambda t: self.store.chat_turns.fail(
                    self.id, t, "Stopped by user.", status="cancelled"))
                raise asyncio.CancelledError()
            body = resp.model_dump(mode="json") if hasattr(resp, "model_dump") else resp
            await self._end(lambda t: self.store.chat_turns.finish(self.id, t, body))
            return resp
        finally:
            saver.cancel()
            RUNNING.pop(self.id, None)

    async def _end(self, write) -> None:
        await asyncio.to_thread(write, list(self.trace))

    async def _save_while_running(self) -> None:
        saved = 0
        while True:
            await asyncio.sleep(SAVE_EVERY_S)
            size = sum(len(str(i.get("text") or "")) + 1 for i in self.trace)
            if size != saved:
                saved = size
                await asyncio.to_thread(self.store.chat_turns.save_trace, self.id,
                                        [dict(i) for i in self.trace])


async def detached(record: TurnRecord, turn: Awaitable[Any]) -> Any:
    """Run ``turn`` as a task of its own and wait for it. If the caller is
    cancelled (the browser went away), the turn keeps running."""
    task = asyncio.ensure_future(record.run(turn))
    record.task = task
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)
    return await asyncio.shield(task)


def cancel_turn(store: Store, tenant_id: str, project_id: str, turn_id: str):
    """Stop a running turn cleanly and mark it ``cancelled`` in the database.

    Idempotent: calling cancel on an already finished/cancelled turn returns
    its current saved row without overwriting its status.
    """
    row = store.chat_turns.get(tenant_id, project_id, turn_id)
    if row is None:
        return None
    if row.status != "running":
        return row
    live = RUNNING.get(turn_id)
    trace = [dict(i) for i in live.trace] if live is not None else (row.trace or [])
    if live is not None:
        live.cancelled = True
    store.chat_turns.fail(turn_id, trace, "Stopped by user.", status="cancelled")
    if live is not None and live.task is not None and not live.task.done():
        try:
            live.task.get_loop().call_soon_threadsafe(live.task.cancel)
        except RuntimeError:
            live.task.cancel()
    return store.chat_turns.get(tenant_id, project_id, turn_id)


def state_of(store: Store, tenant_id: str, project_id: str, turn_id: str):
    """The saved turn; a ``running`` one no task holds any more is marked
    ``interrupted``. The live trace of a turn still running here wins over
    the last save."""
    row = store.chat_turns.get(tenant_id, project_id, turn_id)
    if row is None:
        return None
    live = RUNNING.get(turn_id)
    if row.status == "running" and live is None:
        store.chat_turns.fail(turn_id, row.trace or [],
                              "The server restarted during this turn. Ask again.",
                              status="interrupted")
        row = store.chat_turns.get(tenant_id, project_id, turn_id)
    elif live is not None and row.status == "running":
        row.trace = [dict(i) for i in live.trace]
    return row


def _strip_response_patches(resp: Any) -> Any:
    """Drop large unified diff ``patch`` blobs in list views while keeping file paths and stats."""
    if not isinstance(resp, dict) or not resp.get("changes"):
        return resp
    slim_changes = [
        ({k: v for k, v in ch.items() if k != "patch"} if isinstance(ch, dict) else ch)
        for ch in resp["changes"]
    ]
    return {**resp, "changes": slim_changes}


def active_turns(store: Store, tenant_id: str, project_id: str, limit: int = 100):
    """Recent turns for ``project_id``, with live in-memory traces merged.
    Finished turns drop their heavy ``trace`` and diff ``patch`` bodies in the
    list view while keeping full answers and metadata so any device can hydrate
    conversation history fast; ``state_of`` still returns them whole."""
    rows = store.chat_turns.list_for_project(tenant_id, project_id, limit=limit)
    out = []
    for r in rows:
        fresh = state_of(store, tenant_id, project_id, r.id)
        if fresh is not None:
            if fresh.status == "done":
                fresh.trace = []
            if fresh.response:
                fresh.response = _strip_response_patches(fresh.response)
            out.append(fresh)
    return out
