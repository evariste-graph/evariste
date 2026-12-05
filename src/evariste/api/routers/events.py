"""HTTP endpoints for runtime event ingestion — ``POST /v1/events``."""

from __future__ import annotations

from typing import Any, List, Optional

from fastapi import APIRouter, Header
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from evariste.repositories import Store
from evariste.services.events import EventStore

_MAX_BATCH_EVENTS = 5_000


class EventBatch(BaseModel):
    """Body of ``POST /v1/events``."""

    events: List[dict[str, Any]] = Field(default_factory=list)


def make_events_router(store: Store, events: EventStore) -> APIRouter:
    """Wire ``POST /v1/events`` against a specific (store, EventStore)."""
    router = APIRouter(prefix="/v1", tags=["events"])

    @router.post("/events", status_code=202)
    async def _post_events(
        body: EventBatch,
        x_evariste_session: Optional[str] = Header(default=None),
    ) -> JSONResponse:
        batch = body.events[:_MAX_BATCH_EVENTS]
        accepted = events.record_events(batch)
        if accepted:
            try:
                from evariste.analysis.diffusion import RuntimeHypergraph
                prev = store.diffusion.get_state(x_evariste_session)
                hg = RuntimeHypergraph.from_state(prev.to_dict() if prev else None)
                meta = store.snapshots.latest(stream=x_evariste_session)
                graph = store.snapshots.load_graph(meta.version) if meta else None
                if hg.ingest_events(batch, graph=graph) > 0:
                    state = hg.to_state()
                    store.diffusion.save_state(
                        x_evariste_session,
                        total_runs=state["total_runs"],
                        edges=state["edges"],
                        node_df=state["node_df"],
                    )
            except Exception:
                pass
        return JSONResponse(
            status_code=202,
            content={
                "received": len(body.events),
                "accepted": accepted,
                "session": x_evariste_session,
            },
        )

    @router.get("/events/stats")
    async def _stats() -> JSONResponse:
        info = events.workspace_stats() or {
            "events": 0, "runs": 0, "last_write_ms": 0,
        }
        return JSONResponse(content=info)

    return router
