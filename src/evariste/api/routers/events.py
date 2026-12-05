"""HTTP endpoints for runtime event ingestion — ``POST /v1/events``."""

from __future__ import annotations

from typing import Any, List, Optional

from fastapi import APIRouter, Depends, Header
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from evariste.services.events import EventStore
from evariste.auth.deps import make_bearer_dep
from evariste.repositories import Store
from evariste.auth.tenancy import Tenant


# Hard cap on a single batch.
_MAX_BATCH_EVENTS = 5_000


class EventBatch(BaseModel):
    """Body of ``POST /v1/events``."""

    events: List[dict[str, Any]] = Field(default_factory=list)


def make_events_router(store: Store, events: EventStore) -> APIRouter:
    """Wire ``POST /v1/events`` against a specific (store, EventStore)."""
    router = APIRouter(prefix="/v1", tags=["events"])
    bearer_dep = make_bearer_dep(store)

    # POST /v1/events
    @router.post("/events", status_code=202)
    async def _post_events(
        body: EventBatch,
        tenant: Tenant = Depends(bearer_dep),
        x_evariste_session: Optional[str] = Header(default=None),
    ) -> JSONResponse:
        # 202 Accepted (rather than 201) is the semantically right code: we have *queued* the events into the.
        batch = body.events[:_MAX_BATCH_EVENTS]
        accepted = events.record_events(tenant.id, batch)
        if accepted:
            try:
                from evariste.analysis.diffusion import RuntimeHypergraph
                prev = store.diffusion.get_state(tenant.id, x_evariste_session)
                hg = RuntimeHypergraph.from_state(prev.to_dict() if prev else None)
                meta = store.snapshots.latest(tenant.id, stream=x_evariste_session)
                graph = store.snapshots.load_graph(tenant.id, meta.version) if meta else None
                if hg.ingest_events(batch, graph=graph) > 0:
                    state = hg.to_state()
                    store.diffusion.save_state(
                        tenant.id, x_evariste_session,
                        total_runs=state["total_runs"],
                        edges=state["edges"],
                        node_df=state["node_df"],
                    )
            except Exception:
                pass
        return JSONResponse(
            status_code=202,
            content={
                "tenant_id": tenant.id,
                "received": len(body.events),
                "accepted": accepted,
                # Optional client-supplied session id is echoed so
                # the local SDK can correlate ack-batches in logs.
                "session": x_evariste_session,
            },
        )

    # GET /v1/events/stats   (debug; tenant-scoped)
    @router.get("/events/stats")
    async def _stats(
        tenant: Tenant = Depends(bearer_dep),
    ) -> JSONResponse:
        info = events.tenant_stats(tenant.id) or {
            "events": 0, "runs": 0, "last_write_ms": 0,
        }
        return JSONResponse(content={"tenant_id": tenant.id, **info})

    return router
