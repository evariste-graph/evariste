"""HTTP endpoints for runtime event ingestion — ``POST /v1/events``.

Mirror of :mod:`.ingestion` (which handles structural-graph uploads),
but for the runtime side of the system. The wire shape is intentionally
narrow: a customer's local tracer batches events as it goes and POSTs
them here. The server appends them to a per-tenant ring kept in memory
by an :class:`evariste.services.events.EventStore`.

We keep the runtime path **deliberately decoupled** from the structural
ingestion path:

* Different request rates: graph snapshots are uploaded at most once
  per commit hash; runtime events arrive every few hundred ms.
* Different durability: snapshots survive restarts (SQLite); runtime is
  in-memory and ephemeral. A Fly machine recycle drops the runtime tail
  and the customer's next request repopulates it — that's fine.
* Different failure shapes: a malformed snapshot fails the whole
  upload (409 hash mismatch); a malformed event row is silently
  dropped (one bad event mustn't poison the whole batch).

We reuse :func:`evariste.auth.deps.make_bearer_dep` for auth so the failure
codes (401 invalid / 402 suspended) stay consistent with the rest of
the HTTP surface.
"""

from __future__ import annotations

from typing import Any, List, Optional

from fastapi import APIRouter, Depends, Header
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from evariste.services.events import EventStore
from evariste.auth.deps import make_bearer_dep
from evariste.repositories import Store
from evariste.auth.tenancy import Tenant


# Hard cap on a single batch. Defends the gateway against either bugs
# in the client (an unbounded loop) or malicious flood. 5_000 is well
# above any realistic batching window — the local ring is itself
# 2_000 events deep — but small enough that a worst-case body is
# under ~5 MB even with chunky args/return reprs.
_MAX_BATCH_EVENTS = 5_000


class EventBatch(BaseModel):
    """Body of ``POST /v1/events``.

    The list is intentionally typed as opaque dicts: the local
    tracer's event vocabulary (``call`` / ``return`` / ``error`` /
    ``run`` / ``meta``) can evolve and the gateway has no business
    gatekeeping its schema. The :class:`EventStore` rejects
    structurally invalid rows row-by-row; everything else is accepted
    as-is.
    """

    events: List[dict[str, Any]] = Field(default_factory=list)


def make_events_router(store: Store, events: EventStore) -> APIRouter:
    """Wire ``POST /v1/events`` against a specific (store, EventStore).

    Mirrors :func:`.ingestion.make_router` — returning a fresh router
    per-call lets tests run in parallel against different stores.
    """
    router = APIRouter(prefix="/v1", tags=["events"])
    bearer_dep = make_bearer_dep(store)

    # ------------------------------------------------------------- #
    # POST /v1/events                                              #
    # ------------------------------------------------------------- #
    @router.post("/events", status_code=202)
    async def _post_events(
        body: EventBatch,
        tenant: Tenant = Depends(bearer_dep),
        x_evariste_session: Optional[str] = Header(default=None),
    ) -> JSONResponse:
        # 202 Accepted (rather than 201) is the semantically right code:
        # we have *queued* the events into the in-memory ring, but we
        # don't promise durability or that downstream tools will see
        # them in any particular order.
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

    # ------------------------------------------------------------- #
    # GET /v1/events/stats   (debug; tenant-scoped)                #
    # ------------------------------------------------------------- #
    @router.get("/events/stats")
    async def _stats(
        tenant: Tenant = Depends(bearer_dep),
    ) -> JSONResponse:
        info = events.tenant_stats(tenant.id) or {
            "events": 0, "runs": 0, "last_write_ms": 0,
        }
        return JSONResponse(content={"tenant_id": tenant.id, **info})

    return router
