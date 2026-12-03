"""Per-tenant runtime event store — the server side of hosted runtime.

This is the missing half of the runtime story. Before this module the
``timeline / playback / pulse / currents`` MCP tools could only read
the gateway's *own* :mod:`evariste.runtime.tracer` rings — which are always
empty because the gateway doesn't run customer code. With this store,
each tenant gets its own bounded rings on the gateway:

* an event ring (``deque(maxlen=event_capacity)``) — tail of the
  customer's traced events, what powers ``pulse``.
* a runs ring (``deque(maxlen=run_capacity)``) — completed top-level
  calls, what powers ``timeline``.

A small client-side library (``evariste.attach_runtime``) tails the
customer's local event bus and POSTs batches into ``/v1/events`` on
the gateway, which calls :meth:`record_events` here.

Design notes:

* **In-process only, on purpose.** v1 doesn't persist runtime to
  SQLite — runtime data is high-volume and low-value-per-byte
  compared with structural snapshots. If a Fly machine recycles, the
  customer's runtime tail is lost; their next run repopulates it.
  When we want durability we'll bolt it on without touching the
  reader API.
* **Per-tenant capacity is bounded.** A pathological client cannot
  exhaust gateway memory: the deque caps growth at
  ``event_capacity`` events / ``run_capacity`` runs per tenant.
* **Threadsafe.** A single ``threading.Lock`` guards mutations. We
  could use per-tenant locks for higher concurrency but the actual
  hot path is a deque ``append`` — fine under one global lock until
  we have evidence otherwise.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

# Per-tenant default ring sizes. Match the local
# :mod:`evariste.runtime.tracer` defaults so behaviour is consistent
# whether a customer runs the tracer locally or via the gateway.
_DEFAULT_EVENT_CAPACITY = 2_000
_DEFAULT_RUN_CAPACITY = 500


@dataclass
class TenantRings:
    """Mutable bag of rings + last-write timestamp for one tenant.

    Held by the store under its global lock; never handed out
    externally. Snapshots are taken under the lock and returned as
    plain lists so callers can iterate without worrying about
    concurrent mutation.
    """

    events: Deque[dict] = field(default_factory=lambda: deque(maxlen=_DEFAULT_EVENT_CAPACITY))
    runs: Deque[dict] = field(default_factory=lambda: deque(maxlen=_DEFAULT_RUN_CAPACITY))
    last_write_ms: int = 0


class EventStore:
    """In-memory per-tenant event ring buffer used by the gateway.

    The shape mirrors :mod:`evariste.runtime.tracer`'s public surface so the
    runtime MCP tools can swap between "local" and "tenant" sources
    without per-tool branching.
    """

    def __init__(self,
                 *,
                 event_capacity: int = _DEFAULT_EVENT_CAPACITY,
                 run_capacity: int = _DEFAULT_RUN_CAPACITY) -> None:
        self._event_capacity = int(event_capacity)
        self._run_capacity = int(run_capacity)
        self._tenants: Dict[str, TenantRings] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Helpers                                                            #
    # ------------------------------------------------------------------ #

    def _bag(self, tenant_id: str) -> TenantRings:
        """Get-or-create the tenant's rings under the global lock.

        Internal — callers must hold ``self._lock``. Lazy creation
        keeps the store empty for tenants that never push.
        """
        bag = self._tenants.get(tenant_id)
        if bag is None:
            bag = TenantRings(
                events=deque(maxlen=self._event_capacity),
                runs=deque(maxlen=self._run_capacity),
            )
            self._tenants[tenant_id] = bag
        return bag

    # ------------------------------------------------------------------ #
    # Writers                                                            #
    # ------------------------------------------------------------------ #

    def record_events(self, tenant_id: str, events: List[dict]) -> int:
        """Append a batch of events to the tenant's rings.

        Events whose ``type`` is ``"run"`` are also pushed onto the
        runs ring — that's the convention :mod:`evariste.runtime.tracer`
        uses (see ``_publish({"type": "run", ...})`` after each
        top-level call returns). Other event types (``call`` / ``return``
        / ``error`` / ``meta``) only land in the event ring.

        Returns the number of events accepted. Malformed rows
        (non-dict items, missing ``type``) are silently dropped — we
        never want a single bad event to poison a whole batch.
        """
        if not events:
            return 0
        accepted = 0
        now_ms = int(time.time() * 1000)
        with self._lock:
            bag = self._bag(tenant_id)
            for ev in events:
                if not isinstance(ev, dict):
                    continue
                kind = ev.get("type")
                if not kind:
                    continue
                bag.events.append(ev)
                if kind == "run":
                    bag.runs.append(ev)
                accepted += 1
            if accepted:
                bag.last_write_ms = now_ms
        return accepted

    # ------------------------------------------------------------------ #
    # Readers (tool side)                                                #
    # ------------------------------------------------------------------ #

    def events(self, tenant_id: str) -> List[dict]:
        """Snapshot of the tenant's event ring (oldest → newest).

        Match :func:`evariste.runtime.tracer.events` semantics: returned in
        chronological order; the tools tail the end for "most recent".
        Returns an empty list for tenants who haven't pushed yet —
        never raises ``KeyError``.
        """
        with self._lock:
            bag = self._tenants.get(tenant_id)
            if bag is None:
                return []
            return list(bag.events)

    def runs(self, tenant_id: str) -> List[dict]:
        """Completed top-level runs, **newest first** (matches local).

        The local tracer reverses on read for the same reason — the
        UI / agent overwhelmingly wants "what happened last" before
        "what happened first".
        """
        with self._lock:
            bag = self._tenants.get(tenant_id)
            if bag is None:
                return []
            return list(reversed(bag.runs))

    def run_events(self, tenant_id: str, run_id: int) -> List[dict]:
        """All events still in the ring whose ``run_id`` matches.

        Same caveat as the local version: older runs will return
        fewer events than they originally produced once the ring
        has rolled past them.
        """
        with self._lock:
            bag = self._tenants.get(tenant_id)
            if bag is None:
                return []
            return [e for e in bag.events if e.get("run_id") == run_id]

    # ------------------------------------------------------------------ #
    # Introspection (admin / dashboard)                                  #
    # ------------------------------------------------------------------ #

    @dataclass
    class Stats:
        tenants: int
        events_total: int
        runs_total: int

    def stats(self) -> "EventStore.Stats":
        """Cross-tenant aggregate counts for the health endpoint."""
        with self._lock:
            return EventStore.Stats(
                tenants=len(self._tenants),
                events_total=sum(len(b.events) for b in self._tenants.values()),
                runs_total=sum(len(b.runs) for b in self._tenants.values()),
            )

    def tenant_stats(self, tenant_id: str) -> Optional[Dict[str, Any]]:
        """Per-tenant event/run counts for debug endpoints. ``None`` if unknown."""
        with self._lock:
            bag = self._tenants.get(tenant_id)
            if bag is None:
                return None
            return {
                "events": len(bag.events),
                "runs": len(bag.runs),
                "last_write_ms": bag.last_write_ms,
            }
