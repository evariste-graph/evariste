"""Per-tenant runtime event store — the server side of hosted runtime."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

# Per-tenant default ring sizes.
_DEFAULT_EVENT_CAPACITY = 2_000
_DEFAULT_RUN_CAPACITY = 500


@dataclass
class TenantRings:
    """Mutable bag of rings + last-write timestamp for one tenant."""

    events: Deque[dict] = field(default_factory=lambda: deque(maxlen=_DEFAULT_EVENT_CAPACITY))
    runs: Deque[dict] = field(default_factory=lambda: deque(maxlen=_DEFAULT_RUN_CAPACITY))
    last_write_ms: int = 0


class EventStore:
    """In-memory per-tenant event ring buffer used by the gateway."""

    def __init__(self,
                 *,
                 event_capacity: int = _DEFAULT_EVENT_CAPACITY,
                 run_capacity: int = _DEFAULT_RUN_CAPACITY) -> None:
        self._event_capacity = int(event_capacity)
        self._run_capacity = int(run_capacity)
        self._tenants: Dict[str, TenantRings] = {}
        self._lock = threading.Lock()

    # Helpers

    def _bag(self, tenant_id: str) -> TenantRings:
        """Get-or-create the tenant's rings under the global lock."""
        bag = self._tenants.get(tenant_id)
        if bag is None:
            bag = TenantRings(
                events=deque(maxlen=self._event_capacity),
                runs=deque(maxlen=self._run_capacity),
            )
            self._tenants[tenant_id] = bag
        return bag

    # Writers

    def record_events(self, tenant_id: str, events: List[dict]) -> int:
        """Append a batch of events to the tenant's rings."""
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

    # Readers (tool side)

    def events(self, tenant_id: str) -> List[dict]:
        """Snapshot of the tenant's event ring (oldest → newest)."""
        with self._lock:
            bag = self._tenants.get(tenant_id)
            if bag is None:
                return []
            return list(bag.events)

    def runs(self, tenant_id: str) -> List[dict]:
        """Completed top-level runs, **newest first** (matches local)."""
        with self._lock:
            bag = self._tenants.get(tenant_id)
            if bag is None:
                return []
            return list(reversed(bag.runs))

    def run_events(self, tenant_id: str, run_id: int) -> List[dict]:
        """All events still in the ring whose ``run_id`` matches."""
        with self._lock:
            bag = self._tenants.get(tenant_id)
            if bag is None:
                return []
            return [e for e in bag.events if e.get("run_id") == run_id]

    # Introspection (admin / dashboard)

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
