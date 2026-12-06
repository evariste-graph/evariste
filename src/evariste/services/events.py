"""Workspace runtime event store — in-memory ring buffer for the gateway."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List

_DEFAULT_EVENT_CAPACITY = 2_000
_DEFAULT_RUN_CAPACITY = 500


class EventStore:
    """In-memory event ring buffer used by the local workspace gateway."""

    def __init__(self,
                 *,
                 event_capacity: int = _DEFAULT_EVENT_CAPACITY,
                 run_capacity: int = _DEFAULT_RUN_CAPACITY) -> None:
        self._events: Deque[dict] = deque(maxlen=int(event_capacity))
        self._runs: Deque[dict] = deque(maxlen=int(run_capacity))
        self._last_write_ms: int = 0
        self._lock = threading.Lock()

    def record_events(self, events: List[dict]) -> int:
        """Append a batch of events to the ring buffer."""
        if not events:
            return 0
        accepted = 0
        now_ms = int(time.time() * 1000)
        with self._lock:
            for ev in events:
                if not isinstance(ev, dict) or not ev.get("type"):
                    continue
                self._events.append(ev)
                if ev.get("type") == "run":
                    self._runs.append(ev)
                accepted += 1
            if accepted:
                self._last_write_ms = now_ms
        return accepted

    def events(self) -> List[dict]:
        """Snapshot of the event ring (oldest → newest)."""
        with self._lock:
            return list(self._events)

    def runs(self) -> List[dict]:
        """Completed top-level runs, **newest first**."""
        with self._lock:
            return list(reversed(self._runs))

    def run_events(self, run_id: int) -> List[dict]:
        """All events still in the ring whose ``run_id`` matches."""
        with self._lock:
            return [e for e in self._events if e.get("run_id") == run_id]

    @dataclass
    class Stats:
        events_total: int
        runs_total: int

    def stats(self) -> "EventStore.Stats":
        with self._lock:
            return EventStore.Stats(
                events_total=len(self._events),
                runs_total=len(self._runs),
            )

    def workspace_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "events": len(self._events),
                "runs": len(self._runs),
                "last_write_ms": self._last_write_ms,
            }
