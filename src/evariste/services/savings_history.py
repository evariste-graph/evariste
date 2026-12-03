"""Daily savings histogram and what the graph store holds, per account or project."""
from __future__ import annotations

import time
from typing import Dict, List, Optional

from evariste.analysis.savings import SECONDS_PER_1K_TOKENS
from evariste.repositories import Store
from evariste.schemas.project import KnowledgeStats, SavingsDay, SavingsHistory
from evariste.services.activity import project_stream
from evariste.services.errors import NotFound

DAY = 86_400


def savings_history(store: Store, tenant_id: str, *, days: int = 30,
                    project_id: Optional[str] = None,
                    now: Optional[float] = None) -> SavingsHistory:
    """``days`` UTC buckets ending today, empty days included so the
    chart keeps its time axis."""
    if project_id is not None:
        if store.projects.get(tenant_id, project_id) is None:
            raise NotFound("project not found")
        project_ids = [project_id]
    else:
        project_ids = [row["id"] for row in store.projects.list(tenant_id)]

    today = int(now if now is not None else time.time()) // DAY * DAY
    first = today - (days - 1) * DAY
    buckets: Dict[int, SavingsDay] = {
        first + i * DAY: SavingsDay(day=first + i * DAY) for i in range(days)}
    for entry in store.savings.since(tenant_id, first, project_ids):
        bucket = buckets.get(int(entry.created_at) // DAY * DAY)
        if bucket is None:
            continue
        bucket.tokens_saved += int(entry.tokens_saved)
        bucket.tokens_spent += int((entry.detail or {}).get("graph_tokens") or 0)
        bucket.seconds_saved += int(entry.seconds_saved)
        bucket.turns += 1

    rows: List[SavingsDay] = list(buckets.values())
    for d in rows:
        d.seconds_spent = d.tokens_spent * SECONDS_PER_1K_TOKENS // 1000
    return SavingsHistory(
        days=rows,
        tokens_saved=sum(d.tokens_saved for d in rows),
        tokens_spent=sum(d.tokens_spent for d in rows),
        seconds_saved=sum(d.seconds_saved for d in rows),
        seconds_spent=sum(d.seconds_spent for d in rows),
        turns=sum(d.turns for d in rows),
        knowledge=knowledge_stats(store, tenant_id, project_ids),
    )


def knowledge_stats(store: Store, tenant_id: str, project_ids: List[str]) -> KnowledgeStats:
    """Graph size from each project's newest snapshot; snapshots, flags and
    agent memories count the kept history of each project stream.

    Memories are distinct across retained versions: a Live rescan uploads a
    new snapshot, and without this the Knowledge tile fell to zero even
    though older verified stamps were still in the store.
    """
    from evariste.repositories.graphs import KEEP_PER_STREAM

    streams = [project_stream(pid) for pid in project_ids]
    if not streams:
        return KnowledgeStats()
    latest = [meta for meta in (store.snapshots.latest(tenant_id, stream, legacy_fallback=False)
                                for stream in streams) if meta is not None]
    versions: List[str] = []
    for stream in streams:
        versions.extend(
            m.version for m in store.snapshots.for_stream(tenant_id, stream, limit=KEEP_PER_STREAM)
        )
    return KnowledgeStats(
        memories=store.annotations.authored_count(tenant_id, versions, distinct=True),
        flags=store.flags.count(tenant_id, streams),
        snapshots=store.snapshots.count(tenant_id, streams),
        nodes=sum(m.nodes for m in latest),
        edges=sum(m.edges for m in latest),
    )
