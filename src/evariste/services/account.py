"""The account pages: profile, usage across every payer, and spending."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from sqlalchemy.exc import IntegrityError

from evariste.repositories import Store
from evariste.schemas.account import ProfilePatch, ProfileRead
from evariste.schemas.usage import (
    CommitRow, EditRow, ModelUsage, SpendingReport, SpendMonth, UsageDay, UsageReport,
)
from evariste.services.errors import Conflict, Forbidden, NotFound

DAY = 86_400
EDITS_SHOWN = 40
COMMITS_SHOWN = 20


def _user(store: Store, user_id: Optional[str]):
    if user_id is None:
        raise Forbidden("Profiles belong to people: sign in to the dashboard, not with an API key.")
    user = store.users.get(user_id)
    if user is None:
        raise NotFound("user not found")
    return user


def get_profile(store: Store, tenant_id: str, user_id: Optional[str]) -> ProfileRead:
    user = _user(store, user_id)
    tenant = store.tenants.get(tenant_id)
    return ProfileRead(
        email=user.email, first_name=user.first_name, last_name=user.last_name,
        handle=user.handle, member_since=user.created_at,
        plan=tenant.plan if tenant else "free",
        sub_status=tenant.sub_status if tenant else "trialing",
    )


def update_profile(store: Store, tenant_id: str, user_id: Optional[str],
                   patch: ProfilePatch) -> ProfileRead:
    _user(store, user_id)
    changes = patch.model_dump(exclude_unset=True)
    if changes:
        try:
            store.users.update_profile(user_id, **changes)
        except IntegrityError:
            raise Conflict("That handle is taken.") from None
    return get_profile(store, tenant_id, user_id)


def _models(rows) -> List[ModelUsage]:
    by_key: Dict[Tuple[str, str, str], ModelUsage] = {}
    for r in rows:
        key = (r.model, r.provider, r.source or "hosted")
        m = by_key.get(key)
        if m is None:
            m = by_key[key] = ModelUsage(model=r.model, provider=r.provider,
                                         source=key[2])
        m.turns += 1
        m.input_tokens += int(r.input_tokens)
        m.output_tokens += int(r.output_tokens)
        m.cost_usd += float(r.cost_usd)
        m.billed_usd += float(r.billed_usd)
    out = sorted(by_key.values(), key=lambda m: m.input_tokens + m.output_tokens, reverse=True)
    for m in out:
        m.cost_usd, m.billed_usd = round(m.cost_usd, 4), round(m.billed_usd, 4)
    return out


def usage_report(store: Store, tenant_id: str, *, days: int = 30,
                 now: Optional[float] = None) -> UsageReport:
    """Tokens of every turn whoever paid for them, and what the chat edited,
    over ``days`` UTC days ending today."""
    today = int(now if now is not None else time.time()) // DAY * DAY
    since, until = today - (days - 1) * DAY, today + DAY
    names = {row["id"]: row["name"] for row in store.projects.list(tenant_id)}

    turns = store.llm_usage.rows(tenant_id, since, until)
    edits = [e for e in store.savings.since(tenant_id, since) if e.created_at < until]
    commits = store.revisions.since(tenant_id, since, until)

    buckets = {since + i * DAY: UsageDay(day=since + i * DAY) for i in range(days)}
    for r in turns:
        b = buckets.get(int(r.created_at) // DAY * DAY)
        if b is not None:
            b.input_tokens += int(r.input_tokens)
            b.output_tokens += int(r.output_tokens)
            b.turns += 1
    for e in edits:
        b = buckets.get(int(e.created_at) // DAY * DAY)
        if b is not None:
            b.files_changed += int(e.files_changed)

    models = _models(turns)
    return UsageReport(
        since=since, until=until,
        turns=len(turns),
        input_tokens=sum(m.input_tokens for m in models),
        output_tokens=sum(m.output_tokens for m in models),
        cost_usd=round(sum(m.cost_usd for m in models), 4),
        billed_usd=round(sum(m.billed_usd for m in models), 4),
        files_changed=sum(int(e.files_changed) for e in edits),
        commit_count=len(commits),
        models=models,
        days=list(buckets.values()),
        edits=[EditRow(at=e.created_at, project_id=e.project_id,
                       project_name=names.get(e.project_id), question=e.question,
                       model=e.model, files_changed=e.files_changed,
                       tool_calls=e.tool_calls, tokens_saved=e.tokens_saved)
               for e in sorted(edits, key=lambda e: e.created_at, reverse=True)[:EDITS_SHOWN]],
        commits=[CommitRow(at=c.created_at, project_id=c.project_id,
                           project_name=names.get(c.project_id), repo=c.repo_name,
                           sha=c.sha, message=c.message or "")
                 for c in commits[:COMMITS_SHOWN]],
    )


def _month_starts(count: int, now: float) -> List[int]:
    d = datetime.fromtimestamp(now, tz=timezone.utc)
    year, month = d.year, d.month
    out = []
    for _ in range(count):
        out.append(int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp()))
        year, month = (year, month - 1) if month > 1 else (year - 1, 12)
    return out[::-1]


def spending_report(store: Store, tenant_id: str, *, months: int = 6,
                    now: Optional[float] = None) -> SpendingReport:
    from evariste.core.owners import is_owner
    from evariste.services.pricing import markup

    at = now if now is not None else time.time()
    starts = _month_starts(months, at)
    rows = store.llm_usage.rows(tenant_id, starts[0])
    tenant = store.tenants.get(tenant_id)
    owner = bool(tenant and is_owner(tenant.email))

    buckets = {start: SpendMonth(month=start) for start in starts}
    month_of = sorted(starts)
    for r in rows:
        start = max(s for s in month_of if s <= r.created_at)
        b = buckets[start]
        b.billed_usd += float(r.billed_usd)
        b.cost_usd += float(r.cost_usd)
        b.turns += 1
        if (r.source or "hosted") == "hosted":
            b.hosted_turns += 1
    for b in buckets.values():
        b.billed_usd, b.cost_usd = round(b.billed_usd, 4), round(b.cost_usd, 4)
    return SpendingReport(
        owner=owner,
        markup=1.0 if owner else markup(),
        months=list(buckets.values()),
        this_month=_models(r for r in rows if r.created_at >= starts[-1]),
    )
