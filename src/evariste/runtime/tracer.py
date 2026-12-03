"""Runtime tracing — the ``@trace`` decorator and the event bus.

Design goals (in order):

1. **Zero surprise.** ``@trace`` must preserve the original signature,
   docstring, and — crucially — whether the function is a coroutine.
   We detect coroutines with ``inspect.iscoroutinefunction`` and emit
   the right wrapper; otherwise frameworks like FastAPI break.
2. **Accurate parent/child edges**, even across ``await`` boundaries.
   We use :class:`contextvars.ContextVar`, which is propagated through
   ``asyncio`` and threads started via ``contextvars.copy_context``.
3. **Tiny, bounded memory.** Events go into a ring buffer (``deque``
   with ``maxlen``) and a list of subscriber queues. The server drains
   subscribers; the ring is for late-joining clients who want history.
"""

from __future__ import annotations

import contextvars
import functools
import inspect
import itertools
import json
import os
import queue
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

# --------------------------------------------------------------------------- #
# Event bus                                                                   #
# --------------------------------------------------------------------------- #

# Monotonically increasing id per call — handy for the UI to key edges.
_call_counter = itertools.count(1)

# Current call id on the logical call stack; None means "top-level".
# ContextVar is the right primitive here: each asyncio Task / thread that
# copies the context gets its own view, so concurrent requests don't
# stomp on each other's parent pointers.
_current: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar(
    "evariste_current_call", default=None
)

# Bounded history ring. 2_000 events is ~a few MB max and covers any
# reasonable "what just happened?" debugging window.
_history: Deque[dict] = deque(maxlen=2_000)
_history_lock = threading.Lock()

# Completed runs (a "run" = one top-level call that has fully returned,
# i.e. one request for a FastAPI app, one CLI invocation, one test).
# This is the observability spine: users who'd otherwise open AWS
# CloudWatch see runs *here* — grouped, with status, duration, and the
# specific nodes that participated (and any that errored).
#
# Why a separate ring from ``_history``: a run summary is cheap (~few
# hundred bytes) and survives event-ring eviction. A user who walks
# away for 10 minutes and comes back still sees their runs list even
# after 2_000 events have rolled through.
_runs: Deque[dict] = deque(maxlen=500)
_runs_lock = threading.Lock()

# Live subscribers — each is a thread-safe queue owned by one WebSocket.
_subscribers: List["queue.Queue[dict]"] = []
_subs_lock = threading.Lock()

# Optional append-only disk cache. JSONL keeps it human-greppable and
# trivially compatible with ``jq``, ``tail -f`` etc. We open the file
# lazily on first event so users can call ``set_cache(...)`` before any
# tracing has happened without paying for an empty file.
_cache_path: Optional[Path] = None
_cache_handle = None  # type: ignore[var-annotated]
_cache_lock = threading.Lock()

# Value capture. OFF by default because naively ``repr``-ing every arg on
# every call has two real costs: CPU (for large objects) and privacy (the
# UI is a localhost web page, but the JSONL cache may land in logs).
# When enabled we still truncate reprs to ``_CAPTURE_MAX`` chars.
_CAPTURE = False
_CAPTURE_MAX = 120

# Per-run metadata. Users set this (via ``set_run_metadata``) before a
# top-level traced call so the Runs panel can label the run with its
# CLI argv / YAML config / git SHA — the things that distinguish one
# quant-pipeline invocation from the next.
#
# ``ContextVar`` (not a plain global) is chosen on purpose: concurrent
# asyncio tasks / threads that ``copy_context`` get their own view, so a
# FastAPI request setting metadata for itself doesn't clobber another
# request's metadata. The value is snapshotted at root-call time so
# later mutations don't retroactively change a completed run.
_run_metadata: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar(
    "evariste_run_metadata", default=None
)

# When a root call starts we stash its metadata here keyed by the root
# call id, then pop it out when the run summary is built. This keeps
# the event/summary plumbing zero-signature-change — a small price in
# bookkeeping for readable diffs everywhere else.
_pending_run_metadata: Dict[int, dict] = {}
_pending_run_metadata_lock = threading.Lock()


def set_capture(enabled: bool, *, max_repr: int = 120) -> None:
    """Toggle capture of argument and return-value reprs on traced calls."""
    global _CAPTURE, _CAPTURE_MAX
    _CAPTURE = bool(enabled)
    _CAPTURE_MAX = int(max_repr)


def set_run_metadata(
    metadata: Optional[dict] = None,
    /,
    **kwargs: Any,
) -> None:
    """Stamp structured metadata onto the next top-level traced call.

    This is how scripts/pipelines make runs self-describing in the UI:
    attach the CLI argv, the parsed YAML config, the git SHA, a
    human-readable ``label`` — anything that distinguishes one
    invocation from another in a parameter-sweep or batch job.

    Typical quant-pipeline usage::

        evariste.set_run_metadata(
            label="momentum/2020-q1",
            argv=sys.argv,
            config=yaml.safe_load(open(sys.argv[1])),
            git_sha=subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"]
            ).decode().strip(),
        )
        main(cfg)   # <-- this becomes ONE labelled run in the UI

    Args:
        metadata:
            Optional dict of metadata. Pass ``None`` (or call with no
            args) to clear. Mutually exclusive with ``**kwargs``.
        **kwargs:
            Convenience form: ``set_run_metadata(label="...", ...)``.

    Notes:
        * The metadata is **snapshotted at top-level-call start**. Later
          calls to :func:`set_run_metadata` do not mutate a run that is
          already underway.
        * The value is stored in a :class:`contextvars.ContextVar`, so
          concurrent asyncio tasks / copy-context threads each get
          their own view — one request setting metadata does not leak
          into another.
        * The value is **sticky** across runs: set it once and every
          subsequent root call picks it up. Useful for loops like
          ``for cfg in grid: set_run_metadata(label=cfg.name); main(cfg)``.
    """
    if metadata is not None and kwargs:
        raise ValueError("Pass either a dict or **kwargs, not both.")
    payload: Optional[dict]
    if metadata is not None:
        payload = dict(metadata)  # defensive copy — caller may mutate later
    elif kwargs:
        payload = dict(kwargs)
    else:
        payload = None
    _run_metadata.set(payload)


def _safe_repr(value: Any) -> str:
    """A repr that never raises and never blows up output size."""
    try:
        s = repr(value)
    except Exception as e:
        s = f"<repr error: {e!r}>"
    if len(s) > _CAPTURE_MAX:
        s = s[: _CAPTURE_MAX - 1] + "…"
    return s


def set_cache(path: Optional[str | os.PathLike]) -> None:
    """Persist every runtime event to ``path`` (JSONL, append-only)."""
    global _cache_path, _cache_handle
    with _cache_lock:
        if _cache_handle is not None:
            try:
                _cache_handle.close()
            except Exception:
                pass
            _cache_handle = None
        _cache_path = Path(path) if path is not None else None


def _publish(event: dict) -> None:
    """Append to history, write to disk cache (if enabled), and fan-out."""
    with _history_lock:
        _history.append(event)

    # Disk cache: open lazily, never raise (tracing must never break the host).
    if _cache_path is not None:
        global _cache_handle
        try:
            with _cache_lock:
                if _cache_handle is None:
                    _cache_path.parent.mkdir(parents=True, exist_ok=True)
                    _cache_handle = _cache_path.open("a", encoding="utf-8")
                _cache_handle.write(json.dumps(event, default=str) + "\n")
                _cache_handle.flush()
        except Exception:
            pass

    with _subs_lock:
        # Copy under the lock; push outside to keep the critical section
        # short. A dead subscriber with a full queue just drops events.
        subs = list(_subscribers)
    for q in subs:
        try:
            q.put_nowait(event)
        except queue.Full:
            pass


def events() -> List[dict]:
    """Snapshot of the runtime history (for tests / debugging)."""
    with _history_lock:
        return list(_history)


def runs() -> List[dict]:
    """Snapshot of completed top-level runs, newest first.

    A run is created whenever a traced call whose ``parent is None``
    returns (successfully or with an exception). Each run carries a
    compact summary — enough for the UI to render a log-style list
    without re-walking the event ring.
    """
    with _runs_lock:
        # Reverse so the UI gets newest-first without having to sort.
        return list(reversed(_runs))


def run_events(run_id: int) -> List[dict]:
    """Return the events belonging to run ``run_id`` that are still in
    the history ring. Older runs may return fewer events than their
    original ``events_count`` — that's expected when the 2_000-event
    window has rolled past them."""
    with _history_lock:
        snapshot = list(_history)
    return _descendant_events(snapshot, run_id)


def _descendant_events(snapshot: List[dict], root_id: int) -> List[dict]:
    """Return every event whose id descends from ``root_id`` via the
    parent pointer. Events in ``_history`` are in causal order (a
    child's call-event is always *after* its parent's call-event),
    so a single forward pass expanding a ``keep`` set is enough."""
    keep = {root_id}
    for e in snapshot:
        if e.get("type") == "call" and e.get("parent") in keep:
            keep.add(e["id"])
    return [e for e in snapshot if e.get("id") in keep]


def _build_run_summary(
    root_id: int,
    root_qname: str,
    started_ts: float,
    duration_ms: float,
    root_error: Optional[str],
) -> dict:
    """Walk the history once to roll up everything the Runs panel needs.

    This runs on the return-event's thread, outside any lock held by
    ``_publish``. It's O(n) in the ring size (~2k) but called only on
    top-level returns (~once per request), so the cost is negligible
    relative to the request itself.
    """
    with _history_lock:
        snapshot = list(_history)
    members = _descendant_events(snapshot, root_id)

    # Distinct qnames participating in this run — the "which nodes" the
    # user asked for. ``dict.fromkeys`` preserves first-seen order, which
    # happens to be call order since events are in causal sequence.
    nodes = list(dict.fromkeys(e["qname"] for e in members))

    # Per-node error rollup: one entry per return event that carried an
    # error, including the qname (for the UI to highlight the node).
    errors: List[Dict[str, Any]] = [
        {"qname": e["qname"], "error": e["error"], "id": e["id"]}
        for e in members
        if e.get("type") == "return" and e.get("error")
    ]

    # Pop the metadata stashed by ``_emit_call`` at root-call start.
    # ``pop`` (not ``get``) because the entry is single-use: once it's
    # in the summary, the side-table entry is garbage.
    with _pending_run_metadata_lock:
        metadata = _pending_run_metadata.pop(root_id, None)

    summary: Dict[str, Any] = {
        "id": root_id,
        "qname": root_qname,
        "started_at": started_ts,
        "ended_at": time.time(),
        "duration_ms": duration_ms,
        "status": "error" if root_error else "ok",
        "error": root_error,
        "events_count": len(members),
        "nodes": nodes,
        "errors": errors,
    }
    if metadata is not None:
        summary["metadata"] = metadata
    return summary


def subscribe() -> "queue.Queue[dict]":
    """Register a new subscriber queue; the server uses this from its WS handler."""
    q: queue.Queue[dict] = queue.Queue(maxsize=1_000)
    with _subs_lock:
        _subscribers.append(q)
    # Replay history so a newly-opened browser tab sees recent activity.
    with _history_lock:
        for ev in list(_history):
            try:
                q.put_nowait(ev)
            except queue.Full:
                break
    return q


def unsubscribe(q: "queue.Queue[dict]") -> None:
    with _subs_lock:
        try:
            _subscribers.remove(q)
        except ValueError:
            pass


# --------------------------------------------------------------------------- #
# The decorator                                                               #
# --------------------------------------------------------------------------- #


def _qualname(fn: Callable[..., Any]) -> str:
    # Mirror the ids produced by the AST analyzer: "module.Class.method".
    mod = getattr(fn, "__module__", "") or ""
    qn = getattr(fn, "__qualname__", fn.__name__)
    return f"{mod}.{qn}" if mod else qn


def _emit_call(
    qname: str,
    args_repr: Optional[Dict[str, str]] = None,
) -> tuple[int, Optional[int], float, float]:
    """Record a "call started" event; return (id, parent_id, t0, started_ts).

    We now return both the monotonic ``t0`` (for duration math) *and*
    the wall-clock ``started_ts`` (for the Runs panel, which shows
    human-friendly "started at" timestamps). Keeping them separate
    avoids the classic drift-when-clocks-step bug you get from mixing
    the two on long-running calls.
    """
    call_id = next(_call_counter)
    parent_id = _current.get()
    t0 = time.perf_counter()
    started_ts = time.time()
    ev: Dict[str, Any] = {
        "type": "call",
        "id": call_id,
        "parent": parent_id,
        "qname": qname,
        "ts": started_ts,
    }
    if args_repr is not None:
        ev["args"] = args_repr
    # Root-level call: snapshot the caller's ``set_run_metadata`` value
    # *now* so later mutations can't retroactively change this run. We
    # stash it in ``_pending_run_metadata`` to hand off to
    # ``_build_run_summary`` at top-level return time, and also inline
    # it on the call event so replayed JSONL caches carry the labels.
    if parent_id is None:
        md = _run_metadata.get()
        if md is not None:
            with _pending_run_metadata_lock:
                _pending_run_metadata[call_id] = md
            ev["metadata"] = md
    _publish(ev)
    return call_id, parent_id, t0, started_ts


def _emit_return(
    call_id: int, parent_id: Optional[int], qname: str, t0: float,
    error: Optional[BaseException] = None,
    result_repr: Optional[str] = None,
    started_ts: Optional[float] = None,
) -> None:
    duration_ms = (time.perf_counter() - t0) * 1_000.0
    err_repr = repr(error) if error is not None else None
    ev: Dict[str, Any] = {
        "type": "return",
        "id": call_id,
        "parent": parent_id,
        "qname": qname,
        "duration_ms": duration_ms,
        "error": err_repr,
        "ts": time.time(),
    }
    if result_repr is not None:
        ev["result"] = result_repr
    _publish(ev)

    # Top-level return → finalize a Run. We do this *after* publishing
    # the return event so subscribers see (a) the last return, then
    # (b) the synthetic "run" marker — matching causal order.
    if parent_id is None and started_ts is not None:
        summary = _build_run_summary(
            call_id, qname, started_ts, duration_ms, err_repr,
        )
        with _runs_lock:
            _runs.append(summary)
        # Fan out a synthetic "run" event so the UI can update its
        # Runs list live without polling ``/api/runs``. Carries the
        # full summary so no extra request is needed.
        _publish({"type": "run", **summary})


def _bind_args(sig: Optional[inspect.Signature], args: tuple, kwargs: dict
               ) -> Dict[str, str]:
    """Map positional + keyword arguments to their *parameter name* then
    produce safe reprs. Falls back to a generic ``argN`` layout if the
    signature is weird (e.g. built-in, C-extension). Defaults are *not*
    materialised — they're static, so the UI already shows them."""
    out: Dict[str, str] = {}
    if sig is not None:
        try:
            bound = sig.bind_partial(*args, **kwargs)
            for name, value in bound.arguments.items():
                out[name] = _safe_repr(value)
            return out
        except TypeError:
            pass
    for i, v in enumerate(args):
        out[f"arg{i}"] = _safe_repr(v)
    for k, v in kwargs.items():
        out[k] = _safe_repr(v)
    return out


def trace(fn: F) -> F:
    """Decorate ``fn`` so every invocation shows up in the live graph.

    Works on regular functions, ``async def`` functions, and methods.
    Using ``functools.wraps`` means tools that introspect your code
    (FastAPI's dependency system, Pydantic, etc.) keep working.
    """
    qname = _qualname(fn)
    # Inspecting the signature once, at decoration time, is cheap and
    # means the hot path just calls ``sig.bind_partial``. If signature
    # introspection fails (rare — e.g. some C functions) we fall back to
    # positional/keyword naming at call time.
    try:
        _sig: Optional[inspect.Signature] = inspect.signature(fn)
    except (TypeError, ValueError):
        _sig = None

    # NOTE on try/except/return: Python skips the ``else`` clause of a
    # ``try`` when the ``try`` body executes ``return``. So we can't use
    # ``else`` to emit the success return-event. Emitting inside the
    # ``try`` just before ``return`` is the idiomatic fix.

    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            ar = _bind_args(_sig, args, kwargs) if _CAPTURE else None
            call_id, parent_id, t0, started_ts = _emit_call(qname, ar)
            token = _current.set(call_id)   # push onto logical stack
            try:
                result = await fn(*args, **kwargs)
                rr = _safe_repr(result) if _CAPTURE else None
                _emit_return(call_id, parent_id, qname, t0,
                             result_repr=rr, started_ts=started_ts)
                return result
            except BaseException as e:
                _emit_return(call_id, parent_id, qname, t0,
                             error=e, started_ts=started_ts)
                raise
            finally:
                _current.reset(token)       # pop, even on exception
        return async_wrapper  # type: ignore[return-value]

    @functools.wraps(fn)
    def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        ar = _bind_args(_sig, args, kwargs) if _CAPTURE else None
        call_id, parent_id, t0, started_ts = _emit_call(qname, ar)
        token = _current.set(call_id)
        try:
            result = fn(*args, **kwargs)
            rr = _safe_repr(result) if _CAPTURE else None
            _emit_return(call_id, parent_id, qname, t0,
                         result_repr=rr, started_ts=started_ts)
            return result
        except BaseException as e:
            _emit_return(call_id, parent_id, qname, t0,
                         error=e, started_ts=started_ts)
            raise
        finally:
            _current.reset(token)

    return sync_wrapper  # type: ignore[return-value]


def module_trace(module: Any) -> None:
    """Wrap every top-level function and method of ``module`` with :func:`trace`.

    This is the "give me everything" mode. Only touches attributes the
    module actually *defines* (i.e. ``obj.__module__ == module.__name__``),
    so imported helpers don't get double-wrapped.
    """
    mod_name = getattr(module, "__name__", None)
    for name, obj in list(vars(module).items()):
        if name.startswith("_"):
            continue
        if inspect.isfunction(obj) and getattr(obj, "__module__", None) == mod_name:
            setattr(module, name, trace(obj))
        elif inspect.isclass(obj) and getattr(obj, "__module__", None) == mod_name:
            for mname, method in list(vars(obj).items()):
                if mname.startswith("_"):
                    continue
                if inspect.isfunction(method):
                    setattr(obj, mname, trace(method))


# --------------------------------------------------------------------------- #
# Replay                                                                      #
# --------------------------------------------------------------------------- #


def replay(
    path: str | os.PathLike,
    *,
    speed: float = 1.0,
    in_thread: bool = True,
) -> Optional[threading.Thread]:
    """Re-emit a cached event stream so the live UI can replay history.

    Args:
        path:    A JSONL file produced by :func:`set_cache`.
        speed:   Playback speed multiplier. ``2.0`` = twice as fast,
                 ``0`` (or negative) = "as fast as possible".
        in_thread: When True (default) we replay from a daemon thread so
                 the caller doesn't block. Set False for synchronous use
                 (handy in tests).

    The file is read up-front so callers can safely append to it while
    we replay — we won't see the new events, which is the right semantic
    for "replay this snapshot".
    """
    p = Path(path)
    events_to_replay: List[dict] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                events_to_replay.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # skip corrupt lines rather than abort the replay

    def _run() -> None:
        if not events_to_replay:
            return
        # Use the first event's timestamp as the time origin so we
        # preserve relative spacing regardless of the absolute clock.
        t0_event = events_to_replay[0].get("ts", time.time())
        t0_wall = time.time()
        for ev in events_to_replay:
            if speed > 0:
                target = t0_wall + (ev.get("ts", t0_event) - t0_event) / speed
                delta = target - time.time()
                if delta > 0:
                    time.sleep(delta)
            # Tag the event so the UI can distinguish replay from live.
            replay_ev = dict(ev, replay=True)
            _publish(replay_ev)

    if in_thread:
        t = threading.Thread(target=_run, name="evariste-replay", daemon=True)
        t.start()
        return t
    _run()
    return None
