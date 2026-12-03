"""Tests for the runtime tracer."""

import asyncio

import pytest

import evariste
from evariste.runtime import tracer as runtime


def _reset() -> None:
    runtime._history.clear()
    runtime._runs.clear()


def _call_return_events():
    """Events with the synthetic 'run' summary filtered out.

    ``_emit_return`` publishes a 'run' event when a top-level call
    returns — the Runs panel needs it, but the classic tracer tests
    care only about the call/return pair. Keeping the filter in one
    helper means the individual tests don't each have to know about
    this internal detail."""
    return [e for e in runtime.events() if e["type"] in ("call", "return")]


def test_trace_sync_emits_call_and_return() -> None:
    _reset()

    @evariste.trace
    def add(a, b):
        return a + b

    assert add(2, 3) == 5
    kinds = [e["type"] for e in _call_return_events()]
    assert kinds == ["call", "return"]
    ret = _call_return_events()[-1]
    assert ret["qname"].endswith(".add")
    assert ret["error"] is None
    assert ret["duration_ms"] >= 0


def test_trace_sync_records_error() -> None:
    _reset()

    @evariste.trace
    def boom():
        raise ValueError("x")

    with pytest.raises(ValueError):
        boom()

    ret = _call_return_events()[-1]
    assert ret["type"] == "return"
    assert "ValueError" in ret["error"]


def test_trace_tracks_parent_child() -> None:
    _reset()

    @evariste.trace
    def child():
        return 1

    @evariste.trace
    def parent():
        return child()

    parent()
    # We expect 4 call/return events in order: parent-call, child-call,
    # child-return, parent-return. The Runs tracker also emits a 5th
    # synthetic 'run' event after the top-level return — tested
    # separately below, filtered out here via ``_call_return_events``.
    evs = _call_return_events()
    assert [e["type"] for e in evs] == ["call", "call", "return", "return"]
    parent_call, child_call, *_ = evs
    assert child_call["parent"] == parent_call["id"]
    assert parent_call["parent"] is None


def test_capture_args_off_by_default() -> None:
    _reset()

    @evariste.trace
    def add(a, b):
        return a + b

    add(1, 2)
    call, ret = _call_return_events()
    assert "args" not in call
    assert "result" not in ret


def test_capture_args_on() -> None:
    _reset()
    evariste.set_capture(True)
    try:

        @evariste.trace
        def greet(name, *, greeting="hi"):
            return f"{greeting}, {name}"

        greet("ada", greeting="hello")
        call, ret = _call_return_events()
        # Arguments are bound to their declared names:
        assert call["args"] == {"name": "'ada'", "greeting": "'hello'"}
        assert ret["result"] == "'hello, ada'"
    finally:
        evariste.set_capture(False)


def test_capture_args_truncates_long_reprs() -> None:
    _reset()
    evariste.set_capture(True, max_repr=20)
    try:

        @evariste.trace
        def echo(x):
            return x

        echo("a" * 500)
        call = _call_return_events()[0]
        # 20 chars incl. ellipsis.
        assert len(call["args"]["x"]) == 20
        assert call["args"]["x"].endswith("…")
    finally:
        evariste.set_capture(False)


def test_trace_async() -> None:
    _reset()

    @evariste.trace
    async def work():
        await asyncio.sleep(0)
        return "ok"

    assert asyncio.run(work()) == "ok"
    assert [e["type"] for e in _call_return_events()] == ["call", "return"]


# --------------------------------------------------------------------------- #
# Runs tracker                                                                #
# --------------------------------------------------------------------------- #


def test_run_created_on_top_level_success() -> None:
    """A top-level call that returns cleanly yields one 'ok' run."""
    _reset()

    @evariste.trace
    def child():
        return 1

    @evariste.trace
    def root():
        return child()

    root()
    runs_list = runtime.runs()
    assert len(runs_list) == 1
    run = runs_list[0]
    assert run["status"] == "ok"
    assert run["error"] is None
    assert run["qname"].endswith(".root")
    # "nodes" is the distinct qname list, in first-seen order. root
    # called child, so we expect both.
    assert any(q.endswith(".root") for q in run["nodes"])
    assert any(q.endswith(".child") for q in run["nodes"])
    # events_count = call(root) + call(child) + return(child) + return(root).
    assert run["events_count"] == 4


def test_run_captures_nested_error_node() -> None:
    """When a descendant raises, the run is flagged 'error' and the
    offending qname shows up in ``run["errors"]``."""
    _reset()

    @evariste.trace
    def leaf():
        raise ValueError("bad")

    @evariste.trace
    def branch():
        leaf()

    @evariste.trace
    def root():
        branch()

    with pytest.raises(ValueError):
        root()

    runs_list = runtime.runs()
    assert len(runs_list) == 1
    run = runs_list[0]
    assert run["status"] == "error"
    # ``errors`` has one entry per errored return, so every frame on
    # the unwinding stack shows up here — the leaf is the first.
    assert run["errors"], "expected at least one error record"
    leaf_err = run["errors"][0]
    assert leaf_err["qname"].endswith(".leaf")
    assert "ValueError" in leaf_err["error"]


def test_run_not_created_for_nested_calls() -> None:
    """Only the outermost call becomes a run; inner calls don't
    double-count. Guards against accidentally publishing N runs for
    one request."""
    _reset()

    @evariste.trace
    def inner():
        return 1

    @evariste.trace
    def outer():
        return inner() + inner() + inner()

    outer()
    assert len(runtime.runs()) == 1


def test_run_events_returns_matching_subtree() -> None:
    """``run_events(run_id)`` rehydrates only the events of that run,
    even if other traced calls happened before/after."""
    _reset()

    @evariste.trace
    def fn_a():
        return 1

    @evariste.trace
    def fn_b():
        return 2

    fn_a()
    fn_b()
    runs_list = runtime.runs()
    # Newest first: fn_b is index 0, fn_a is index 1.
    assert runs_list[0]["qname"].endswith(".fn_b")
    assert runs_list[1]["qname"].endswith(".fn_a")

    b_events = runtime.run_events(runs_list[0]["id"])
    a_events = runtime.run_events(runs_list[1]["id"])
    # Each sub-slice has exactly its own call + return.
    assert {e["qname"] for e in b_events} == {runs_list[0]["qname"]}
    assert {e["qname"] for e in a_events} == {runs_list[1]["qname"]}
