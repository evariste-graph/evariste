"""Savings: graph reads are credited from the provider's token usage."""
from __future__ import annotations

import asyncio
from pathlib import Path

import httpx

from evariste.graph.model import Graph, Node
from evariste.analysis.savings import credit_turn
from evariste.services.agent_providers import complete_openai, parse_provider_usage
from evariste.repositories import Store


def _graph() -> Graph:
    path = "/repo/pkg/mod.py"
    # 4_000 characters. The provider's rate scales this, not a
    # fixed tokens-per-line guess.
    graph = Graph()
    graph.add_node(Node(
        id="pkg.mod.work",
        label="work",
        kind="function",
        file=path,
        line=1,
        end_line=100,
    ))
    graph.sources[path] = "x" * 4000
    return graph


def _usage_for_excerpt() -> list:
    # Next prompt grew by 80 tokens after a 20-token tool call.
    # 1100 - 1000 - 20 = 80. That 80 covers the tool text.
    return [
        {"input_tokens": 1000, "output_tokens": 20},
        {"input_tokens": 1100, "output_tokens": 40},
    ]


def test_excerpt_savings_use_the_provider_token_delta() -> None:
    content = "y" * 400
    saved = credit_turn(
        [{
            "name": "excerpt",
            "arguments": {"id": "pkg.mod.work"},
            "content": content,
            "round": 0,
        }],
        _graph(),
        _usage_for_excerpt(),
    )
    # (4000 * 80) // 400 - 80 = 720
    assert saved["tokens_saved"] == 720
    assert saved["seconds_saved"] == (720 * 8) // 1000
    assert saved["tool_calls"] == 1
    assert saved["files"] == 1


def test_two_tools_on_the_same_file_share_one_baseline() -> None:
    saved = credit_turn(
        [
            {"name": "inspect", "arguments": {"id": "pkg.mod.work"}, "content": "a" * 200, "round": 0},
            {"name": "excerpt", "arguments": {"id": "pkg.mod.work"}, "content": "b" * 200, "round": 0},
        ],
        _graph(),
        _usage_for_excerpt(),
    )
    # Same 80-token growth, 400 tool chars, one 4000-char file.
    assert saved["tokens_saved"] == 720
    assert saved["files"] == 1
    assert saved["tool_calls"] == 2


def test_detail_explains_the_number(tmp_path: Path) -> None:
    saved = credit_turn(
        [{"name": "excerpt", "arguments": {"id": "pkg.mod.work"}, "content": "y" * 400, "round": 0}],
        _graph(),
        _usage_for_excerpt(),
    )
    d = saved["detail"]
    # 80 graph tokens for 400 chars; the 4000-char file at that rate is 800.
    assert (d["graph_tokens"], d["graph_chars"], d["file_chars"], d["file_tokens"]) == (80, 400, 4000, 800)
    assert d["file_tokens"] - d["graph_tokens"] == saved["tokens_saved"]
    assert d["steps"] == [{
        "tool": "excerpt", "target": "pkg.mod.work", "result_chars": 400,
        "files": [{"path": "repo/pkg/mod.py", "chars": 4000, "read_anyway": False}],
        "measured": True,
    }]
    store = Store(db_path=tmp_path / "d.db")
    tenant, _ = store.tenants.create(email="d@example.com", display_name="t")
    store.savings.log(tenant.id, "p1", tokens_saved=720, seconds_saved=5,
                      tool_calls=1, detail=d)
    assert store.savings.list(tenant.id, "p1")[0].detail == d


def test_missing_usage_records_no_tokens() -> None:
    saved = credit_turn(
        [{
            "name": "excerpt",
            "arguments": {"id": "pkg.mod.work"},
            "content": "y" * 400,
            "round": 0,
        }],
        _graph(),
    )
    assert saved["tokens_saved"] == 0
    assert saved["seconds_saved"] == 0
    assert saved["tool_calls"] == 1
    assert saved["files"] == 0


def test_read_file_is_not_credited() -> None:
    saved = credit_turn(
        [{
            "name": "read_file",
            "arguments": {"path": "pkg/mod.py"},
            "content": "x" * 400,
            "round": 0,
        }],
        _graph(),
        _usage_for_excerpt(),
    )
    assert saved["tokens_saved"] == 0
    assert saved["tool_calls"] == 0
    assert saved["files"] == 0


def test_a_file_read_whole_anyway_earns_nothing() -> None:
    saved = credit_turn(
        [
            {"name": "excerpt", "arguments": {"id": "pkg.mod.work"}, "content": "y" * 400, "round": 0},
            {"name": "read_file", "arguments": {"path": "repo/pkg/mod.py"}, "content": "x" * 4000, "round": 1},
        ],
        _graph(),
        _usage_for_excerpt() + [{"input_tokens": 2200, "output_tokens": 10}],
    )
    assert saved["tokens_saved"] == 0
    assert saved["detail"]["steps"][0]["files"][0]["read_anyway"] is True


def test_a_mixed_round_bills_the_graph_its_share_only() -> None:
    # One round ran an excerpt (400 chars) and a read_file (1200 chars):
    # the 80-token growth is split 1 : 3, so the graph cost 20 tokens.
    saved = credit_turn(
        [
            {"name": "excerpt", "arguments": {"id": "pkg.mod.work"}, "content": "y" * 400, "round": 0},
            {"name": "read_file", "arguments": {"path": "other/x.py"}, "content": "x" * 1200, "round": 0},
        ],
        _graph(),
        _usage_for_excerpt(),
    )
    assert saved["detail"]["graph_tokens"] == 20
    # 4000 chars at 20 tokens / 400 chars = 200; minus the 20 spent.
    assert saved["tokens_saved"] == 180


def test_recall_costs_without_standing_in_for_a_file() -> None:
    # recall (400 chars) and excerpt (400 chars) in one round: both cost.
    saved = credit_turn(
        [
            {"name": "recall", "arguments": {"query": "work"}, "content": "r" * 400, "round": 0},
            {"name": "excerpt", "arguments": {"id": "pkg.mod.work"}, "content": "y" * 400, "round": 0},
        ],
        _graph(),
        _usage_for_excerpt(),
    )
    # 80 tokens for 800 chars; the 4000-char file is 400 tokens; 400 - 80.
    assert saved["tokens_saved"] == 320
    assert saved["tool_calls"] == 2


def test_a_recall_card_stands_in_for_the_files_it_names() -> None:
    import json
    card = json.dumps({"change_map": "- calls: work @ repo/pkg/mod.py:1-100  id=pkg.mod.work\n" + "c" * 300})
    saved = credit_turn(
        [{"name": "recall", "arguments": {"query": "work"}, "content": card, "round": 0}],
        _graph(),
        _usage_for_excerpt(),
    )
    assert saved["tool_calls"] == 1 and saved["files"] == 1
    assert saved["tokens_saved"] > 0


def test_an_estimate_stands_in_for_per_request_counts() -> None:
    # Cursor reports one total: 400 chars of graph text at 4 a token is 100
    # tokens; the 4000-char file at that rate is 1000.
    saved = credit_turn(
        [{"name": "excerpt", "arguments": {"id": "pkg.mod.work"}, "content": "y" * 400, "round": 0}],
        _graph(),
        [{"input_tokens": 50_000, "output_tokens": 900}],
        estimate=True,
    )
    assert saved["tokens_saved"] == 900
    assert saved["detail"]["estimated"] is True
    assert credit_turn(
        [{"name": "excerpt", "arguments": {"id": "pkg.mod.work"}, "content": "y" * 400, "round": 0}],
        _graph(),
    )["tokens_saved"] == 0


def test_a_spared_file_is_also_spared_from_every_later_request() -> None:
    # Four requests: the excerpt's result rides requests 1, 2 and 3, and so
    # would the 4000-char file. Once: 800 - 80 = 720; three times: 2160.
    saved = credit_turn(
        [{"name": "excerpt", "arguments": {"id": "pkg.mod.work"}, "content": "y" * 400, "round": 0}],
        _graph(),
        _usage_for_excerpt() + [{"input_tokens": 1200, "output_tokens": 30},
                                {"input_tokens": 1300, "output_tokens": 10}],
    )
    assert (saved["once_tokens"], saved["resent_tokens"]) == (720, 1440)
    assert saved["tokens_saved"] == 2160
    assert saved["seconds_saved"] == (720 * 8) // 1000


def test_resends_stop_where_the_loop_stubs_old_results() -> None:
    from evariste.analysis.savings import RESEND_CAP

    usage = _usage_for_excerpt() + [{"input_tokens": 1200 + 100 * i, "output_tokens": 10}
                                    for i in range(20)]
    saved = credit_turn(
        [{"name": "excerpt", "arguments": {"id": "pkg.mod.work"}, "content": "y" * 400, "round": 0}],
        _graph(), usage)
    assert saved["tokens_saved"] == 720 * RESEND_CAP


def test_spared_tokens_are_priced_first_read_then_cached() -> None:
    from evariste.services.project_ask import usd_saved

    # Opus 5.5 input is $4 per million: 720 × 1.25 + 1440 × 0.1 = 1044 tokens.
    assert usd_saved("claude-opus-5-5", 720, 1440) == round(1044 * 4 / 1_000_000, 4)
    assert usd_saved("no-such-model", 720, 1440) is None
    assert usd_saved("claude-opus-5-5", 0, 0) is None


def test_get_source_alias_counts_as_excerpt() -> None:
    saved = credit_turn(
        [{
            "name": "get_source",
            "arguments": {"file": "pkg/mod.py"},
            "content": "z" * 400,
            "round": 0,
        }],
        _graph(),
        _usage_for_excerpt(),
    )
    assert saved["tool_calls"] == 1
    assert saved["files"] == 1
    assert saved["tokens_saved"] == 720


def test_parse_provider_usage_covers_the_three_vendors() -> None:
    assert parse_provider_usage({
        "usage": {"prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107},
    }) == {"input_tokens": 100, "output_tokens": 7}
    assert parse_provider_usage({
        "usage": {
            "input_tokens": 40,
            "output_tokens": 5,
            "cache_read_input_tokens": 60,
            "cache_creation_input_tokens": 0,
        },
    }) == {"input_tokens": 100, "output_tokens": 5, "cache_read_tokens": 60, "cache_write_tokens": 0}
    assert parse_provider_usage({
        "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 3, "totalTokenCount": 15},
    }) == {"input_tokens": 12, "output_tokens": 3}
    assert parse_provider_usage({}) == {"input_tokens": 0, "output_tokens": 0}


def test_complete_openai_returns_the_usage_block() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "hi"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        })

    async def run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await complete_openai(
                client=client,
                model="gpt-4o",
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
                api_key="sk-test-not-sent",
            )

    text, calls, usage = asyncio.run(run())
    assert text == "hi"
    assert calls == []
    assert usage == {"input_tokens": 10, "output_tokens": 2}


def test_store_accumulates_project_savings(tmp_path: Path) -> None:
    store = Store(db_path=tmp_path / "s.db")
    tenant, _raw = store.tenants.create(email="save@example.com", display_name="t")
    project = store.projects.create(tenant_id=tenant.id, name="demo", description="")
    empty = store.savings.totals(tenant.id, project.id)
    assert empty == {
        "tokens_saved": 0,
        "seconds_saved": 0,
        "turns": 0,
        "tool_calls": 0,
    }
    store.savings.add_turn(
        tenant.id, project.id,
        tokens_saved=1200, seconds_saved=9, tool_calls=2,
    )
    store.savings.add_turn(
        tenant.id, project.id,
        tokens_saved=300, seconds_saved=2, tool_calls=1,
    )
    totals = store.savings.totals(tenant.id, project.id)
    assert totals["tokens_saved"] == 1500
    assert totals["seconds_saved"] == 11
    assert totals["turns"] == 2
    assert totals["tool_calls"] == 3


def test_estimate_fills_baseline_when_snapshot_has_no_sources() -> None:
    """Cursor turns with no graph.sources must not land as Not measured."""
    from evariste.analysis.savings import ESTIMATE_FILE_MULT, credit_turn

    saved = credit_turn(
        [{
            "name": "excerpt",
            "arguments": {"id": "repo::Some.Symbol"},
            "content": "x" * 400,
            "round": 0,
        }],
        graph=None,
        usage=[],
        estimate=True,
    )
    assert saved["detail"]["file_chars"] >= 400 * ESTIMATE_FILE_MULT
    assert saved["detail"]["baseline_estimated"] is True
    assert saved["detail"]["estimated"] is True
    assert saved["tokens_saved"] > 0


def test_estimate_skips_files_also_read_whole() -> None:
    """Cursor: graph hit on a file also ``read_file``'d earns no synthetic baseline."""
    from evariste.analysis.savings import credit_turn

    g = _graph()
    g.sources["/repo/pkg/tiny.py"] = "t" * 80
    g.add_node(Node(
        id="pkg.tiny", label="t", kind="function",
        file="/repo/pkg/tiny.py", line=1, end_line=2,
    ))
    saved = credit_turn(
        [
            {"name": "excerpt", "arguments": {"id": "pkg.tiny"}, "content": "t" * 40, "round": 0},
            {"name": "excerpt", "arguments": {"id": "pkg.mod.work"}, "content": "y" * 800, "round": 0},
            {"name": "seek", "arguments": {"query": "work"}, "content": "s" * 1200, "round": 0},
            {"name": "read_file", "arguments": {"path": "pkg/mod.py"}, "content": "x" * 4000, "round": 0},
        ],
        g,
        usage=[],
        estimate=True,
    )
    # mod.py was read whole → its excerpt must not get a ~estimate synth.
    for step in saved["detail"]["steps"]:
        if step.get("tool") == "excerpt" and step.get("target") == "pkg.mod.work":
            assert not any(
                f.get("estimated") or str(f.get("path") or "").startswith("~estimate/")
                for f in (step.get("files") or [])
            )
    # seek with no resolved path still gets a conservative estimate; tiny.py is real.
    assert saved["detail"]["file_chars"] >= 80
    assert saved["tokens_saved"] > 0


def test_seek_at_and_non_graph_tools_credit_estimated_turns() -> None:
    import json

    seek_payload = json.dumps({
        "query": "work",
        "count": 1,
        "results": [{"id": "pkg.mod.work", "kind": "function", "score": 10, "at": "repo/pkg/mod.py:1-100"}],
    })
    saved = credit_turn(
        [
            {"name": "env_list", "arguments": {}, "content": "E" * 9000, "round": 0},
            {"name": "seek", "arguments": {"query": "work"}, "content": seek_payload, "round": 0},
            {"name": "flag", "arguments": {"id": "pkg.mod.work"}, "content": "F" * 300, "round": 1},
            {"name": "excerpt", "arguments": {"id": "pkg.mod.work"}, "content": "y" * 200, "round": 2},
            {"name": "annotate", "arguments": {"id": "pkg.mod.work"}, "content": "A" * 300, "round": 3},
        ],
        _graph(),
        [{"input_tokens": 50_000, "output_tokens": 900}],
        estimate=True,
    )
    # env_list / flag / annotate must not dilute graph_chars; seek resolves repo/pkg/mod.py.
    assert saved["tool_calls"] == 2
    assert saved["files"] == 1
    assert saved["detail"]["file_chars"] == 4000
    assert saved["detail"]["graph_chars"] == len(seek_payload) + 200
    assert saved["once_tokens"] > 0
    assert saved["resent_tokens"] > 0
    assert saved["tokens_saved"] == saved["once_tokens"] + saved["resent_tokens"]

