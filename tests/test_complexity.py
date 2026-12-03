"""Local cost score of a change map, model routing and landed checks."""

from __future__ import annotations

import textwrap
from pathlib import Path

from evariste.agent.complexity import landed_checks, pick_model, plan_change
from evariste.agent.recall import format_recall_card, recall
from evariste.scanner.engine import Graph, scan


def _app(tmp_path: Path) -> Graph:
    (tmp_path / "api.py").write_text(textwrap.dedent("""
        from fastapi import APIRouter
        router = APIRouter(prefix="/user")

        def slugify(text):
            return text.lower()

        def label(text):
            return slugify(text)

        @router.get("/orders")
        def list_orders():
            return [label(o) for o in ("A", "B")]

        @router.post("/orders/export")
        def export_orders():
            return slugify("x")
    """).strip())
    (tmp_path / "test_api.py").write_text(textwrap.dedent("""
        from api import slugify

        def test_slugify():
            assert slugify("A") == "a"
    """).strip())
    g = Graph()
    scan(tmp_path, graph=g)
    return g


def test_leaf_with_a_test_is_small_and_a_route_is_hard(tmp_path: Path) -> None:
    g = _app(tmp_path)
    plan = plan_change(g, [{"id": "api.label", "role": "calls"},
                           {"id": "api.list_orders", "role": "route"}])
    by_id = {p["id"]: p for p in plan["places"]}
    assert by_id["api.label"]["tier"] in ("small", "medium")
    assert by_id["api.list_orders"]["score"] > by_id["api.label"]["score"]
    assert plan["tier"] == max((p["tier"] for p in plan["places"]),
                               key=("small", "medium", "hard").index)
    # slugify is called from outside a map that only holds label.
    leaf = plan_change(g, [{"id": "api.slugify", "role": "calls"}])["places"][0]
    assert set(leaf["breaks"]) >= {"api.label", "api.export_orders"}
    assert leaf["tests"] == ["test_api.test_slugify"]


def test_recall_card_carries_cost_breaks_and_stays_in_budget(tmp_path: Path) -> None:
    g = _app(tmp_path)
    payload = recall("slugify order labels", graph=g, stamps=[])
    assert payload["plan"]["tier"] in ("small", "medium", "hard")
    card = format_recall_card(payload)
    assert "cost:" in card
    tight = format_recall_card(payload, budget=300)
    assert len(tight) < len(card) or len(card) <= 300


def test_pick_model_keeps_hard_turns_on_the_chosen_model() -> None:
    assert pick_model("anthropic", "claude-opus-5-5", "hard") == {
        "model": "claude-opus-5-5", "tier": "hard", "routed": False}
    small = pick_model("anthropic", "claude-opus-5-5", "small")
    assert small["routed"] and small["model"] == "claude-haiku-5-5"
    medium = pick_model("anthropic", "claude-opus-5-5", "medium")
    assert medium["routed"] and medium["model"] == "claude-sonnet-5-5"
    cursor = pick_model("cursor", "claude-opus-5-5", "medium",
                        available=["gpt-5.6", "composer-2.5-fast"])
    assert cursor["model"] == "composer-2.5-fast"
    assert not pick_model("openai", "gpt-5.6", "small")["routed"]


def test_landed_checks_flag_a_route_nothing_fetches(tmp_path: Path) -> None:
    g = _app(tmp_path)
    checks = landed_checks(g, ["api.export_orders", "api.slugify"])
    assert any("POST /user/orders/export" in c for c in checks)
    assert not any("slugify" in c for c in checks)
