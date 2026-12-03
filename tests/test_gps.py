"""One GPS paragraph — brief, card, and the markdown files cannot drift."""
from evariste.agent.gps import GPS_MOVE, GPS_RULE, gps_brief, gps_markdown
from evariste.agent.recall import format_recall_card


def test_gps_brief_is_the_shared_rule() -> None:
    payload = gps_brief()
    assert payload == {"move": GPS_MOVE, "rule": GPS_RULE}
    assert "Évariste already ran the map" in GPS_RULE
    assert "Do not grep first" in GPS_RULE
    assert "contracts" in GPS_RULE


def test_a_mapped_turn_forbids_grep_and_whole_file_reads() -> None:
    from evariste.agent.gps import GPS_MAPPED_RULE
    from evariste.services.project_ask import system_prompt

    assert "Do not Grep" in GPS_MAPPED_RULE
    assert "whole file" in GPS_MAPPED_RULE
    mapped = system_prompt("P", "evariste/x", change_map="- calls: foo")
    assert GPS_MAPPED_RULE in mapped and "Do not grep" in mapped
    assert "Call recall with the user task" not in mapped
    bare = system_prompt("P", None)
    assert "Call recall with the user task" in bare
    assert GPS_MAPPED_RULE not in bare
    assert "Do not paste source" in bare


def test_gps_markdown_and_card_repeat_the_same_order() -> None:
    md = gps_markdown()
    assert md.startswith("<!-- evariste-loop -->")
    assert "Évariste already ran the map" in md
    assert "change map" in md
    assert "Do not grep" in md
    card = format_recall_card({
        "query": "auth",
        "hits": [{"id": "app.x", "kind": "function", "file": "a.py", "line": 1}],
    })
    assert "Évariste already ran the map" in card
    assert "do not grep first" in card.lower()
