"""One GPS instruction. The map runs locally; the customer LLM follows it.

Scan, detector labels, and ``recall(prompt)`` are CPU on the graph.
They do not call Anthropic. This module is the single paragraph every
surface repeats so Cursor, Claude Code, brief, and the recall card
cannot drift into a 20-tool scavenger hunt.

Do not put NER or a customer API key on this path.
"""
from __future__ import annotations

GPS_MOVE = "recall"

GPS_RULE = (
    "Évariste already ran the map. Call recall with the user task before Grep or Read: "
    "it returns every place the change touches across repos, the contracts it crosses, "
    "and the current code at those places. Edit from that; excerpt a listed place "
    "without code; open a file only for lines the map does not cover. Do not grep first."
)

# Dashboard turns already ran recall. Repeating GPS_RULE makes Cursor
# "explore" anyway (grep + whole-file Read) and burns millions of tokens.
GPS_MAPPED_RULE = (
    "The CHANGE MAP below is the map for this turn. Do not call recall again. "
    "Do not Grep, glob, or SemanticSearch. Do not Read a whole file. "
    "excerpt the listed ids (or Read only the line ranges the map names). "
    "Edit those paths. seek only if a place the user asked about is missing "
    "from the map. Stop when the mapped places are done."
)

GPS_CARD_LEAD = (
    "ÉVARISTE CHANGE MAP — Évariste already ran the map; this is where the "
    "request lands. Do not grep first."
)

GPS_CARD_STOP = (
    "Read only these line ranges (or excerpt id=…), then edit. "
    "A new route goes next to its 'same router' neighbours."
)

# Same block in AGENTS.md (Cursor) and CLAUDE.md (Claude Code).
# Markers let ``evariste start`` replace the section without duplicating it.
GPS_MARK_BEGIN = "<!-- evariste-loop -->"
GPS_MARK_END = "<!-- /evariste-loop -->"

GPS_INSTRUCTION = (
    "Évariste already ran the map. In Cursor the beforeSubmitPrompt hook injects the "
    "**change map** before you plan; anywhere else, call the `recall` tool with the task "
    "first. The map lists every place the request touches across repos (route, service, "
    "model, schema, each app's fetch, type and screen) with exact line ranges, the "
    "contracts the change crosses, and the current code of the small places. Do not grep "
    "or read the repo to rediscover them: edit from that code, `excerpt` a listed place "
    "without code, and open a file only for lines the map does not cover. `verified` "
    "places are memory from a previous green run; run their `last verify` command. "
    "After tests pass, `evariste stamp --notes \"<verify cmd>\" <node-id>…` so the next "
    "agent starts on the same map. `evariste disable` opts out of local stamps."
)


def gps_brief() -> dict:
    """``brief.gps`` payload — keep this the only legend the model sees."""
    return {"move": GPS_MOVE, "rule": GPS_RULE}


def gps_markdown() -> str:
    """Marked section written into AGENTS.md and CLAUDE.md."""
    return f"{GPS_MARK_BEGIN}\n{GPS_INSTRUCTION}\n{GPS_MARK_END}\n"
