"""The working protocol every Évariste-connected agent follows.

Sent as MCP ``initialize.instructions`` (Cursor, Claude Code, Codex…) and
prepended to the hosted agent's system prompt. It is guidance; nothing
blocks an edit that skipped a step.
"""
from __future__ import annotations

FLAG_KINDS = (
    "missing_node", "missing_edge", "wrong_link", "stale_graph",
    "tool_gap", "wrong_answer", "other",
)

# The menu: what each tool serves, when to order it, and how big the
# answer is, so an agent can compare before it calls. ``tools/list``
# shows these tools with these lines; every other tool stays callable.
MENU = (
    ("recall", "Start here, once per request.",
     "The change map: every place the request touches across repos (route, service, model, "
     "schema, each app's fetch, type and screen) with exact line ranges, notes, the "
     "contracts the change crosses, and the current code of the small places.", "~5–12k chars"),
    ("excerpt", "You need the code of one place on the map.",
     "That symbol's source with line numbers. Replaces reading the file.", "the symbol's size"),
    ("contracts", "You change a route or the code that fetches it.",
     "Paths, request bodies and response fields of a router. Replaces reading API types.", "~1–4k chars"),
    ("inspect", "You need one symbol's links.",
     "Callers, callees, the frontend function that fetches a route, tests that reach it.", "~1–3k chars"),
    ("trace", "You change a signature or rename.",
     "Every call site with its line.", "~1–4k chars"),
    ("anticipate", "You add a new symbol.",
     "The file and neighbours it belongs with.", "<1k chars"),
    ("seek", "The map missed something.",
     "8 matching symbols, one place each.", "<1k chars"),
    ("react_hooks", "After editing a React file.",
     "Hook dependency and rule problems in that file.", "<1k chars"),
    ("rescan", "After your edits, before a check.",
     "Refreshes the map so checks see your change.", "tiny"),
    ("annotate", "Once at the end, on places you changed.",
     "Saves a one-line note the next request's map will show.", "tiny"),
    ("flag", "The map was wrong or missing something.",
     "Reports it; then carry on with your own tools.", "tiny"),
)
MENU_TOOLS = tuple(name for name, *_ in MENU)


def menu_line(name: str) -> str:
    """The one-line tool description ``tools/list`` shows."""
    for tool, when, gives, size in MENU:
        if tool == name:
            return f"{when} Returns: {gives} ({size})"
    raise KeyError(name)


PROTOCOL = """\
ÉVARISTE — a map of this code (every repo, every link between them). It guides; you edit.

Call `recall` with the request first. It walks the graph for free and returns the change map: each place to change with its exact line range, the contracts the change crosses (route ↔ each app's fetch, response fields, tests), notes, and the current code of the small places. Edit from that code; use `excerpt` for a place it lists without code; open a file only for lines the map does not cover, and `flag` the gap once.

If the prompt already includes a CHANGE MAP, do not call recall, do not Grep, and do not Read a whole file. excerpt the listed ids; edit those paths.

Menu (order what the step needs):
""" + "\n".join(f"- `{n}` — {w} {g} ({s})" for n, w, g, s in MENU) + "\n"
