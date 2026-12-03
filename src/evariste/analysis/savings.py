"""Token and time the graph saved versus opening the files.

A BYOK turn already receives token counts from the provider. After
a graph read, the next request's prompt is larger by the tokens
that provider counted for the tool result:

    growth = next_input - this_input - this_output

That growth covers some number of characters of tool text. The
same rate, applied to the file text the tool did not send, is the
baseline. Saved tokens are the difference. A response with no
usage block adds nothing — we do not invent a tokenizer — except when
the caller asks for an estimate: a Cursor turn reports one token total
for the whole run, so each round's share is taken at
:data:`CHARS_PER_TOKEN`, and the turn is marked ``estimated``.

Time uses :data:`SECONDS_PER_1K_TOKENS` on that saved count.

Three rules keep the number honest:

* Every graph call costs, including ``recall`` and ``flag`` which
  stand in for no file.
* A round that mixed graph and file tools splits its growth by the
  characters each returned.
* A file the agent also read whole in the same turn earns nothing:
  the graph did not spare it.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional, Set

SECONDS_PER_1K_TOKENS = 8
# The usual rate for code in current tokenizers; only used for an estimate.
CHARS_PER_TOKEN = 4
# Every later request re-sends a tool result, so a file the graph spared is
# also spared from each of them. The chat loop stubs old results (two rounds
# kept, then one batch), so a result rides about this many requests at most.
RESEND_CAP = 5
# When ``estimate`` is on and the snapshot has no source text (or paths did
# not resolve), each graph answer is treated as standing in for this many
# times its own size — typical excerpt ≪ whole file. Marks the turn estimated.
ESTIMATE_FILE_MULT = 6

# Graph reads that stand in for opening a file.
_READ_TOOLS = frozenset({
    "recall", "brief", "seek", "inspect", "excerpt", "anticipate", "trace",
    "links", "pinpoint", "mismatch", "surface", "dust", "streams",
    "mesh", "survey", "audit", "contracts", "react_hooks", "change_pack",
})
# The checkout, runtime, and annotation tools: not graph reads.
FILE_TOOLS = frozenset({"read_file", "write_file", "edit_file", "list_dir", "search"})
_NON_READ_TOOLS = FILE_TOOLS | frozenset({
    "db_list", "db_query", "db_execute", "db_migrate",
    "env_list", "env_set", "env_unset", "run_shell",
    "flag", "annotate", "rescan",
})


def credit_turn(
    calls: Iterable[Dict[str, Any]],
    graph: Any = None,
    usage: Optional[Iterable[Dict[str, Any]]] = None,
    estimate: bool = False,
) -> Dict[str, int]:
    """Sum one chat turn from the provider's own token counts.

    Each call is ``{"name", "arguments", "content", "round"}``.
    ``round`` is the LLM request that asked for the tool.
    ``usage`` is one ``{"input_tokens", "output_tokens"}`` per LLM
    request, in order, including the final answer. ``graph.sources``
    supplies the file text that was not sent. A file with no stored
    source adds nothing.
    """
    calls = list(calls)
    rounds = [dict(row) for row in (usage or [])]
    by_round: Dict[int, List[Dict[str, Any]]] = {}
    round_chars: Dict[int, int] = {}
    read_whole: Set[str] = set()
    counted = 0
    for call in calls:
        name = str(call.get("name") or "")
        index = int(call.get("round") or 0)
        round_chars[index] = round_chars.get(index, 0) + len(str(call.get("content") or ""))
        if name == "read_file":
            args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            if isinstance(args.get("path"), str) and not args.get("start_line"):
                read_whole.add(args["path"])
        if name in _NON_READ_TOOLS or not _is_graph_read(name):
            continue
        counted += 1
        by_round.setdefault(index, []).append(call)

    measured = 0
    tool_chars = 0
    files: Dict[str, int] = {}
    first_round: Dict[str, int] = {}
    graph_by_round: Dict[int, int] = {}
    steps: List[Dict[str, Any]] = []
    for index, round_calls in sorted(by_round.items()):
        growth = _prompt_growth(rounds, index)
        if growth is None and estimate:
            growth = round_chars.get(index, 0) // CHARS_PER_TOKEN or None
        chars = 0
        for call in round_calls:
            content = str(call.get("content") or "")
            chars += len(content)
            name = str(call.get("name") or "")
            args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            stood_in: List[Dict[str, Any]] = []
            if _is_graph_read(name):
                for path in dict.fromkeys(_paths(name, args, content, graph)):
                    size = _char_count(graph, path)
                    if not size:
                        continue
                    anyway = _was_read(path, read_whole)
                    stood_in.append({"path": _short(path), "chars": size, "read_anyway": anyway})
                    if growth is not None and not anyway and size > files.get(path, 0):
                        files[path] = size
                        first_round.setdefault(path, index)
                # Cursor / missing sources: no file sized — estimate a whole-file
                # baseline from the answer size so the ledger is not "Not measured".
                if estimate and growth is not None and not stood_in and content:
                    synth = max(len(content) * ESTIMATE_FILE_MULT, len(content) + 2000)
                    fake = f"~estimate/{name}/{_target(args) or counted}"
                    stood_in.append({
                        "path": fake, "chars": synth, "read_anyway": False, "estimated": True,
                    })
                    if synth > files.get(fake, 0):
                        files[fake] = synth
                        first_round.setdefault(fake, index)
            steps.append({
                "tool": name,
                "target": _target(args),
                "result_chars": len(content),
                "files": stood_in,
                "measured": growth is not None,
            })
        if growth is None or chars <= 0:
            continue
        # A round that also ran file tools: only the graph's share.
        total = max(chars, round_chars.get(index, chars))
        share = growth * chars // total
        measured += share
        graph_by_round[index] = graph_by_round.get(index, 0) + share
        tool_chars += chars

    baseline_estimated = False
    # Estimated turns that only hit files also opened with ``read_file`` still
    # need a baseline, or the ledger shows "Not measured".
    if estimate and measured > 0 and not files:
        for i, step in enumerate(steps):
            for f in step.get("files") or []:
                c = int(f.get("chars") or 0)
                if c <= 0:
                    continue
                p = str(f.get("path") or f"~step/{i}")
                if c > files.get(p, 0):
                    files[p] = c
                    first_round.setdefault(p, 0)
                    baseline_estimated = True
    # Cursor (no per-request usage): if the snapshot sized nothing useful,
    # estimate a whole-file stand-in from each measured graph answer that
    # did not resolve to a file the agent also ``read_file``'d. When the
    # graph hit *was* also read whole, the graph did not spare it — no synth.
    if estimate and measured > 0 and tool_chars > 0:
        probe = sum(files.values())
        if probe * measured // tool_chars <= measured:
            for i, step in enumerate(steps):
                if not step.get("measured"):
                    continue
                result = int(step.get("result_chars") or 0)
                if result <= 0:
                    continue
                stood = list(step.get("files") or [])
                if any(f.get("read_anyway") for f in stood):
                    continue
                useful = [
                    f for f in stood
                    if not f.get("read_anyway")
                    and int(f.get("chars") or 0) > 0
                    and not str(f.get("path") or "").startswith("~estimate/")
                ]
                if useful:
                    continue
                # Conservative stand-in: excerpt ≪ file, but not the aggressive ×6
                # used when sources are totally missing at record time.
                synth = max(result * 2, result + 500)
                fake = f"~estimate/{step.get('tool') or 'tool'}/{i}"
                stood.append({
                    "path": fake, "chars": synth, "read_anyway": False, "estimated": True,
                })
                step["files"] = stood
                if synth > files.get(fake, 0):
                    files[fake] = synth
                    first_round.setdefault(fake, 0)
                    baseline_estimated = True
    file_chars = sum(files.values())
    if any(f.get("estimated") for s in steps for f in (s.get("files") or [])):
        baseline_estimated = True
    total_rounds = len(rounds)
    if estimate and total_rounds <= 1:
        max_call_round = max(by_round.keys(), default=0) + 1
        total_rounds = max(total_rounds, max_call_round, len(calls) if max_call_round <= 1 else 0)
    if measured <= 0 or tool_chars <= 0:
        saved = resent = 0
    else:
        # ``//`` is integer division, so the rate stays a whole token.
        saved = max(0, (file_chars * measured) // tool_chars - measured)
        carried_files = sum(size * _resends(rounds, first_round[p], total_rounds=total_rounds) for p, size in files.items())
        carried_graph = sum(t * _resends(rounds, i, total_rounds=total_rounds) for i, t in graph_by_round.items())
        resent = max(0, (carried_files * measured) // tool_chars - carried_graph - saved)
    return {
        "tokens_saved": saved + resent,
        "seconds_saved": (saved * SECONDS_PER_1K_TOKENS) // 1000,
        "tool_calls": counted,
        "files": len(files),
        "once_tokens": saved,
        "resent_tokens": resent,
        "detail": {
            "graph_tokens": measured,
            "graph_chars": tool_chars,
            "file_chars": file_chars,
            "file_tokens": (file_chars * measured) // tool_chars if tool_chars else 0,
            "once_tokens": saved,
            "resent_tokens": resent,
            "resend_cap": RESEND_CAP,
            "seconds_per_1k_tokens": SECONDS_PER_1K_TOKENS,
            "estimated": estimate or baseline_estimated,
            "baseline_estimated": baseline_estimated,
            "steps": steps[:40],
        },
    }


def _resends(rounds: List[Dict[str, Any]], index: int, *, total_rounds: Optional[int] = None) -> int:
    """Requests that carry a result asked for in request ``index``: every
    later one, up to :data:`RESEND_CAP`. One when the run gave no per-request
    counts (Cursor single-step)."""
    n = total_rounds if total_rounds is not None else len(rounds)
    return max(1, min(RESEND_CAP, n - index - 1))


def _target(args: Dict[str, Any]) -> str:
    for key in ("id", "file", "path", "query", "q", "symbol", "name"):
        val = args.get(key)
        if isinstance(val, str) and val:
            return val[:160]
    return ""


def _was_read(graph_path: str, read_whole: Set[str]) -> bool:
    """Did ``read_file`` open this graph file during the turn?

    Graph paths are absolute scan-time paths; checkout paths start
    with the repo folder. Matching drops that folder.
    """
    norm = graph_path.replace("\\", "/")
    for rel in read_whole:
        rel = rel.replace("\\", "/").lstrip("./")
        tail = rel.split("/", 1)[1] if "/" in rel else rel
        if norm.endswith("/" + rel) or norm.endswith("/" + tail):
            return True
    return False


def _short(path: str) -> str:
    """Last three segments: graph paths are absolute scan-time clones."""
    parts = path.replace("\\", "/").split("/")
    return "/".join(parts[-3:])


def _prompt_growth(rounds: List[Dict[str, Any]], index: int) -> Optional[int]:
    """Tokens the provider counted for the messages added after ``index``.

    The next request's input includes the previous prompt, the
    previous completion, and the tool results. Subtracting the first
    two leaves the tool results, in the provider's tokenizer.
    """
    if index < 0 or index + 1 >= len(rounds):
        return None
    current = rounds[index]
    nxt = rounds[index + 1]
    nxt_input = int(nxt.get("input_tokens") or 0)
    if nxt_input <= 0:
        return None
    growth = (
        nxt_input
        - int(current.get("input_tokens") or 0)
        - int(current.get("output_tokens") or 0)
    )
    return growth if growth > 0 else None


def _is_graph_read(name: str) -> bool:
    from evariste.mcp.registry import LEGACY_TOOL_REMAP, TOOL_ALIASES
    name = TOOL_ALIASES.get(name, name)
    remapped = LEGACY_TOOL_REMAP.get(name)
    if remapped is not None:
        name = remapped[0]
    return name in _READ_TOOLS


def _add_path_hint(found: List[str], graph: Any, raw: str) -> None:
    hint = raw.strip()
    if not hint:
        return
    # Strip ``:line`` / ``:line-end`` suffix from ``at`` strings like ``repo/foo.py:12-40``.
    m = re.match(r"^(.+\.[A-Za-z0-9]+):\d+(?:-\d+)?$", hint)
    if m:
        hint = m.group(1)
    matched = _match_file(graph, hint)
    if matched:
        found.append(matched)
    elif getattr(graph, "sources", None) and hint in graph.sources:
        found.append(hint)


def _paths(
    name: str,
    args: Dict[str, Any],
    content: str,
    graph: Any,
) -> List[str]:
    found: List[str] = []
    node_id = args.get("id")
    if isinstance(node_id, str):
        path = _file_of(graph, node_id)
        if path:
            found.append(path)
    raw_file = args.get("file")
    if isinstance(raw_file, str) and raw_file.strip():
        _add_path_hint(found, graph, raw_file)
    scope = args.get("scope")
    if isinstance(scope, str) and scope.strip():
        path = _file_of(graph, scope)
        if path:
            found.append(path)
        else:
            _add_path_hint(found, graph, scope)
    payload = _json_object(content)
    if payload is None:
        return found
    # ``recall``'s change map names each place as ``@ repo/path.py:12-40``.
    card = payload.get("change_map")
    if isinstance(card, str):
        for rel in dict.fromkeys(_PLACE.findall(card)):
            _add_path_hint(found, graph, rel)
    direct = payload.get("file")
    if isinstance(direct, str):
        _add_path_hint(found, graph, direct)
    for key in (
        "results", "callers", "callees", "http_callers", "call_sites",
        "findings", "neighbors", "neighbours", "endpoints", "places",
    ):
        rows = payload.get(key)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if isinstance(row, str):
                path = _file_of(graph, row)
                if path:
                    found.append(path)
                else:
                    _add_path_hint(found, graph, row)
            elif isinstance(row, dict):
                if isinstance(row.get("file"), str):
                    _add_path_hint(found, graph, row["file"])
                elif isinstance(row.get("at"), str):
                    _add_path_hint(found, graph, row["at"])
                nid = row.get("id") or row.get("node_id") or row.get("node")
                if isinstance(nid, str):
                    path = _file_of(graph, nid)
                    if path:
                        found.append(path)
    # ``name`` is unused beyond the caller already filtering tools.
    del name
    return found


_PLACE = re.compile(r"@ ([^\s:@]+\.[A-Za-z0-9]+):\d+")


def _json_object(content: str) -> Optional[Dict[str, Any]]:
    try:
        payload = json.loads(content)
    except (ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def _file_of(graph: Any, node_id: str) -> Optional[str]:
    if graph is None:
        return None
    node = graph.nodes.get(node_id)
    if node is None:
        return None
    return node.file or None


def _match_file(graph: Any, rel: str) -> Optional[str]:
    if graph is None:
        return None
    needle = rel.replace("\\", "/").lstrip("./")
    if not needle:
        return None
    sources = getattr(graph, "sources", None) or {}
    best: Optional[str] = None
    best_has_src = False
    for node in graph.nodes.values():
        path = node.file or ""
        norm = path.replace("\\", "/")
        if norm.endswith("/" + needle) or norm.endswith(needle):
            has_src = isinstance(sources.get(path), str) and bool(sources.get(path))
            if best is None or (has_src and not best_has_src) or (
                has_src == best_has_src and len(path) < len(best)
            ):
                best = path
                best_has_src = has_src
    if best is None and sources:
        for path in sources:
            norm = path.replace("\\", "/")
            if norm.endswith("/" + needle) or norm.endswith(needle):
                if best is None or len(path) < len(best):
                    best = path
    return best


def _char_count(graph: Any, path: str) -> int:
    """Characters of stored source for ``path``.

    The snapshot keeps the file text. Without that copy there is
    no character count to scale by the provider's token rate.
    """
    if graph is None or not path:
        return 0
    sources = getattr(graph, "sources", None) or {}
    text = sources.get(path)
    if isinstance(text, str) and text:
        return len(text)
    return 0
