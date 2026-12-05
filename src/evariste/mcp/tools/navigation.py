"""Call-graph navigation: callers, callees, call sites, neighbors, impact, endpoints, dead code, source."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from evariste.mcp.context import Context, clip
from evariste.mcp.graph_ops import (
    bfs,
    ensure_node,
    incoming_edges,
    node_out,
    outgoing_edges,
)
from evariste.mcp.tools.search import collect_edge_annotations
from evariste.graph.model import current_graph
from evariste.scanner.source import call_sites as _call_sites
from evariste.scanner.source import get_source as _get_source


def tool_callers(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    target = args["id"]
    ensure_node(target)
    limit = clip(args.get("limit"))
    results = []
    for e in incoming_edges(target, kinds=("call",)):
        entry: Dict[str, Any] = {
            "source": e.source,
            "call_lines": list(e.call_lines),
        }
        # Attach edge annotations only when present — unannotated
        # edges don't get an empty ``annotations: []`` field, keeps
        # payloads small for the (common) un-annotated case.
        edge_anns = collect_edge_annotations(e.source, target, "call")
        if edge_anns:
            entry["annotations"] = edge_anns
        results.append(entry)
        if len(results) >= limit:
            break
    return {"id": target, "count": len(results), "callers": results}


def tool_find_call_sites(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """One-shot navigation tool for refactors: for a target function id,
    return every call site across the project, complete with caller
    qname, file path, line number, **and the exact line snippet**.

    The motivation: a refactor agent doing "rename / change-signature /
    add-param" needs three things per call site to drive a string-based
    edit reliably:

      1. *what file* to open,
      2. *what line* to look at,
      3. *the exact bytes on that line* (so its ``apply_edit``'s
         ``old_string`` matches first try).

    ``callers`` answers (1) + (2). ``get_call_sites`` answers all three
    but only for one (source, target) edge — you need to call it 9
    times for a function with 9 callers, and each call charges full
    context. This tool collapses those 9 round-trips into one.

    The snippet is the file's literal line content (no transform), with
    surrounding context optionally returned via ``context_before`` /
    ``context_after`` for cases where one line isn't enough to make
    ``old_string`` unique (e.g. multiple identical calls in one file).
    """
    target = args["id"]
    ensure_node(target)
    ctx_before = max(0, min(int(args.get("context_before") or 0), 5))
    ctx_after  = max(0, min(int(args.get("context_after")  or 0), 5))
    # Slim mode (default): omit the ``caller`` qname from each entry.
    # The qname is only needed when the agent wants to *understand the
    # call context* — for a refactor that just rewrites every site
    # the same way (e.g. add a kwarg), it's pure token-tax. At N=29
    # callers, dropping ``caller`` saves ~1 KB; combined with
    # context-on-demand it cuts the payload roughly in half.
    include_caller = bool(args.get("include_caller", False))
    # Batching: when ``batch_by`` is set, the response is reshaped
    # into pre-grouped buckets so the calling agent has an explicit,
    # graph-derived schedule to follow ("one batched apply_edit turn
    # per group"). Compared to leaving it to the model's stochastic
    # parallel-tool heuristics, this both (a) cuts variance and (b)
    # keeps the per-turn input bill from ballooning when the GPS
    # response is large.
    #   - "file": one group per file (often too granular at low N
    #     per file, but optimal when each file holds a big chunk).
    #   - "auto": pack files greedily into bins of ~``target_batch_size``
    #     sites each — the recommended default for refactors at N≥10.
    #   - None / unset: legacy flat ``sites`` list (backwards-compat).
    batch_by  = args.get("batch_by")
    target_bs = max(1, int(args.get("target_batch_size") or 10))

    # Lazy-import the parser cache from source.py rather than re-reading
    # files here — that way we share the AST/text cache and stay
    # consistent with how get_source / call_sites work.
    from evariste.scanner.source import _parse_file

    # Cache the file content per path so the second-pass uniqueness
    # check (below) doesn't re-parse: at N=33 with 13 distinct files
    # that's 13 file reads instead of 33.
    file_lines: Dict[str, List[str]] = {}

    def _get_lines(path: str) -> List[str]:
        if path not in file_lines:
            try:
                _, ls = _parse_file(path)
            except (FileNotFoundError, SyntaxError, OSError):
                # The clone is gone on a hosted gateway; the snapshot
                # may still carry the text.
                ls = (current_graph().sources.get(path) or "").splitlines()
            file_lines[path] = ls
        return file_lines[path]

    out: List[Dict[str, Any]] = []
    for e in incoming_edges(target, kinds=("call",)):
        # Collect edge annotations ONCE per edge — they describe
        # the (caller, target) relationship, not individual lines
        # within it. If a caller invokes ``target`` on three lines,
        # all three sites carry the same ``annotations`` list.
        # Looking it up once here (not inside the per-line loop)
        # keeps the token spend linear in edge count, not line
        # count.
        edge_anns = collect_edge_annotations(e.source, target, "call")
        src_node = current_graph().nodes.get(e.source)
        if src_node is None or not src_node.file:
            for ln in e.call_lines:
                entry: Dict[str, Any] = {"file": None, "line": ln, "snippet": None,
                                         "caller": e.source}
                if edge_anns:
                    entry["annotations"] = edge_anns
                out.append(entry)
            continue
        lines = _get_lines(src_node.file)
        for ln in e.call_lines:
            entry = {
                "file": src_node.file,
                "line": ln,
                "snippet": (lines[ln - 1].rstrip("\n")
                            if 0 < ln <= len(lines) else None),
            }
            # Without a snippet the caller id is the only way to reach
            # the site through the graph instead of opening the file.
            if include_caller or entry["snippet"] is None:
                entry["caller"] = e.source
            if ctx_before or ctx_after:
                lo = max(1, ln - ctx_before)
                hi = min(len(lines), ln + ctx_after)
                entry["context"] = [
                    {"line": i, "text": lines[i - 1].rstrip("\n")}
                    for i in range(lo, hi + 1)
                ]
            if edge_anns:
                entry["annotations"] = edge_anns
            out.append(entry)

    # ── uniqueness pass: pre-compute apply_edit_old_string ──────────
    # The whole point of the GPS rail is "give the agent the exact
    # ``old_string`` to drop into apply_edit, with zero ambiguity." If
    # the line snippet alone occurs once in its file we're done. If it
    # occurs multiple times (e.g. five identical
    # ``username = get_user_info(bearer)['usuario']`` lines in
    # payload_builder_dian.py), we expand the window symmetrically by
    # one line at a time until the resulting block is unique. Cap at
    # ±5 lines because beyond that the file is suspicious and a
    # human-driven read_file is the right escape hatch.
    #
    # We only run this when ``batch_by`` is set — that's the mode that
    # promises "no read_file fallback needed." Flat mode keeps the
    # legacy snippet contract so existing callers don't see a payload
    # bump.
    if batch_by:
        # ``_parse_file`` returns lines via ``str.splitlines()`` which
        # strips the trailing newline from every line. To mirror what
        # apply_edit will read off disk (Path.read_text → universal
        # newlines, i.e. ``\n`` separators), we join lines back with
        # ``"\n"`` and use that as the search corpus. Since apply_edit
        # itself does ``read_text(encoding="utf-8")`` the two
        # representations are byte-for-byte equivalent on Python ≥3
        # except for an optional final newline, which we never include
        # in our chosen window anyway.
        sites_by_file: Dict[str, List[Dict[str, Any]]] = {}
        for s in out:
            f = s.get("file")
            if f:
                sites_by_file.setdefault(f, []).append(s)
        for path, sites in sites_by_file.items():
            ls = _get_lines(path)
            if not ls:
                continue
            full_text = "\n".join(ls)
            for s in sites:
                ln = s["line"]
                if not (0 < ln <= len(ls)):
                    continue
                chosen = None
                for w in range(0, 6):
                    lo = max(1, ln - w)
                    hi = min(len(ls), ln + w)
                    block = "\n".join(ls[lo - 1: hi])
                    if not block.strip():
                        continue
                    if full_text.count(block) == 1:
                        chosen = block
                        break
                if chosen is not None:
                    s["apply_edit_old_string"] = chosen

    from evariste.mcp.format import rel_path
    active_g = current_graph()
    for s in out:
        if s.get("file"):
            s["file"] = rel_path(s["file"], active_g)

    if not batch_by:
        return {"id": target, "count": len(out), "sites": out}

    # ── grouping: split ``out`` into pre-batched buckets ────────────
    # First, group by file (always the natural unit — apply_edit acts
    # on one file at a time).
    by_file: Dict[str, List[Dict[str, Any]]] = {}
    for s in out:
        by_file.setdefault(s.get("file") or "<unknown>", []).append(s)

    if batch_by == "file":
        groups = [{"label": f, "size": len(sites), "sites": sites}
                  for f, sites in sorted(by_file.items(),
                                          key=lambda kv: -len(kv[1]))]
    else:  # "auto" (default for graph-guided batching)
        # Greedy bin-packing, first-fit-decreasing. Sort files by site
        # count desc, then keep filling the current bin with whole files
        # until it hits or slightly exceeds ``target_batch_size``. We
        # allow modest overflow rather than start a near-empty bin —
        # one extra apply_edit in a turn is cheap; a whole extra turn
        # of system-prompt+tool-spec re-send is not.
        files_sorted = sorted(by_file.items(), key=lambda kv: -len(kv[1]))
        groups: List[Dict[str, Any]] = []
        bin_sites: List[Dict[str, Any]] = []
        bin_files: List[str] = []
        for f, sites in files_sorted:
            bin_sites.extend(sites)
            bin_files.append(Path(f).name if f != "<unknown>" else f)
            if len(bin_sites) >= target_bs:
                groups.append({
                    "label": " + ".join(bin_files),
                    "size": len(bin_sites),
                    "sites": bin_sites,
                })
                bin_sites, bin_files = [], []
        if bin_sites:
            groups.append({"label": " + ".join(bin_files),
                           "size": len(bin_sites),
                           "sites": bin_sites})

    return {
        "id": target,
        "count": len(out),
        "group_count": len(groups),
        "groups": groups,
        "batch_by": batch_by,
    }


def tool_callees(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    source = args["id"]
    ensure_node(source)
    limit = clip(args.get("limit"))
    results = []
    for e in outgoing_edges(source, kinds=("call",)):
        entry: Dict[str, Any] = {
            "target": e.target,
            "call_lines": list(e.call_lines),
        }
        edge_anns = collect_edge_annotations(source, e.target, "call")
        if edge_anns:
            entry["annotations"] = edge_anns
        results.append(entry)
        if len(results) >= limit:
            break
    return {"id": source, "count": len(results), "callees": results}


def tool_neighbors(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    ensure_node(args["id"])
    depth = clip(args.get("depth"), default=1, cap=4)
    direction = (args.get("direction") or "out").lower()
    if direction not in ("out", "in", "both"):
        raise ValueError("direction must be 'out', 'in', or 'both'")
    kinds = args.get("kinds") or ["call"]
    max_nodes = clip(args.get("limit"), default=50)

    if direction == "both":
        out_nodes, out_edges = bfs(args["id"], direction="out", depth=depth,
                                    kinds=kinds, max_nodes=max_nodes)
        in_nodes, in_edges = bfs(args["id"], direction="in", depth=depth,
                                  kinds=kinds, max_nodes=max_nodes)
        visited_ids = list(dict.fromkeys(out_nodes + in_nodes))
        edges = out_edges + in_edges
    else:
        visited_ids, edges = bfs(args["id"], direction=direction, depth=depth,
                                  kinds=kinds, max_nodes=max_nodes)

    return {
        "id": args["id"],
        "depth": depth,
        "direction": direction,
        "kinds": list(kinds),
        "nodes": [node_out(current_graph().nodes[n]) for n in visited_ids
                  if n in current_graph().nodes],
        "edges": [
            {"source": e.source, "target": e.target, "kind": e.kind,
             "call_lines": list(e.call_lines)}
            for e in edges
        ],
    }


def tool_impact(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Transitively-reverse reachable set on call edges.

    Answers "if I change ``id``, who might I break?". We BFS *in* along
    the call graph with a generous depth so a caller four levels up
    still shows. The result is deduplicated and sorted for stable
    output.
    """
    ensure_node(args["id"])
    depth = clip(args.get("depth"), default=8, cap=20)
    max_nodes = clip(args.get("limit"), default=200)
    visited, _ = bfs(args["id"], direction="in", depth=depth,
                      kinds=("call",), max_nodes=max_nodes)
    callers = [v for v in visited if v != args["id"]]
    callers.sort()
    return {
        "id": args["id"],
        "depth_searched": depth,
        "count": len(callers),
        "callers": [node_out(current_graph().nodes[c]) for c in callers
                    if c in current_graph().nodes],
        "truncated": len(visited) >= max_nodes,
    }


def tool_list_endpoints(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    eps = [n for n in current_graph().nodes.values() if n.kind == "endpoint"]
    eps.sort(key=lambda n: n.route or n.id)
    endpoints = []
    for n in eps:
        item = node_out(n)
        callers = incoming_edges(n.id, kinds=("calls_http",))
        if callers:
            item["called_from"] = [
                {"id": e.source, "call_lines": list(e.call_lines)}
                for e in callers
            ]
        endpoints.append(item)
    return {
        "count": len(endpoints),
        "endpoints": endpoints,
    }


def tool_dead_code(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Functions nothing calls, references or runs; rules in :mod:`evariste.analysis.dead_code`."""
    from evariste.analysis.dead_code import dead_functions

    limit = clip(args.get("limit"), default=100)
    candidates = dead_functions(current_graph())
    out = [node_out(n) for n in candidates[:limit]]
    return {
        "count": len(out),
        "total_candidates": len(candidates),
        "dead": out,
        "note": (
            "Calls, references, tests, decorators, dunders and overrides are "
            "excluded. Dynamic dispatch (getattr, string registries) can still "
            "hide a caller; check before deleting."
        ),
    }


_BATCH_EXCERPT_MAX = 12


def _single_excerpt(node_id: str, args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Fetch one symbol's source (full, AST-skeleton, or 1-line dedup pointer)."""
    from evariste.graph.skeleton import compress_skeleton, source_hash

    ensure_node(node_id)
    g = current_graph()
    try:
        # IMPORTANT: explicitly thread the contextvar's Graph through.
        # ``_get_source``'s default arg is the module-level singleton
        # ``static.GRAPH`` (bound at def time), which on the multi-
        # tenant gateway is *empty* — every per-tenant snapshot lives
        # in the ``_active_graph`` contextvar instead.
        payload = _get_source(node_id, graph=g, include_inspector=False)
    except KeyError:
        raise ValueError(
            f"source unavailable for {node_id!r}: node lacks file/line info "
            "(likely an external reference or class-level symbol)"
        )
    except FileNotFoundError as e:
        raise ValueError(
            f"source unavailable for {node_id!r}: file not on this "
            f"server ({e}). In bridge mode the gateway doesn't carry "
            "the customer's source tree; read the file via your "
            "local file tools instead."
        )

    raw = payload.pop("code", "")
    if payload.get("file"):
        from evariste.mcp.format import rel_path
        payload["file"] = rel_path(payload["file"], g)
    # Drop verbose inspector-only dicts (variables, docstring duplicate, code
    # smells) from MCP excerpt responses so LLMs pay only for the source lines.
    payload.pop("variables", None)
    payload.pop("docstring", None)
    payload.pop("issues", None)
    payload.pop("code_format", None)
    sig = payload.get("signature")
    if isinstance(sig, dict):
        di_params = [
            {"name": p["name"], "di_chain": p["di_chain"]}
            for p in (sig.get("params") or [])
            if p.get("di_chain")
        ]
        lean_sig: Dict[str, Any] = {"name": sig.get("name")}
        if di_params:
            lean_sig["di"] = di_params
        if sig.get("returns_fields"):
            lean_sig["returns_fields"] = sig["returns_fields"]
            lean_sig["returns_model_qname"] = sig.get("returns_model_qname")
        payload["signature"] = lean_sig
    elif sig is None:
        payload.pop("signature", None)

    lines = raw.split("\n")
    start_ln = int(payload.get("start_line") or 1)
    end_ln = int(payload.get("end_line") or (start_ln + len(lines) - 1))
    req_start = args.get("start_line")
    req_end = args.get("end_line")
    slice_lo = 0
    slice_hi = len(lines)
    if req_start is not None:
        try:
            slice_lo = max(0, int(req_start) - start_ln)
        except (TypeError, ValueError):
            pass
    if req_end is not None:
        try:
            slice_hi = min(len(lines), int(req_end) - start_ln + 1)
        except (TypeError, ValueError):
            pass

    eff_start = start_ln + slice_lo
    eff_end = min(end_ln, start_ln + max(slice_lo, slice_hi) - 1) if slice_hi > slice_lo else eff_start
    sliced_lines = lines[slice_lo:max(slice_lo, slice_hi)]
    sliced_raw = "\n".join(sliced_lines)
    full_hash = source_hash(raw)

    want_skeleton = (args.get("skeleton") is True) or (args.get("full") is False)
    want_mode = "skeleton" if want_skeleton else "full"
    force = bool(args.get("force"))

    # Per-session / per-turn deduplication: if the exact unchanged source
    # covering this line range was already shown at equal-or-higher detail,
    # return a 1-line pointer instead of re-sending kilobytes of code.
    if not force:
        prev = ctx.check_shown(
            node_id,
            start_line=eff_start,
            end_line=eff_end,
            want_mode=want_mode,
            sha1=full_hash,
        )
        if prev is not None:
            return {
                "id": node_id,
                "kind": payload.get("kind") or "symbol",
                "file": payload.get("file") or prev.file,
                "start_line": eff_start,
                "end_line": eff_end,
                "deduped": True,
                "already_shown_in": prev.source,
                "already_shown_mode": prev.mode,
                "already_shown_lines": f"{prev.start_line}-{prev.end_line}",
                "note": (
                    f"already shown ({prev.mode}) in {prev.source} "
                    f"lines {prev.start_line}-{prev.end_line}; pass force=true to re-read"
                ),
            }

    if want_skeleton:
        rows, compressed = compress_skeleton(
            sliced_raw, file=str(payload.get("file") or ""), start_line=eff_start,
        )
        payload["code"] = "\n".join(
            (f"{ln}\t{txt}" if ln is not None else f"…\t{txt}")
            for ln, txt in rows
        )
        actual_mode = "skeleton" if compressed else "full"
        payload["mode"] = actual_mode
        if slice_lo > 0 or slice_hi < len(lines):
            payload["start_line"] = eff_start
            payload["end_line"] = eff_end
        ctx.record_shown(
            node_id,
            file=str(payload.get("file") or ""),
            start_line=eff_start,
            end_line=eff_end,
            mode=actual_mode,
            source="excerpt",
            sha1=full_hash,
        )
        return payload

    if args.get("strip_docstring"):
        try:
            import ast as _ast
            tree = _ast.parse(raw)
            for node in tree.body:
                if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                    if (node.body and isinstance(node.body[0], _ast.Expr)
                            and isinstance(node.body[0].value, _ast.Constant)
                            and isinstance(node.body[0].value.value, str)):
                        ds_start = node.body[0].lineno - 1
                        ds_end = (node.body[0].end_lineno or ds_start + 1) - 1
                        kept = [
                            i for i in range(slice_lo, max(slice_lo, slice_hi))
                            if i < ds_start or i > ds_end
                        ]
                        payload["code"] = "\n".join(f"{start_ln + i}\t{lines[i]}" for i in kept)
                        ctx.record_shown(
                            node_id,
                            file=str(payload.get("file") or ""),
                            start_line=eff_start,
                            end_line=eff_end,
                            mode="full",
                            source="excerpt",
                            sha1=full_hash,
                        )
                        return payload
                    break
        except Exception:
            pass

    indices = range(slice_lo, max(slice_lo, slice_hi))
    payload["code"] = "\n".join(f"{start_ln + i}\t{lines[i]}" for i in indices)
    if slice_lo > 0 or slice_hi < len(lines):
        payload["start_line"] = eff_start
        payload["end_line"] = eff_end
    ctx.record_shown(
        node_id,
        file=str(payload.get("file") or ""),
        start_line=eff_start,
        end_line=eff_end,
        mode="full",
        source="excerpt",
        sha1=full_hash,
    )
    return payload


def tool_get_source(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    raw_ids = args.get("ids")
    if isinstance(raw_ids, list) and raw_ids:
        clean_ids: List[str] = []
        for item in raw_ids:
            s = str(item or "").strip()
            if s and s not in clean_ids:
                clean_ids.append(s)
        if not clean_ids:
            raise ValueError("excerpt 'ids' list must contain at least one symbol id")
        truncated = len(clean_ids) > _BATCH_EXCERPT_MAX
        clean_ids = clean_ids[:_BATCH_EXCERPT_MAX]
        items: List[Dict[str, Any]] = []
        for nid in clean_ids:
            try:
                items.append(_single_excerpt(nid, args, ctx))
            except Exception as exc:
                items.append({"id": nid, "error": str(exc)})
        out: Dict[str, Any] = {
            "batch": True,
            "count": len(items),
            "deduped": sum(1 for it in items if it.get("deduped")),
            "items": items,
        }
        if truncated:
            out["truncated"] = True
        return out

    single_id = str(args.get("id") or "").strip()
    if not single_id:
        raise ValueError("excerpt requires 'id' (string) or 'ids' (list of strings)")
    return _single_excerpt(single_id, args, ctx)


def tool_get_call_sites(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    source = args["source"]
    target = args["target"]
    ensure_node(source)
    try:
        # Same contextvar fix as ``tool_get_source`` — without
        # explicitly passing the active Graph, ``call_sites`` looks
        # at the empty module-level GRAPH on the multi-tenant
        # gateway and reports "no edge" for every call.
        return _call_sites(source, target, graph=current_graph())
    except KeyError:
        raise ValueError(f"no edge from {source!r} to {target!r}")
    except FileNotFoundError as e:
        raise ValueError(
            f"source unavailable for caller {source!r}: file not on "
            f"this server ({e}). Bridge mode — read the file via "
            "your local file tools.")
