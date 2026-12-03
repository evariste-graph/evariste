"""Compact, zero-repetition Markdown & table rendering for MCP tool answers.

JSON arrays of objects burn tokens by repeating every key name, quote, brace,
absolute workspace directory, and module prefix on every row.  Every MCP tool
flows through :func:`format_tool_text` so ``content[0].text`` (read by Cursor,
Claude Code, Codex, and Évariste's own ``/ask`` loop) renders:

1. **Repo-relative paths** — never ``/Users/.../workspace/...``.
2. **Factored directory / module prefixes** — shared directories appear once in
   the section header; consecutive rows in the same file use ``"``.
3. **Markdown tables** — column names appear once at the top; empty / zero
   fields (``callees_count: 0``, ``parent: null``, ``via: "call"``) are omitted.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from evariste.graph.model import Graph, current_graph
from evariste.graph.paths import graph_root, rel_path


# --------------------------------------------------------------------------- #
# Path & prefix helpers                                                       #
# --------------------------------------------------------------------------- #


def _at(file: Any, line: Any = None, end_line: Any = None,
        graph: Optional[Graph] = None) -> str:
    p = rel_path(file, graph)
    if not p:
        return f":{line}" if line is not None else "-"
    if line is not None and end_line and int(end_line) > int(line):
        return f"{p}:{line}-{end_line}"
    if line is not None:
        return f"{p}:{line}"
    return p


def split_common_dir(paths: Sequence[str]) -> Tuple[str, List[str]]:
    """Factor out the shared parent folder when >=2 paths live under one directory.

    Returns ``(common_dir, shortened_paths)``.  When all rows live in the exact
    same file, ``common_dir`` is that full file path and ``shortened_paths`` is
    all ``""`` so the caller can drop the ``file`` column completely.
    """
    non_empty = [p for p in paths if p and p != "-"]
    if len(non_empty) < 2:
        return "", list(paths)
    unique = set(non_empty)
    if len(unique) == 1:
        only = next(iter(unique))
        return only, ["" if p == only else p for p in paths]
    dirs = [os.path.dirname(p) for p in non_empty]
    if not all(dirs):
        return "", list(paths)
    try:
        common = os.path.commonpath(dirs).replace("\\", "/").strip("/")
    except ValueError:
        return "", list(paths)
    if not common or common == ".":
        return "", list(paths)
    pref = common + "/"
    shortened = [p[len(pref):] if p.startswith(pref) else p for p in paths]
    return common, shortened


def ditto_column(values: Sequence[str]) -> List[str]:
    """Replace consecutive duplicate non-empty strings with ``"``."""
    out: List[str] = []
    prev: Optional[str] = None
    for v in values:
        if v and v == prev:
            out.append('"')
        else:
            out.append(v)
            if v:
                prev = v
    return out


def _cell(val: Any) -> str:
    if val is None or val == "":
        return "-"
    s = str(val).replace("\r\n", " ").replace("\n", " ").strip()
    return s.replace("|", "\\|") if s else "-"


def md_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    right: Iterable[int] = (),
) -> str:
    """Render a compact pipe table with no padding spaces beyond 1 char."""
    right_set: Set[int] = set(right)
    head = "| " + " | ".join(_cell(h) for h in headers) + " |"
    sep = "|" + "|".join("---:" if i in right_set else "---" for i in range(len(headers))) + "|"
    body = [
        "| " + " | ".join(_cell(c) for c in row) + " |"
        for row in rows
    ]
    return "\n".join([head, sep, *body])


_KIND_SHORT = {
    "function": "fn",
    "endpoint": "ep",
    "class": "cls",
    "module": "mod",
    "global": "var",
}


# --------------------------------------------------------------------------- #
# Per-tool formatters                                                         #
# --------------------------------------------------------------------------- #


def _fmt_recall(payload: Dict[str, Any], _g: Optional[Graph]) -> str:
    card = str(payload.get("change_map") or "").strip()
    if card:
        return card
    return f"recall: 0 matches for {payload.get('query') or ''!r}"


def _fmt_single_excerpt(payload: Dict[str, Any], g: Optional[Graph]) -> str:
    if payload.get("error"):
        return f"error {payload.get('id', '')}: {payload['error']}"
    loc = _at(payload.get("file"), payload.get("start_line"), payload.get("end_line"), g)
    kind = payload.get("kind") or "symbol"
    if payload.get("deduped"):
        note = payload.get("note") or (
            f"already shown ({payload.get('already_shown_mode', 'full')}) "
            f"in {payload.get('already_shown_in', 'session')} "
            f"lines {payload.get('already_shown_lines', '')}; pass force=true to re-read"
        )
        return f"{kind} {payload.get('id', '')} @ {loc} — {note}"
    head = f"{kind} {payload.get('id', '')} @ {loc}"
    if payload.get("route"):
        head += f" [{payload['route']}]"
    if payload.get("mode") == "skeleton":
        head += " [skeleton — pass full=true to edit]"
    lines = [head]
    sig = payload.get("signature")
    if isinstance(sig, dict):
        di = sig.get("di") or []
        if di:
            parts = []
            for item in di:
                chain = " <- ".join(
                    str(step.get("provider") or step.get("qname") or "")
                    for step in (item.get("di_chain") or [])
                    if step.get("provider") or step.get("qname")
                )
                if chain:
                    parts.append(f"{item.get('name')} <- {chain}")
            if parts:
                lines.append("di: " + "; ".join(parts))
        ret_fields = sig.get("returns_fields")
        if isinstance(ret_fields, dict) and ret_fields:
            f_str = ", ".join(f"{k}: {v}" for k, v in list(ret_fields.items())[:16])
            model_q = sig.get("returns_model_qname") or "return"
            short_m = str(model_q).rsplit(".", 1)[-1]
            lines.append(f"returns {short_m}: {f_str}")
    code = payload.get("code")
    if code:
        lines.append(str(code))
    return "\n".join(lines)


def _fmt_excerpt(payload: Dict[str, Any], g: Optional[Graph]) -> str:
    if payload.get("batch") and isinstance(payload.get("items"), list):
        items = payload["items"]
        deduped = int(payload.get("deduped") or 0)
        head = f"excerpt batch ({len(items)} symbols"
        if deduped:
            head += f", {deduped} already shown"
        head += "):"
        blocks = [head] + [_fmt_single_excerpt(it, g) for it in items]
        return "\n\n".join(blocks)
    return _fmt_single_excerpt(payload, g)


def _fmt_annotations_inline(anns: Sequence[Dict[str, Any]]) -> str:
    parts = []
    for a in anns:
        lbl = str(a.get("label") or "")
        notes = str(a.get("notes") or "").strip()
        parts.append(f"{lbl} ({notes})" if notes else lbl)
    return "; ".join(parts)


def _common_dot_prefix(ids: Sequence[str], *, keep_parent: bool = False) -> str:
    """Longest shared ``pkg.sub`` dot-prefix across >=2 dotted identifiers.

    When ``keep_parent=True``, retains at least one ``<module>.<symbol>``
    segment in every shortened identifier so suffix resolution in
    :func:`ensure_node` stays unambiguous across modules.
    """
    if len(ids) < 2 or not all("." in s for s in ids):
        return ""
    prefixes = [s.rsplit(".", 1)[0] for s in ids]
    if keep_parent:
        prefixes = [p.rsplit(".", 1)[0] if "." in p else "" for p in prefixes]
        if not all(prefixes):
            return ""
    cand = os.path.commonprefix(prefixes).rstrip(".")
    if "." in cand and not all(p == cand or p.startswith(cand + ".") for p in prefixes):
        cand = cand.rsplit(".", 1)[0]
    elif cand and not all(p == cand or p.startswith(cand + ".") for p in prefixes):
        cand = ""
    if cand and len(cand) >= 8 and all(s.startswith(cand + ".") for s in ids):
        return cand
    return ""


def _fmt_symbol_list(title: str, items: Sequence[str], total: Optional[int] = None) -> str:
    shown = len(items)
    count_lbl = f"{shown} of {total}" if total and total > shown else str(total or shown)
    pref = _common_dot_prefix(items)
    if pref:
        trimmed = [s[len(pref) + 1:] for s in items]
        return f"{title} ({count_lbl}, prefix {pref}.):\n" + "\n".join(
            f"- {t}" for t in trimmed
        )
    return f"{title} ({count_lbl}):\n" + "\n".join(f"- {s}" for s in items)


def _fmt_inspect(payload: Dict[str, Any], g: Optional[Graph]) -> str:
    kind = payload.get("kind") or "node"
    nid = payload.get("id") or ""
    loc = _at(payload.get("file"), payload.get("line"), None, g)
    head = f"{kind} {nid}"
    if loc and loc != "-":
        head += f" @ {loc}"
    if payload.get("route"):
        head += f" [{payload['route']}]"
    sections: List[str] = [head]

    meta_bits: List[str] = []
    if payload.get("annotation") and payload.get("annotation") != "sql_table":
        meta_bits.append(f"tag={payload['annotation']}")
    if payload.get("value"):
        meta_bits.append(f"value={payload['value']}")
    reads_n = int(payload.get("reads_count") or 0)
    writes_n = int(payload.get("writes_count") or 0)
    if reads_n:
        meta_bits.append(f"reads={reads_n}")
    if writes_n:
        meta_bits.append(f"writes={writes_n}")
    if meta_bits:
        sections.append(", ".join(meta_bits))

    anns = payload.get("annotations") or []
    if anns:
        sections.append("notes: " + _fmt_annotations_inline(anns))

    callers = payload.get("callers") or []
    if callers:
        sections.append(_fmt_symbol_list("callers", callers, payload.get("callers_count")))

    callees = payload.get("callees") or []
    if callees:
        sections.append(_fmt_symbol_list("callees", callees, payload.get("callees_count")))

    http_callers = payload.get("http_callers") or []
    if http_callers:
        rows = [
            (c.get("id"), ",".join(str(x) for x in (c.get("call_lines") or [])))
            for c in http_callers
        ]
        sections.append(
            f"http_callers ({len(rows)}):\n" + md_table(["caller", "lines"], rows)
        )

    http_hits = payload.get("http_hits") or []
    if http_hits:
        rows = [
            (c.get("id"), ",".join(str(x) for x in (c.get("call_lines") or [])))
            for c in http_hits
        ]
        sections.append(
            f"http_hits ({len(rows)}):\n" + md_table(["endpoint", "lines"], rows)
        )
    elif payload.get("http_calls"):
        hc = payload["http_calls"]
        rows = [(c.get("method"), c.get("url"), c.get("line")) for c in hc]
        sections.append(
            f"http_calls ({len(rows)}):\n"
            + md_table(["method", "url", "line"], rows, right=(2,))
        )

    sql = payload.get("sql_table")
    if isinstance(sql, dict):
        sql_rows = []
        for w in sql.get("writers") or []:
            sql_rows.append(("write", w.get("id"), ",".join(str(x) for x in (w.get("lines") or []))))
        for r in sql.get("readers") or []:
            sql_rows.append(("read", r.get("id"), ",".join(str(x) for x in (r.get("lines") or []))))
        if sql_rows:
            sections.append("sql_table:\n" + md_table(["mode", "symbol", "lines"], sql_rows))
        else:
            sections.append("sql_table: 0 readers/writers")

    tests = list(payload.get("tests") or [])
    if tests:
        # Sort by (hops, file, line) so same-file rows stay contiguous and in line order.
        tests.sort(
            key=lambda t: (
                int(t.get("hops") or 0),
                rel_path(t.get("file"), g),
                int(t.get("line") or 0),
                str(t.get("id") or ""),
            )
        )
        raw_files = [rel_path(t.get("file"), g) for t in tests]
        common, short_files = split_common_dir(raw_files)
        single_file = bool(common) and all(sf == "" for sf in short_files)
        ditto_files = ditto_column(short_files)
        hop_labels = [
            f"{t.get('hops')} ({t['via']})"
            if t.get("via") and t.get("via") != "call"
            else str(t.get("hops") or "")
            for t in tests
        ]
        uniform_hops = hop_labels[0] if len(set(hop_labels)) == 1 and hop_labels[0] else ""
        t_rows = []
        for idx, t in enumerate(tests):
            tid = str(t.get("id") or "")
            # File column already gives the module path; keep only the test function name.
            tname = tid.rsplit(".", 1)[-1] if raw_files[idx] else tid
            row: List[Any] = [] if single_file else [ditto_files[idx] or "-"]
            row.extend([t.get("line"), tname])
            if not uniform_hops:
                row.append(hop_labels[idx])
            t_rows.append(row)
        meta = [str(len(tests))]
        if uniform_hops:
            meta.append(f"hops={uniform_hops}")
        if single_file:
            meta.append(f"in {common}")
        elif common:
            meta.append(f"under {common}/")
        cols = ([] if single_file else ["file"]) + ["line", "test"] + ([] if uniform_hops else ["hops"])
        line_col = 0 if single_file else 1
        sections.append(
            f"tests ({', '.join(meta)}):\n" + md_table(cols, t_rows, right=(line_col,))
        )

    return "\n\n".join(sections)


def _split_at(at_str: str) -> Tuple[str, str]:
    """Split ``path/to/file.py:12-34`` into ``('path/to/file.py', '12-34')``."""
    if not at_str or at_str == "-":
        return "", ""
    if ":" in at_str:
        fpart, lpart = at_str.rsplit(":", 1)
        if lpart.replace("-", "").isdigit():
            return fpart, lpart
    return at_str, ""


def _fmt_seek(payload: Dict[str, Any], g: Optional[Graph]) -> str:
    results = payload.get("results") or []
    q = payload.get("query") or ""
    if not results:
        return f"seek {q!r}: 0 hits."
    raw_ats = [
        rel_path(r["at"], g) if "at" in r else _at(r.get("file"), r.get("line"), None, g)
        for r in results
    ]
    split_pairs = [_split_at(a) for a in raw_ats]
    raw_files = [fp for fp, _ in split_pairs]
    line_parts = [lp for _, lp in split_pairs]
    common, short_files = split_common_dir(raw_files)
    single_file = bool(common) and all(sf == "" for sf in short_files)
    ditto_files = ditto_column(short_files)

    raw_ids = [str(r.get("id") or "") for r in results]
    id_pref = _common_dot_prefix(raw_ids, keep_parent=True)

    has_route = any(r.get("route") for r in results)
    headers = ["score", "kind", "id", "lines" if single_file else "at"] + (["route"] if has_route else [])
    rows = []
    for idx, r in enumerate(results):
        k = _KIND_SHORT.get(str(r.get("kind") or ""), str(r.get("kind") or ""))
        lp = line_parts[idx]
        if single_file:
            loc = lp or "-"
        else:
            df = ditto_files[idx]
            loc = f"{df}:{lp}" if (df and lp) else (df or (f":{lp}" if lp else "-"))
        disp_id = raw_ids[idx][len(id_pref) + 1:] if id_pref else raw_ids[idx]
        row: List[Any] = [r.get("score"), k, disp_id, loc]
        if has_route:
            row.append(r.get("route") or "-")
        rows.append(row)
    meta: List[str] = [f"{len(rows)} hits"]
    if single_file:
        meta.append(f"in {common}")
    elif common:
        meta.append(f"under {common}/")
    if id_pref:
        meta.append(f"id prefix {id_pref}.")
    return f"seek {q!r} ({', '.join(meta)}):\n" + md_table(headers, rows, right=(0,))


def _fmt_trace_sites(sites: Sequence[Dict[str, Any]], g: Optional[Graph], heading: str) -> str:
    if not sites:
        return f"{heading}: 0 call sites."
    has_context = any(s.get("context") or s.get("apply_edit_old_string") for s in sites)
    raw_files = [rel_path(s.get("file"), g) for s in sites]
    if has_context:
        blocks = [f"{heading}:"]
        for idx, s in enumerate(sites):
            loc = f"{raw_files[idx] or '<unknown>'}:{s.get('line')}"
            caller = f" ({s['caller']})" if s.get("caller") else ""
            blocks.append(f"--- {loc}{caller}")
            if s.get("context"):
                for cl in s["context"]:
                    blocks.append(f"{cl.get('line')}\t{cl.get('text', '')}")
            elif s.get("apply_edit_old_string"):
                blocks.append(str(s["apply_edit_old_string"]))
            elif s.get("snippet") is not None:
                blocks.append(f"{s.get('line')}\t{s['snippet']}")
        return "\n".join(blocks)

    # Collapse consecutive sites in the same file that share identical snippet,
    # caller, and annotations (e.g. 8 `store: Store = Depends(_get_store)` lines).
    merged: List[Tuple[str, str, str, str, str]] = []
    for idx, s in enumerate(sites):
        f_cur = raw_files[idx]
        ln_cur = str(s.get("line") if s.get("line") is not None else "-")
        snip = (s.get("snippet") or "").strip()
        caller = str(s.get("caller") or "")
        notes = _fmt_annotations_inline(s.get("annotations") or [])
        if merged and merged[-1][0] == f_cur and merged[-1][2] == snip and merged[-1][3] == caller and merged[-1][4] == notes:
            prev_f, prev_lns, prev_s, prev_c, prev_n = merged[-1]
            merged[-1] = (prev_f, f"{prev_lns},{ln_cur}", prev_s, prev_c, prev_n)
        else:
            merged.append((f_cur, ln_cur, snip, caller, notes))

    m_files = [m[0] for m in merged]
    common, short_files = split_common_dir(m_files)
    single_file = bool(common) and all(sf == "" for sf in short_files)
    ditto_files = ditto_column(short_files)
    ditto_snips = ditto_column([m[2] for m in merged])
    has_caller = any(m[3] for m in merged)
    has_anns = any(m[4] for m in merged)

    headers = ([] if single_file else ["file"]) + ["lines", "snippet"]
    if has_caller:
        headers.append("caller")
    if has_anns:
        headers.append("notes")

    rows = []
    for idx, (_, lns, _snip, caller, notes) in enumerate(merged):
        row: List[Any] = [] if single_file else [ditto_files[idx] or "-"]
        row.extend([lns, ditto_snips[idx] or "-"])
        if has_caller:
            row.append(caller or "-")
        if has_anns:
            row.append(notes or "-")
        rows.append(row)

    line_col = 0 if single_file else 1
    if single_file:
        title = f"{heading} (in {common}):"
    else:
        where = f", under {common}/" if common else ""
        title = f"{heading}{where}:"
    return f"{title}\n" + md_table(headers, rows, right=(line_col,))


def _fmt_trace(payload: Dict[str, Any], g: Optional[Graph]) -> str:
    target = payload.get("id") or ""
    count = int(payload.get("count") or 0)
    if count == 0:
        return f"trace {target}: 0 call sites."
    if "groups" in payload:
        groups = payload.get("groups") or []
        parts = [f"trace {target} ({count} sites, {len(groups)} groups):"]
        for grp in groups:
            parts.append(
                _fmt_trace_sites(
                    grp.get("sites") or [],
                    g,
                    f"group {grp.get('label')} ({grp.get('size')} sites)",
                )
            )
        return "\n\n".join(parts)
    return _fmt_trace_sites(payload.get("sites") or [], g, f"trace {target} ({count} sites)")


def _schema_type_str(prop: Dict[str, Any]) -> str:
    if "$ref" in prop:
        t = str(prop["$ref"]).rsplit("/", 1)[-1]
    elif "x-annotation" in prop:
        t = str(prop["x-annotation"])
    elif prop.get("type") == "array":
        inner = _schema_type_str(prop.get("items") or {})
        t = f"{inner}[]"
    else:
        t = str(prop.get("type") or "any")
    if prop.get("nullable") and not t.endswith("?"):
        t += "?"
    return t


def _ref_or_inline(media_Holder: Dict[str, Any]) -> str:
    content = (media_Holder or {}).get("content") or {}
    app_json = content.get("application/json") or {}
    schema = app_json.get("schema") or {}
    return _schema_type_str(schema) if schema else "-"


def _fmt_contracts(payload: Dict[str, Any], _g: Optional[Graph]) -> str:
    if payload.get("error"):
        return f"contracts error: {payload['error']}"
    paths = payload.get("paths") or {}
    op_rows: List[Tuple[str, str, str, str, str]] = []
    op_ids: List[str] = []
    for path, methods in paths.items():
        if not isinstance(methods, dict):
            continue
        for verb, spec in methods.items():
            if not isinstance(spec, dict):
                continue
            op_id = str(spec.get("operationId") or spec.get("summary") or "")
            op_ids.append(op_id)
            body = _ref_or_inline(spec.get("requestBody") or {})
            resps = spec.get("responses") or {}
            resp_spec = resps.get("200") or resps.get("201") or next(iter(resps.values()), {})
            resp = _ref_or_inline(resp_spec if isinstance(resp_spec, dict) else {})
            op_rows.append((verb.upper(), path, op_id, body, resp))

    if not op_rows:
        return "contracts: 0 routes matched scope."

    common_op = ""
    if len(op_ids) >= 2 and all("." in oid for oid in op_ids):
        prefixes = [oid.rsplit(".", 1)[0] for oid in op_ids]
        cand = os.path.commonprefix(prefixes).rstrip(".")
        if "." in cand and not all(p == cand or p.startswith(cand + ".") for p in prefixes):
            cand = cand.rsplit(".", 1)[0]
        if cand and all(oid.startswith(cand + ".") for oid in op_ids):
            common_op = cand

    trimmed_ops = [
        (verb, path, oid[len(common_op) + 1:] if common_op else oid, body, resp)
        for verb, path, oid, body, resp in op_rows
    ]
    scope_note = f", prefix {common_op}." if common_op else ""
    sections = [
        f"contracts ({len(trimmed_ops)} routes{scope_note}):\n"
        + md_table(["method", "path", "handler", "body", "response"], trimmed_ops)
    ]

    schemas = ((payload.get("components") or {}).get("schemas")) or {}
    if schemas:
        s_rows = []
        for sname, sdef in schemas.items():
            if not isinstance(sdef, dict):
                continue
            req = set(sdef.get("required") or ())
            props = sdef.get("properties") or {}
            fields = [
                f"{fname}{'*' if fname in req else ''}: {_schema_type_str(fdef)}"
                for fname, fdef in props.items()
                if isinstance(fdef, dict)
            ]
            s_rows.append((sname, ", ".join(fields) if fields else "-"))
        sections.append(
            f"schemas ({len(s_rows)}):\n"
            + md_table(["model", "fields (*required, ?nullable)"], s_rows)
        )
    return "\n\n".join(sections)


def _fmt_anticipate(payload: Dict[str, Any], g: Optional[Graph]) -> str:
    f = rel_path(payload.get("file"), g)
    state = "new file" if payload.get("new_file") else f"in {payload.get('parent_kind') or 'parent'} {payload.get('parent')}"
    lines = [
        f"anticipate {payload.get('name')} @ {f} ({state}) -> "
        f"{payload.get('predicted_kind')} {payload.get('predicted_id')}"
    ]
    ck = payload.get("child_kinds") or {}
    if ck:
        lines.append("siblings: " + ", ".join(f"{v} {k}" for k, v in ck.items()))
    callees = payload.get("likely_callees") or []
    if callees:
        rows = [
            (
                c.get("id") if isinstance(c, dict) else c,
                c.get("sibling_callers", c.get("count", "-")) if isinstance(c, dict) else "-",
            )
            for c in callees
        ]
        lines.append("likely_callees:\n" + md_table(["callee", "used_by_siblings"], rows, right=(1,)))
    return "\n".join(lines)


def _fmt_react_hooks(payload: Dict[str, Any], g: Optional[Graph]) -> str:
    findings = payload.get("findings") or []
    count = int(payload.get("count") or len(findings))
    if count == 0 or not findings:
        return "react_hooks: 0 findings."
    ats = [_at(f.get("file"), f.get("line"), None, g) for f in findings]
    common, short_ats = split_common_dir(ats)
    rows = []
    for idx, f in enumerate(findings):
        missing = ",".join(f.get("missing") or []) or "-"
        unused = ",".join(f.get("unused") or []) or "-"
        rows.append((
            f.get("kind") or f.get("rule") or "hook",
            short_ats[idx] or os.path.basename(ats[idx]),
            f.get("hook") or "-",
            missing,
            unused,
        ))
    where = f", under {common}/" if common and not all(x == "" for x in short_ats) else ""
    return (
        f"react_hooks ({count} findings{where} — heuristic; verify stable refs):\n"
        + md_table(["rule", "at", "hook", "missing_deps", "unused_deps"], rows)
    )


def _fmt_annotate(payload: Dict[str, Any], _g: Optional[Graph]) -> str:
    ann = payload.get("annotation") or {}
    ver = str(payload.get("snapshot_version") or "")[:12]
    notes = f" — {ann['notes']}" if ann.get("notes") else ""
    if ann.get("target_id"):
        return (
            f"annotated {ann.get('source_id')} --{ann.get('edge_kind')}--> "
            f"{ann.get('target_id')} [{ann.get('label')}]{notes} (v={ver})"
        )
    return f"annotated {ann.get('node_id')} [{ann.get('label')}]{notes} (v={ver})"


def _fmt_forget(payload: Dict[str, Any], _g: Optional[Graph]) -> str:
    return f"forgot {payload.get('id')} [{payload.get('label')}] (removed={payload.get('removed')})"


def _fmt_flag(payload: Dict[str, Any], _g: Optional[Graph]) -> str:
    fid = str(payload.get("id") or "")[:8]
    nxt = payload.get("next") or ""
    return f"flagged (id={fid}, stored={payload.get('stored')}). {nxt}".strip()


def _fmt_brief(payload: Dict[str, Any], g: Optional[Graph]) -> str:
    nodes = payload.get("nodes") or {}
    edges = payload.get("edges") or {}
    lines = [
        f"{payload.get('server', 'evariste')} v{payload.get('version', '?')} "
        f"(nodes={nodes.get('total', 0)}, edges={edges.get('total', 0)})"
    ]
    if payload.get("scanned_path"):
        lines.append(f"path: {payload['scanned_path']}")
    repos = payload.get("repos") or []
    if repos:
        census = payload.get("repo_census") or {}
        lines.append(
            "repos: " + ", ".join(f"{r} ({census.get(r, '?')} nodes)" for r in repos)
        )
    by_n = (nodes.get("by_kind") or {})
    by_e = (edges.get("by_kind") or {})
    if by_n:
        lines.append("nodes_by_kind: " + ", ".join(f"{k}={v}" for k, v in sorted(by_n.items())))
    if by_e:
        lines.append("edges_by_kind: " + ", ".join(f"{k}={v}" for k, v in sorted(by_e.items())))
    bm = (payload.get("bookmarks") or {}).get("by_label") or {}
    if bm:
        lines.append("bookmarks: " + ", ".join(f"{k}={v}" for k, v in list(bm.items())[:12]))
    del g
    return "\n".join(lines)


def _fmt_surface(payload: Dict[str, Any], g: Optional[Graph]) -> str:
    eps = payload.get("endpoints") or []
    if not eps:
        return "surface: 0 endpoints."
    ats = [_at(e.get("file"), e.get("line"), None, g) for e in eps]
    common, short_ats = split_common_dir(ats)
    has_callers = any(e.get("called_from") for e in eps)
    headers = ["route", "id", "at"] + (["http_callers"] if has_callers else [])
    rows = []
    for idx, e in enumerate(eps):
        row: List[Any] = [e.get("route") or "-", e.get("id"), short_ats[idx] or ats[idx]]
        if has_callers:
            cf = e.get("called_from") or []
            row.append(", ".join(str(c.get("id")) for c in cf) if cf else "-")
        rows.append(row)
    where = f", under {common}/" if common and not all(x == "" for x in short_ats) else ""
    return f"surface ({len(rows)} endpoints{where}):\n" + md_table(headers, rows)


def _fmt_dust(payload: Dict[str, Any], g: Optional[Graph]) -> str:
    dead = payload.get("dead") or []
    total = payload.get("total_candidates", len(dead))
    if not dead:
        return "dust: 0 unreferenced functions."
    ats = [_at(d.get("file"), d.get("line"), None, g) for d in dead]
    common, short_ats = split_common_dir(ats)
    rows = [
        (_KIND_SHORT.get(str(d.get("kind") or ""), d.get("kind")), d.get("id"), short_ats[i] or ats[i])
        for i, d in enumerate(dead)
    ]
    where = f", under {common}/" if common and not all(x == "" for x in short_ats) else ""
    return (
        f"dust ({len(rows)} of {total}{where} — verify dynamic dispatch before deleting):\n"
        + md_table(["kind", "id", "at"], rows)
    )


def _fmt_mismatch(payload: Dict[str, Any], g: Optional[Graph]) -> str:
    findings = payload.get("findings") or []
    if not findings:
        return "mismatch: 0 parameter discrepancies."
    rows = [
        (
            f.get("kind"),
            f.get("id"),
            _at(f.get("file"), f.get("line"), None, g),
            f.get("param"),
            f.get("detail"),
        )
        for f in findings
    ]
    return f"mismatch ({len(rows)} findings):\n" + md_table(
        ["kind", "id", "at", "param", "detail"], rows
    )


def _fmt_links(payload: Dict[str, Any], g: Optional[Graph]) -> str:
    target = payload.get("id") or ""
    if "callers" in payload and isinstance(payload["callers"], list):
        items = payload["callers"]
        if not items:
            return f"links {target}: 0 callers."
        if isinstance(items[0], dict) and "source" in items[0]:
            rows = [
                (c.get("source"), ",".join(str(x) for x in (c.get("call_lines") or [])))
                for c in items
            ]
            return f"callers of {target} ({len(rows)}):\n" + md_table(["caller", "lines"], rows)
        rows = [
            (_KIND_SHORT.get(str(c.get("kind") or ""), c.get("kind")), c.get("id"), _at(c.get("file"), c.get("line"), None, g))
            for c in items
        ]
        trunc = " (truncated)" if payload.get("truncated") else ""
        return f"impact of {target} ({len(rows)} transitive callers{trunc}):\n" + md_table(
            ["kind", "id", "at"], rows
        )
    if "callees" in payload and isinstance(payload["callees"], list):
        items = payload["callees"]
        if not items:
            return f"links {target}: 0 callees."
        rows = [
            (c.get("target"), ",".join(str(x) for x in (c.get("call_lines") or [])))
            for c in items
        ]
        return f"callees of {target} ({len(rows)}):\n" + md_table(["callee", "lines"], rows)
    if "edges" in payload and isinstance(payload["edges"], list):
        edges = payload["edges"]
        if not edges:
            return f"neighbors of {target}: 0 edges."
        rows = [
            (e.get("source"), e.get("kind"), e.get("target"), ",".join(str(x) for x in (e.get("call_lines") or [])))
            for e in edges
        ]
        return (
            f"neighbors of {target} (depth={payload.get('depth')}, dir={payload.get('direction')}):\n"
            + md_table(["source", "kind", "target", "lines"], rows)
        )
    return _fmt_generic(payload, g)


def _fmt_mesh(payload: Dict[str, Any], g: Optional[Graph]) -> str:
    svcs = payload.get("services") or []
    dangling = payload.get("dangling_http_calls") or []
    edges = payload.get("cross_service_edges") or []
    head = (
        f"mesh: is_mesh={payload.get('is_mesh')}, services={len(svcs)}, "
        f"cross_edges={len(edges) if isinstance(edges, list) else edges}, "
        f"dangling_fetches={len(dangling)}"
    )
    sections = [head]
    if isinstance(svcs, list) and svcs and isinstance(svcs[0], dict):
        s_rows = [
            (s.get("name") or s.get("repo"), s.get("nodes"), s.get("endpoints"), s.get("http_calls"))
            for s in svcs
        ]
        sections.append(md_table(["service", "nodes", "endpoints", "http_calls"], s_rows, right=(1, 2, 3)))
    if dangling:
        d_rows = [
            (d.get("caller") or d.get("id"), d.get("method"), d.get("url"), _at(d.get("file"), d.get("line"), None, g))
            for d in dangling[:30]
        ]
        sections.append(f"dangling_http_calls ({len(dangling)}):\n" + md_table(["caller", "method", "url", "at"], d_rows))
    return "\n\n".join(sections)


def _fmt_contract_diff(payload: Dict[str, Any], _g: Optional[Graph]) -> str:
    if payload.get("error"):
        return f"contract_diff error: {payload['error']}"
    changes = payload.get("changes") or []
    head = f"contract_diff: verdict={payload.get('verdict')} ({len(changes)} changes)"
    if not changes:
        return head
    rows = [
        (c.get("severity"), c.get("kind"), f"{c.get('method', '')} {c.get('path', '')}".strip(), c.get("detail"))
        for c in changes
    ]
    return head + "\n" + md_table(["severity", "kind", "route", "detail"], rows)


def _fmt_generic(payload: Any, g: Optional[Graph]) -> str:
    """Fallback for secondary tools: drop empty noise, relativize paths, tabulate dict lists."""
    if isinstance(payload, str):
        return payload
    if not isinstance(payload, dict):
        return json.dumps(payload, default=str, ensure_ascii=False, separators=(",", ":"))

    scalars: List[str] = []
    tables: List[str] = []
    for k, v in payload.items():
        if v is None or v == [] or v == {}:
            continue
        if isinstance(v, list) and v and all(isinstance(item, dict) for item in v):
            cols: List[str] = []
            for item in v[:50]:
                for ik, iv in item.items():
                    if iv not in (None, "", [], {}) and ik not in cols:
                        cols.append(ik)
            if cols:
                rows = []
                for item in v[:50]:
                    row = []
                    for col in cols:
                        cell_v = item.get(col)
                        if col in ("file", "path") and isinstance(cell_v, str):
                            cell_v = rel_path(cell_v, g)
                        elif isinstance(cell_v, (dict, list)):
                            cell_v = json.dumps(cell_v, default=str, ensure_ascii=False, separators=(",", ":"))
                        row.append(cell_v)
                    rows.append(row)
                extra = f" (showing 50 of {len(v)})" if len(v) > 50 else f" ({len(v)})"
                tables.append(f"{k}{extra}:\n" + md_table(cols, rows))
                continue
        if isinstance(v, str) and ("\n" in v):
            tables.append(f"{k}:\n{v}")
        elif isinstance(v, (dict, list)):
            scalars.append(f"{k}: {json.dumps(v, default=str, ensure_ascii=False, separators=(',', ':'))}")
        else:
            val = rel_path(v, g) if k in ("file", "path") and isinstance(v, str) else v
            scalars.append(f"{k}={val}")

    parts = []
    if scalars:
        parts.append(", ".join(scalars))
    parts.extend(tables)
    return "\n\n".join(parts) if parts else "ok"


_FORMATTERS = {
    "recall": _fmt_recall,
    "excerpt": _fmt_excerpt,
    "inspect": _fmt_inspect,
    "seek": _fmt_seek,
    "trace": _fmt_trace,
    "contracts": _fmt_contracts,
    "anticipate": _fmt_anticipate,
    "react_hooks": _fmt_react_hooks,
    "annotate": _fmt_annotate,
    "forget": _fmt_forget,
    "flag": _fmt_flag,
    "brief": _fmt_brief,
    "surface": _fmt_surface,
    "dust": _fmt_dust,
    "mismatch": _fmt_mismatch,
    "links": _fmt_links,
    "mesh": _fmt_mesh,
    "contract_diff": _fmt_contract_diff,
}


def format_tool_text(name: str, payload: Any, graph: Optional[Graph] = None) -> str:
    """Render an MCP tool's payload into compact, repetition-free text / tables."""
    if isinstance(payload, str):
        return payload
    try:
        g = graph if graph is not None else current_graph()
    except Exception:
        g = None
    fn = _FORMATTERS.get(name, _fmt_generic)
    try:
        out = fn(payload, g)
    except Exception:
        out = json.dumps(payload, default=str, ensure_ascii=False, separators=(",", ":"))
    if isinstance(payload, dict) and payload.get("ignored_arguments"):
        ignored = ", ".join(str(x) for x in payload["ignored_arguments"])
        out = f"{out}\n(ignored_arguments: {ignored})"
    return out
