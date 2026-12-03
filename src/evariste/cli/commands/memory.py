"""``recall``, ``bench``, ``enable``, ``disable``, ``stamp``: local recall, commit benchmark, and verified stamps."""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


def cmd_recall(args: argparse.Namespace) -> int:
    from evariste.agent.recall import format_recall_card, hook_response, recall

    if args.hook:
        raw = sys.stdin.read()
        out = hook_response(raw, root=Path(args.root).resolve())
        sys.stdout.write(json.dumps(out) + "\n")
        return 0
    query = " ".join(args.query).strip()
    if not query:
        print("evariste recall: query is required.", file=sys.stderr)
        return 2
    payload = recall(query, root=Path(args.root).resolve(), limit=args.limit)
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    card = format_recall_card(payload)
    if not card:
        print("no hits")
        return 0
    print(card)
    return 0


def cmd_enable(enabled: bool) -> int:
    from evariste.agent.recall import set_memory_write

    set_memory_write(enabled)
    print("memory write on" if enabled else "memory write off (recall still works)")
    return 0


def cmd_stamp(args: argparse.Namespace) -> int:
    from evariste.agent.recall import (
        memory_write_enabled,
        save_local_stamps,
        stamp_verified,
    )
    from evariste.scanner.cache import scan_cached

    if not memory_write_enabled():
        print(
            "evariste stamp: memory write is off. Run `evariste enable` first.",
            file=sys.stderr,
        )
        return 2
    root = Path(args.root).expanduser().resolve()
    graph = scan_cached([root])
    anns = stamp_verified(args.ids, notes=args.notes, graph=graph)
    if not anns:
        print("evariste stamp: no matching node ids in this graph.", file=sys.stderr)
        return 2
    path = save_local_stamps(root, anns)
    print(f"stamped {len(anns)} node(s) → {path}")
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    p_recall = sub.add_parser(
        "recall",
        help="Seek the graph and print a compact procedure card.",
        description=(
            "Local scan (cached) + seek, with verified stamps floated "
            "to the top. `--hook` reads Cursor hook JSON on stdin and "
            "writes fail-open hook JSON on stdout — no WebSocket."
        ),
    )
    p_recall.add_argument("query", nargs="*", help="Natural-language task.")
    p_recall.add_argument(
        "--root",
        default=".",
        help="Repo to scan. Default: current directory.",
    )
    p_recall.add_argument(
        "--limit", type=int, default=24,
        help="Max hits (default 24).",
    )
    p_recall.add_argument(
        "--json", action="store_true",
        help="Machine-readable hits instead of the card.",
    )
    p_recall.add_argument(
        "--hook", action="store_true",
        help="Cursor beforeSubmitPrompt mode (stdin JSON → stdout JSON).",
    )
    p_recall.set_defaults(func=cmd_recall)

    p = sub.add_parser(
        "enable",
        help="Turn local verified stamps on (the default).",
    )
    p.set_defaults(func=lambda _args: cmd_enable(True))

    p = sub.add_parser(
        "disable",
        help="Memory write off. Recall still works; nothing new is stamped locally.",
    )
    p.set_defaults(func=lambda _args: cmd_enable(False))

    p_stamp = sub.add_parser(
        "stamp",
        help="Mark graph nodes as verified after a green run.",
        description=(
            "Writes .evariste/memory.json. On by default; "
            "`evariste disable` opts out. Dashboard ask always stamps "
            "because the user already submitted the change."
        ),
    )
    p_stamp.add_argument("ids", nargs="+", help="Fully-qualified node ids.")
    p_stamp.add_argument(
        "--notes", default="",
        help="Verify command or why this path worked (≤1 KB).",
    )
    p_stamp.add_argument(
        "--root", default=".",
        help="Repo that owns .evariste/memory.json.",
    )
    p_stamp.set_defaults(func=cmd_stamp)

    p_bench = sub.add_parser(
        "bench",
        help="Benchmark Turn-0 recall against a real git commit (or last N commits).",
        description=(
            "Evaluates Turn-0 `recall` on the parent tree (<sha>~1) of a real git "
            "commit using the commit subject as the query, comparing localized "
            "symbols/files against the commit's actual diff hunks and measuring "
            "Change Map token compression."
        ),
    )
    p_bench.add_argument(
        "commit", nargs="?", default="HEAD",
        help="Git commit SHA or ref to benchmark (default: HEAD).",
    )
    p_bench.add_argument(
        "--root", default=".",
        help="Git repository path (default: current directory).",
    )
    p_bench.add_argument(
        "--sub", default=None,
        help="Optional subdirectory inside the repo to scan (e.g. 'src').",
    )
    p_bench.add_argument(
        "--last", type=int, default=0,
        help="Benchmark across the last N code commits instead of a single commit.",
    )
    p_bench.add_argument(
        "--limit", type=int, default=24,
        help="Max symbols in the recall Change Map (default: 24).",
    )
    p_bench.add_argument(
        "--budget", type=int, default=8000,
        help="Character budget for the Change Map card (default: 8000).",
    )
    p_bench.add_argument(
        "--query", default=None,
        help="Override the query (default: commit subject line).",
    )
    p_bench.add_argument(
        "--json", action="store_true",
        help="Print machine-readable JSON benchmark output.",
    )
    p_bench.set_defaults(func=cmd_bench)


_BENCH_EXTS = (".py", ".ts", ".tsx", ".js", ".jsx", ".cs", ".java", ".dart")
_BENCH_SYM_KINDS = ("function", "endpoint", "class", "method")
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _git_out(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=root, stderr=subprocess.DEVNULL
    ).decode("utf-8", errors="replace")


def _has_parent(root: Path, sha: str) -> bool:
    try:
        subprocess.check_output(
            ["git", "rev-parse", "--verify", f"{sha}~1"],
            cwd=root,
            stderr=subprocess.DEVNULL,
        )
        return True
    except Exception:
        return False


def _parent_diff_hunks(
    root: Path, sha: str, sub: Optional[str]
) -> Dict[str, List[Tuple[int, int]]]:
    spec = [sub] if sub else ["."]
    out = _git_out(root, "diff", "-U0", "--no-renames", f"{sha}~1", sha, "--", *spec)
    hunks: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    cur_file: Optional[str] = None
    for line in out.splitlines():
        if line.startswith("--- a/"):
            cur_file = line[6:].strip()
        elif line.startswith("+++ b/") and cur_file is None:
            cur_file = line[6:].strip()
        elif line.startswith("--- /dev/null"):
            cur_file = None
        elif line.startswith("@@") and cur_file and cur_file.endswith(_BENCH_EXTS):
            m = _HUNK_RE.match(line)
            if m:
                start = int(m.group(1))
                count = int(m.group(2)) if m.group(2) is not None else 1
                hunks[cur_file].append((start, count))
    return hunks


def _truth_from_hunks(
    graph: Any, tree_root: Path, hunks: Dict[str, List[Tuple[int, int]]]
) -> Tuple[Set[str], Set[str], int]:
    by_file: Dict[str, List[Any]] = defaultdict(list)
    real_tree = os.path.realpath(tree_root)
    for node in graph.nodes.values():
        if node.kind in _BENCH_SYM_KINDS and node.file and node.line and node.end_line:
            rel = os.path.relpath(os.path.realpath(node.file), real_tree).replace("\\", "/")
            by_file[rel].append(node)

    truth_syms: Set[str] = set()
    truth_files: Set[str] = set()
    raw_file_chars = 0
    for rel_path, ranges in hunks.items():
        norm_rel = rel_path.replace("\\", "/")
        truth_files.add(norm_rel)
        full_file = tree_root / norm_rel
        if full_file.is_file():
            try:
                raw_file_chars += len(full_file.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                pass
        syms = by_file.get(norm_rel) or []
        file_matched_syms: Set[str] = set()
        for start, count in ranges:
            lo, hi = (start, start) if count == 0 else (start, start + count - 1)
            cands = [s for s in syms if not (hi < s.line or lo > s.end_line)]
            for s in cands:
                if not any(
                    o is not s
                    and o.line >= s.line
                    and o.end_line <= s.end_line
                    and (o.line, o.end_line) != (s.line, s.end_line)
                    for o in cands
                ):
                    file_matched_syms.add(s.id)
        if not file_matched_syms and syms and ranges:
            first_lo = ranges[0][0]
            nearest = min(syms, key=lambda s: min(abs(s.line - first_lo), abs(s.end_line - first_lo)))
            file_matched_syms.add(nearest.id)
        truth_syms.update(file_matched_syms)
    return truth_syms, truth_files, raw_file_chars


def _bench_single_commit(
    root: Path,
    commit_ref: str,
    *,
    sub: Optional[str] = None,
    limit: int = 24,
    budget: int = 8000,
    query_override: Optional[str] = None,
) -> Dict[str, Any]:
    from evariste.agent.recall import format_recall_card, recall
    from evariste.scanner.engine import scan

    full_sha = _git_out(root, "rev-parse", "--verify", commit_ref).strip()
    short_sha = full_sha[:10]
    subject = _git_out(root, "show", "-s", "--format=%s", full_sha).strip()
    query = (query_override or subject).strip()
    has_parent = _has_parent(root, full_sha)

    t0 = time.perf_counter()
    if has_parent:
        hunks = _parent_diff_hunks(root, full_sha, sub)
        with tempfile.TemporaryDirectory(prefix="evariste_bench_") as tmp:
            tmp_root = Path(tmp)
            raw_tar = subprocess.check_output(
                ["git", "archive", f"{full_sha}~1", *( [sub] if sub else [] )],
                cwd=root,
                stderr=subprocess.DEVNULL,
            )
            with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
                try:
                    tf.extractall(tmp_root, filter="data")
                except TypeError:
                    tf.extractall(tmp_root)
            scan_target = (tmp_root / sub) if (sub and (tmp_root / sub).exists()) else tmp_root
            graph = scan(scan_target)
            truth_syms, truth_files, raw_file_chars = _truth_from_hunks(graph, tmp_root, hunks)
            t_recall0 = time.perf_counter()
            payload = recall(query, graph=graph, limit=limit, record_episode=False)
            card = format_recall_card(payload, max_hits=limit, budget=budget)
            recall_ms = round((time.perf_counter() - t_recall0) * 1000.0, 1)
            real_base = os.path.realpath(tmp_root)
            recalled_files: Set[str] = set()
            recalled_ids: Set[str] = set()
            for step in (payload.get("map") or []):
                sid = step.get("id")
                if sid:
                    recalled_ids.add(str(sid))
                    node = graph.nodes.get(str(sid))
                    if node and node.file:
                        rel = os.path.relpath(os.path.realpath(node.file), real_base).replace("\\", "/")
                        recalled_files.add(rel)
            for hit in (payload.get("hits") or []):
                hid = hit.get("id")
                if hid:
                    recalled_ids.add(str(hid))
                    node = graph.nodes.get(str(hid))
                    if node and node.file:
                        rel = os.path.relpath(os.path.realpath(node.file), real_base).replace("\\", "/")
                        recalled_files.add(rel)
    else:
        scan_target = (root / sub) if (sub and (root / sub).exists()) else root
        graph = scan(scan_target)
        t_recall0 = time.perf_counter()
        payload = recall(query, graph=graph, limit=limit, record_episode=False)
        card = format_recall_card(payload, max_hits=limit, budget=budget)
        recall_ms = round((time.perf_counter() - t_recall0) * 1000.0, 1)
        real_base = os.path.realpath(root)
        recalled_files = set()
        recalled_ids = set()
        for step in (payload.get("map") or []):
            sid = step.get("id")
            if sid:
                recalled_ids.add(str(sid))
                node = graph.nodes.get(str(sid))
                if node and node.file:
                    rel = os.path.relpath(os.path.realpath(node.file), real_base).replace("\\", "/")
                    recalled_files.add(rel)
        truth_syms = set(recalled_ids)
        truth_files = set(recalled_files)
        raw_file_chars = 0
        for rel_path in truth_files:
            fp = root / rel_path
            if fp.is_file():
                try:
                    raw_file_chars += len(fp.read_text(encoding="utf-8", errors="replace"))
                except Exception:
                    pass

    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    sym_hits = sorted(truth_syms & recalled_ids)
    file_hits = sorted(truth_files & recalled_files)
    sym_recall = round(len(sym_hits) / len(truth_syms), 3) if truth_syms else 0.0
    file_recall = round(len(file_hits) / len(truth_files), 3) if truth_files else 0.0
    card_chars = len(card)
    raw_tokens = max(1, round(raw_file_chars / 4)) if raw_file_chars else 0
    card_tokens = round(card_chars / 4)
    compression_pct = (
        round(100.0 * (1.0 - (card_chars / raw_file_chars)), 1)
        if raw_file_chars > 0
        else 0.0
    )
    plan = payload.get("plan") or {}
    return {
        "sha": short_sha,
        "full_sha": full_sha,
        "has_parent_diff": has_parent,
        "query": query,
        "graph_nodes": len(graph.nodes),
        "graph_edges": len(graph.edges),
        "truth_files": sorted(truth_files),
        "truth_symbols": sorted(truth_syms),
        "recalled_places": len(payload.get("map") or []),
        "matched_files": file_hits,
        "matched_symbols": sym_hits,
        "file_recall": file_recall,
        "symbol_recall": sym_recall,
        "any_hit": bool(sym_hits or file_hits),
        "raw_file_chars": raw_file_chars,
        "raw_tokens_est": raw_tokens,
        "card_chars": card_chars,
        "card_tokens_est": card_tokens,
        "tokens_saved_pct": compression_pct,
        "plan": {
            "tier": plan.get("tier", "small"),
            "score": plan.get("score", 0),
            "confidence": plan.get("confidence", 0.0),
            "motif": plan.get("motif", "local_change"),
            "p_seed": plan.get("p_seed", 0.0),
            "p_diff": plan.get("p_diff", 0.0),
            "p_motif": plan.get("p_motif", 0.0),
        },
        "recall_ms": recall_ms,
        "total_ms": total_ms,
    }


def _pick_recent_commits(root: Path, sub: Optional[str], n: int) -> List[str]:
    spec = [sub] if sub else ["."]
    out = _git_out(root, "log", "--no-merges", "--format=%H%x09%s", "-n", str(n * 6), "--", *spec)
    shas: List[str] = []
    for line in out.splitlines():
        sha, _, subject = line.partition("\t")
        if not sha or not subject or re.match(r"^(spec|plan|docs?|merge|wip|release|chore)\b", subject, re.I):
            continue
        if not _has_parent(root, sha):
            continue
        files = _git_out(root, "diff", "--name-only", f"{sha}~1", sha, "--", *spec).split()
        code_files = [f for f in files if f.endswith(_BENCH_EXTS)]
        if 1 <= len(code_files) <= 20:
            shas.append(sha)
        if len(shas) >= n:
            break
    return shas


def cmd_bench(args: argparse.Namespace) -> int:
    root = Path(args.root).expanduser().resolve()
    if not (root / ".git").exists():
        print(f"evariste bench: {root} is not a git repository.", file=sys.stderr)
        return 2

    if args.last and args.last > 0:
        shas = _pick_recent_commits(root, args.sub, args.last)
        if not shas:
            print("evariste bench: no parented code commits found; running on HEAD.", file=sys.stderr)
            shas = ["HEAD"]
        rows = [
            _bench_single_commit(
                root, sha, sub=args.sub, limit=args.limit, budget=args.budget
            )
            for sha in shas
        ]
        n = len(rows)
        summary = {
            "commits": n,
            "any_hit_rate": round(sum(1 for r in rows if r["any_hit"]) / n, 3),
            "mean_file_recall": round(sum(r["file_recall"] for r in rows) / n, 3),
            "mean_symbol_recall": round(sum(r["symbol_recall"] for r in rows) / n, 3),
            "mean_card_tokens": round(sum(r["card_tokens_est"] for r in rows) / n),
            "mean_raw_tokens": round(sum(r["raw_tokens_est"] for r in rows) / n),
            "mean_tokens_saved_pct": round(sum(r["tokens_saved_pct"] for r in rows) / n, 1),
            "mean_recall_ms": round(sum(r["recall_ms"] for r in rows) / n, 1),
            "rows": rows,
        }
        if args.json:
            print(json.dumps(summary, indent=2))
            return 0
        print(f"Évariste Commit Replay Benchmark ({n} commits in {root.name})")
        print("-" * 86)
        print(f"{'SHA':<12} {'Files':<8} {'Syms':<8} {'Card tok':<10} {'Raw tok':<10} {'Saved':<8} {'Tier (p)':<14} Query")
        print("-" * 86)
        for r in rows:
            f_str = f"{len(r['matched_files'])}/{len(r['truth_files'])}"
            s_str = f"{len(r['matched_symbols'])}/{len(r['truth_symbols'])}"
            p_str = f"{r['plan']['tier']} ({r['plan']['confidence']:.2f})"
            q_short = r["query"][:28] + ("…" if len(r["query"]) > 28 else "")
            print(
                f"{r['sha']:<12} {f_str:<8} {s_str:<8} "
                f"{r['card_tokens_est']:<10} {r['raw_tokens_est']:<10} "
                f"{r['tokens_saved_pct']:>5.1f}%   {p_str:<14} {q_short}"
            )
        print("-" * 86)
        print(
            f"Summary: any_hit={summary['any_hit_rate']*100:.1f}%  "
            f"file_recall={summary['mean_file_recall']*100:.1f}%  "
            f"symbol_recall={summary['mean_symbol_recall']*100:.1f}%  "
            f"avg_card={summary['mean_card_tokens']} tok vs {summary['mean_raw_tokens']} raw tok "
            f"({summary['mean_tokens_saved_pct']:+.1f}% saved)  "
            f"avg_recall={summary['mean_recall_ms']} ms"
        )
        return 0

    res = _bench_single_commit(
        root,
        args.commit,
        sub=args.sub,
        limit=args.limit,
        budget=args.budget,
        query_override=args.query,
    )
    if args.json:
        print(json.dumps(res, indent=2))
        return 0

    mode_lbl = "parent-tree diff (<sha>~1 → <sha>)" if res["has_parent_diff"] else "working-tree snapshot (root commit)"
    print(f"Évariste Commit Benchmark — {res['sha']} ({mode_lbl})")
    print(f"  Query           : {res['query']}")
    print(f"  Graph size      : {res['graph_nodes']:,} nodes · {res['graph_edges']:,} edges (recall in {res['recall_ms']} ms)")
    print(
        f"  Complexity gate : tier={res['plan']['tier']} (score={res['plan']['score']}, "
        f"p={res['plan']['confidence']:.2f}, motif={res['plan']['motif']}, "
        f"p_seed={res['plan']['p_seed']:.2f}, p_diff={res['plan']['p_diff']:.2f}, p_motif={res['plan']['p_motif']:.2f})"
    )
    print(
        f"  File recall     : {len(res['matched_files'])}/{len(res['truth_files'])} "
        f"({res['file_recall']*100:.1f}%) — {', '.join(res['matched_files'][:5]) or 'none'}"
    )
    print(
        f"  Symbol recall   : {len(res['matched_symbols'])}/{len(res['truth_symbols'])} "
        f"({res['symbol_recall']*100:.1f}%) across {res['recalled_places']} Change Map places"
    )
    if res["raw_tokens_est"] > 0:
        print(
            f"  Token budget    : {res['card_tokens_est']:,} tokens ({res['card_chars']:,} chars) "
            f"vs {res['raw_tokens_est']:,} raw file tokens ({res['raw_file_chars']:,} chars) "
            f"→ {res['tokens_saved_pct']:.1f}% reduction"
        )
    else:
        print(f"  Token budget    : {res['card_tokens_est']:,} tokens ({res['card_chars']:,} chars)")
    return 0
