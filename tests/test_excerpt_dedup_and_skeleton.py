"""Tests for AST skeleton compression, batch excerpt, and session deduplication."""
from __future__ import annotations

import textwrap
from pathlib import Path

from evariste.agent.recall import format_recall_card, recall
from evariste.graph.model import Graph, reset_active_graph, set_active_graph
from evariste.graph.skeleton import compress_skeleton
from evariste.mcp.context import Context
from evariste.mcp.dispatch import dispatch, wire_frame
from evariste.scanner.engine import scan


def _make_repo(tmp_path: Path) -> Graph:
    pkg = tmp_path / "svc"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "billing.py").write_text(
        textwrap.dedent(
            '''
            def tiny_helper(x: int) -> int:
                return x + 1


            def sync_invoices(account_id: str, dry_run: bool = False) -> dict:
                """Sync every unpaid invoice from the upstream ERP.

                This long docstring explains edge cases, retry windows,
                pagination delays, and webhook idempotency keys in detail.
                """
                # Step 1: setup local counters and metadata payload
                total = 0
                skipped = 0
                meta = {
                    "account": account_id,
                    "mode": "dry" if dry_run else "live",
                    "source": "erp",
                    "version": 2,
                    "retries": 3,
                    "timeout": 30,
                }
                # Step 2: validate flags and compute derived values
                flag_a = True
                flag_b = False
                flag_c = account_id.strip()
                flag_d = len(flag_c)
                flag_e = flag_d + 1
                if not dry_run:
                    res = tiny_helper(total)
                    total = res + skipped
                else:
                    total = tiny_helper(0)
                return {"total": total, "meta": meta}
            '''
        ).lstrip(),
        encoding="utf-8",
    )
    g = Graph()
    scan(str(tmp_path), graph=g)
    return g


def _call(g: Graph, ctx: Context, name: str, arguments: dict):
    tok = set_active_graph(g)
    try:
        raw = dispatch(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            },
            ctx,
        )
        wire = wire_frame(raw)
        return raw["result"]["structuredContent"], wire["result"]["content"][0]["text"]
    finally:
        reset_active_graph(tok)


def test_python_skeleton_compresses_boilerplate_and_keeps_lines() -> None:
    code = textwrap.dedent(
        '''
        def process(x: int) -> int:
            """A multi-line docstring
            that should be stripped completely
            from the skeleton output.
            """
            # filler comment
            a = 1
            b = 2
            c = 3
            d = 4
            e = 5
            f = 6
            g = 7
            h = 8
            if x > 0:
                val = compute(x)
                return val
            return 0
        '''
    ).strip()
    rows, compressed = compress_skeleton(code, file="svc/mod.py", start_line=10)
    assert compressed is True
    rendered = "\n".join(f"{ln}\t{t}" if ln is not None else f"…\t{t}" for ln, t in rows)
    assert "def process(x: int) -> int:" in rendered
    assert "val = compute(x)" in rendered
    assert "return val" in rendered
    assert "multi-line docstring" not in rendered
    assert "… " in rendered
    assert len(rows) < len(code.splitlines())


def test_short_symbol_is_not_compressed() -> None:
    code = "def add(a: int, b: int) -> int:\n    return a + b"
    rows, compressed = compress_skeleton(code, file="a.py", start_line=1)
    assert compressed is False
    assert [t for _, t in rows] == code.splitlines()


def test_session_dedup_pointer_and_force_bypass(tmp_path: Path) -> None:
    g = _make_repo(tmp_path)
    ctx = Context()
    sc1, txt1 = _call(g, ctx, "excerpt", {"id": "svc.billing.sync_invoices"})
    assert sc1.get("deduped") is not True
    assert "def sync_invoices" in txt1

    # Second identical call in same session returns a 1-line dedup pointer.
    sc2, txt2 = _call(g, ctx, "excerpt", {"id": "svc.billing.sync_invoices"})
    assert sc2["deduped"] is True
    assert "already shown (full) in excerpt" in txt2
    assert len(txt2) < len(txt1) // 3

    # force=True bypasses dedup and returns full source again.
    sc3, txt3 = _call(g, ctx, "excerpt", {"id": "svc.billing.sync_invoices", "force": True})
    assert sc3.get("deduped") is not True
    assert "def sync_invoices" in txt3


def test_skeleton_upgrades_to_full_and_full_covers_skeleton(tmp_path: Path) -> None:
    g = _make_repo(tmp_path)
    ctx = Context()

    # 1. Request skeleton first
    sc_sk, txt_sk = _call(g, ctx, "excerpt", {"id": "svc.billing.sync_invoices", "full": False})
    assert sc_sk.get("mode") == "skeleton"
    assert "[skeleton — pass full=true to edit]" in txt_sk
    assert "long docstring" not in txt_sk

    # 2. Request skeleton again -> deduped
    sc_sk2, txt_sk2 = _call(g, ctx, "excerpt", {"id": "svc.billing.sync_invoices", "skeleton": True})
    assert sc_sk2["deduped"] is True
    assert "already shown (skeleton)" in txt_sk2

    # 3. Upgrade to full -> returns exact full body (never blocked by skeleton!)
    sc_full, txt_full = _call(g, ctx, "excerpt", {"id": "svc.billing.sync_invoices", "full": True})
    assert sc_full.get("deduped") is not True
    assert "long docstring" in txt_full

    # 4. Request skeleton AFTER full -> deduped (full already covers skeleton!)
    sc_after, _ = _call(g, ctx, "excerpt", {"id": "svc.billing.sync_invoices", "full": False})
    assert sc_after["deduped"] is True


def test_dedup_invalidates_automatically_when_file_changes(tmp_path: Path) -> None:
    g = _make_repo(tmp_path)
    ctx = Context()
    _call(g, ctx, "excerpt", {"id": "svc.billing.tiny_helper"})

    # Modify the file on disk (same line range, different content -> different sha1)
    p = tmp_path / "svc" / "billing.py"
    p.write_text(p.read_text(encoding="utf-8").replace("return x + 1", "return x + 42"), encoding="utf-8")

    sc, txt = _call(g, ctx, "excerpt", {"id": "svc.billing.tiny_helper"})
    assert sc.get("deduped") is not True
    assert "return x + 42" in txt


def test_batch_excerpt_and_recall_dedup_handoff(tmp_path: Path) -> None:
    g = _make_repo(tmp_path)
    ctx = Context()

    # Run recall first -> seeds ctx.shown_excerpts
    _, card = _call(g, ctx, "recall", {"query": "sync_invoices tiny_helper"})
    assert "tiny_helper" in card
    assert "sync_invoices" in card

    # Batch excerpt in ONE tool call:
    # - tiny_helper was already shown FULL in recall -> deduped pointer!
    # - sync_invoices was shown as SKELETON in recall -> upgrades cleanly to full!
    # - missing.id -> per-item error without aborting batch!
    sc, txt = _call(
        g,
        ctx,
        "excerpt",
        {"ids": ["svc.billing.tiny_helper", "svc.billing.sync_invoices", "svc.billing.does_not_exist"]},
    )
    assert sc["batch"] is True
    assert sc["count"] == 3
    by_id = {it["id"]: it for it in sc["items"]}
    assert by_id["svc.billing.tiny_helper"]["deduped"] is True
    assert by_id["svc.billing.tiny_helper"]["already_shown_in"] == "recall"
    assert by_id["svc.billing.sync_invoices"].get("deduped") is not True
    assert "def sync_invoices" in by_id["svc.billing.sync_invoices"]["code"]
    assert "error" in by_id["svc.billing.does_not_exist"]
    assert "excerpt batch (3 symbols, 1 already shown):" in txt


def test_format_recall_card_emits_shown_receipts(tmp_path: Path) -> None:
    g = _make_repo(tmp_path)
    payload = recall("sync_invoices tiny_helper", graph=g)
    receipts: list = []
    card = format_recall_card(payload, shown_out=receipts)
    assert card
    by_id = {r["id"]: r for r in receipts}
    assert by_id["svc.billing.tiny_helper"]["mode"] == "full"
    assert by_id["svc.billing.sync_invoices"]["mode"] == "skeleton"
    assert by_id["svc.billing.tiny_helper"]["sha1"]
