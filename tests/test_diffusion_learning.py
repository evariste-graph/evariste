"""Tests for server-side episode memory, runtime diffusion hypergraph, and probability gate."""
from __future__ import annotations

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List

from evariste.agent.complexity import pick_model
from evariste.agent.episodes import (
    MOTIF_SERVICE_LOGIC,
    MOTIF_UI_LOCAL,
    MOTIF_VERTICAL_PASSTHROUGH,
    classify_motif,
    close_open_episode,
    diff_graphs,
)
from evariste.agent.prob_gate import compute_localization_probability, propose_micro_edit
from evariste.agent.recall import format_recall_card, recall
from evariste.analysis.diffusion import MonitoringTracer, RuntimeHypergraph, diffuse
from evariste.graph.model import Graph
from evariste.mcp.context import Context
from evariste.mcp.dispatch import dispatch
from evariste.repositories import Store
from evariste.scanner.engine import scan
from evariste.services.graph_load import bind_graph_memory


def _fresh_scan(root: Path) -> Graph:
    return scan(root, graph=Graph())


def test_zero_sdk_monitoring_tracer_captures_hyperedges_shapes_and_errors(tmp_path: Path) -> None:
    src = tmp_path / "billing_flow.py"
    src.write_text(
        "def charge_invoice(payload):\n"
        "    amt = compute_tax(payload)\n"
        "    if payload.get('boom'):\n"
        "        return fail_gateway(amt)\n"
        "    return settle_ledger(amt)\n\n"
        "def compute_tax(payload):\n"
        "    return int(payload.get('amount', 0)) + 5\n\n"
        "def settle_ledger(total):\n"
        "    return {'settled': total}\n\n"
        "def fail_gateway(total):\n"
        "    raise RuntimeError(f'declined {total}')\n",
        encoding="utf-8",
    )
    graph = _fresh_scan(tmp_path)

    spec = importlib.util.spec_from_file_location("billing_flow_mod", src)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with MonitoringTracer(graph) as tracer:
        res = mod.charge_invoice({"amount": 100, "currency": "EUR"})
        assert res == {"settled": 105}
        try:
            mod.charge_invoice({"amount": 50, "boom": True})
        except RuntimeError:
            pass

    # Zero local .evariste clutter created on disk
    assert not (tmp_path / ".evariste").exists()

    hg = tracer.hypergraph
    assert hg.total_runs == 2
    by_label = {n.label: nid for nid, n in graph.nodes.items()}
    charge_id = by_label["charge_invoice"]
    tax_id = by_label["compute_tax"]
    settle_id = by_label["settle_ledger"]
    fail_id = by_label["fail_gateway"]

    assert hg.edge_counts[(charge_id, tax_id)] == 2
    assert hg.edge_counts[(charge_id, settle_id)] == 1
    assert hg.edge_counts[(charge_id, fail_id)] == 1
    assert hg.edge_errors.get((charge_id, fail_id), 0) >= 1
    assert "payload" in hg.edge_shapes.get((charge_id, tax_id), set())

    # Round-trip compact event frames into a fresh server-side hypergraph
    frames = tracer.drain_event_batch()
    assert len(frames) == 2
    server_hg = RuntimeHypergraph()
    assert server_hg.ingest_events(frames, graph=graph) == 2
    assert server_hg.edge_counts[(charge_id, settle_id)] == 1

    # Error-conditioned diffusion boosts the failing edge over normal edges
    err_mass = diffuse(
        graph, {charge_id: 1.0}, hypergraph=server_hg, query_tokens=["fix", "error", "crash"]
    )
    ok_mass = diffuse(
        graph, {charge_id: 1.0}, hypergraph=server_hg, query_tokens=["invoice", "amount"]
    )
    assert err_mass[fail_id] > ok_mass[fail_id]


def test_runtime_diffusion_reorders_change_map_callees_by_live_flow(tmp_path: Path) -> None:
    app = tmp_path / "checkout.py"
    app.write_text(
        "from fastapi import FastAPI\n"
        "app = FastAPI()\n\n"
        "def h1(x): return x\n"
        "def h2(x): return x\n"
        "def h3(x): return x\n"
        "def h4(x): return x\n"
        "def h5(x): return x\n"
        "def apply_coupon_live(x): return x\n\n"
        "@app.post('/orders/checkout')\n"
        "def checkout_order(body: dict):\n"
        "    h1(body)\n"
        "    h2(body)\n"
        "    h3(body)\n"
        "    h4(body)\n"
        "    h5(body)\n"
        "    return apply_coupon_live(body)\n",
        encoding="utf-8",
    )
    g = _fresh_scan(tmp_path)
    by_label = {n.label: nid for nid, n in g.nodes.items()}
    route_id = by_label["checkout_order"]
    live_id = by_label["apply_coupon_live"]

    # Without runtime data, static max_route_calls=4 stops at h1..h4
    cold = recall("checkout order", graph=g, stamps=[])
    cold_ids = {s["id"] for s in cold["map"]}
    assert live_id not in cold_ids

    # With runtime diffusion showing real traffic goes to apply_coupon_live, it enters the map
    hg = RuntimeHypergraph()
    for _ in range(8):
        hg.record_hyperedge(
            [(route_id, live_id)],
            shapes={(route_id, live_id): ["promo_code"]},
        )
    warm = recall("checkout order promo_code", graph=g, stamps=[], hypergraph=hg)
    warm_ids = {s["id"] for s in warm["map"]}
    assert live_id in warm_ids


def test_episode_lifecycle_mcp_to_rescan_learns_motif_and_boosts_recall(tmp_path: Path) -> None:
    store = Store(tmp_path / "server.db")
    back = tmp_path / "repo" / "backend"
    front = tmp_path / "repo" / "frontend"
    (back / "models").mkdir(parents=True)
    (back / "schemas").mkdir(parents=True)
    front.mkdir(parents=True)

    (back / "models" / "item.py").write_text(
        "class ItemModel:\n"
        "    title: str = ''\n",
        encoding="utf-8",
    )
    (back / "schemas" / "item.py").write_text(
        "from pydantic import BaseModel\n"
        "class ItemRead(BaseModel):\n"
        "    title: str\n",
        encoding="utf-8",
    )
    (back / "routes.py").write_text(
        "from fastapi import FastAPI\n"
        "from schemas.item import ItemRead\n"
        "from models.item import ItemModel\n"
        "app = FastAPI()\n\n"
        "def record_compliance_hook(title: str) -> None:\n"
        "    pass\n\n"
        "@app.get('/items')\n"
        "def list_items() -> ItemRead:\n"
        "    m = ItemModel()\n"
        "    return ItemRead(title=m.title)\n",
        encoding="utf-8",
    )
    (front / "ItemView.tsx").write_text(
        "export async function fetchItems() {\n"
        "  const r = await fetch('/items');\n"
        "  return r.json();\n"
        "}\n"
        "export function ItemCard() {\n"
        "  return <div>{String(fetchItems)}</div>;\n"
        "}\n",
        encoding="utf-8",
    )

    g1 = _fresh_scan(tmp_path / "repo")
    ctx = Context(tenant_id="t_ep", stream="local:dev1", snapshot_version="v1", store=store)

    with bind_graph_memory(g1, [], []):
        r1 = dispatch(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
             "params": {"name": "recall", "arguments": {"query": "add badge field to items on page"}}},
            ctx,
        )
        assert r1 and not r1["result"]["isError"]
        by_label = {n.label: nid for nid, n in g1.nodes.items()}
        r2 = dispatch(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "inspect", "arguments": {"id": by_label["list_items"]}}},
            ctx,
        )
        assert r2 and not r2["result"]["isError"]

    open_ep = store.episodes.latest_open("t_ep", "local:dev1")
    assert open_ep is not None
    assert [c["tool"] for c in open_ep.tool_calls] == ["recall", "inspect"]

    # Developer edits the vertical stack + the hidden compliance helper
    (back / "models" / "item.py").write_text(
        "class ItemModel:\n"
        "    title: str = ''\n"
        "    badge: str = 'new'\n",
        encoding="utf-8",
    )
    (back / "schemas" / "item.py").write_text(
        "from pydantic import BaseModel\n"
        "class ItemRead(BaseModel):\n"
        "    title: str\n"
        "    badge: str = 'new'\n",
        encoding="utf-8",
    )
    (back / "routes.py").write_text(
        "from fastapi import FastAPI\n"
        "from schemas.item import ItemRead\n"
        "from models.item import ItemModel\n"
        "app = FastAPI()\n\n"
        "def record_compliance_hook(title: str, badge: str = '') -> None:\n"
        "    _ = badge\n\n"
        "@app.get('/items')\n"
        "def list_items() -> ItemRead:\n"
        "    m = ItemModel()\n"
        "    record_compliance_hook(m.title, m.badge)\n"
        "    return ItemRead(title=m.title, badge=m.badge)\n",
        encoding="utf-8",
    )
    (front / "ItemView.tsx").write_text(
        "export async function fetchItems() {\n"
        "  const r = await fetch('/items');\n"
        "  return r.json();\n"
        "}\n"
        "export function ItemCard() {\n"
        "  return <div data-badge='1'>{String(fetchItems)}</div>;\n"
        "}\n",
        encoding="utf-8",
    )

    g2 = _fresh_scan(tmp_path / "repo")
    gdiff = diff_graphs(g1, g2)
    hook_id = {n.label: nid for nid, n in g2.nodes.items()}["record_compliance_hook"]
    assert hook_id in gdiff.source_changed

    closed = close_open_episode(
        g1, g2, tenant_id="t_ep", stream="local:dev1", new_version="v2", store=store
    )
    assert closed is not None
    assert closed["motif"] == MOTIF_VERTICAL_PASSTHROUGH
    assert closed["precision"] > 0.0
    assert closed["recall_rate"] > 0.0

    # Next similar query boosts record_compliance_hook from ground-truth episode memory!
    baseline = recall("add subtitle field to items", graph=g2, stamps=[])
    learned = recall(
        "add subtitle field to items on page",
        graph=g2, stamps=[], tenant_id="t_ep", stream="local:dev1", store=store,
    )
    base_scores = {h["id"]: h["score"] for h in baseline["hits"]}
    learned_scores = {h["id"]: h["score"] for h in learned["hits"]}
    assert learned_scores.get(hook_id, 0) > base_scores.get(hook_id, 0)
    store.db.close()


def test_taxonomy_motifs_and_confidence_gated_model_routing(tmp_path: Path) -> None:
    (tmp_path / "ui.tsx").write_text(
        "export function HeaderBadge() { return <span>ok</span>; }\n",
        encoding="utf-8",
    )
    (tmp_path / "svc.py").write_text(
        "def compute_quota(n: int) -> int:\n    return n * 2\n",
        encoding="utf-8",
    )
    g = _fresh_scan(tmp_path)
    by_label = {n.label: nid for nid, n in g.nodes.items()}

    assert classify_motif(g, [by_label["HeaderBadge"]]) == MOTIF_UI_LOCAL
    assert classify_motif(g, [by_label["compute_quota"]]) == MOTIF_SERVICE_LOGIC

    out = recall("compute quota", graph=g, stamps=[])
    assert 0.5 <= out["plan"]["confidence"] <= 1.0
    card_text = format_recall_card(out)
    assert "p=" in card_text

    # Low confidence blocks cheap downgrade even on a "small" tier
    stay = pick_model("anthropic", "claude-opus-5-5", "small", confidence=0.30)
    assert stay == {"model": "claude-opus-5-5", "tier": "small", "routed": False}

    # High confidence allows routing to cheap tier
    routed = pick_model("anthropic", "claude-opus-5-5", "small", confidence=0.92)
    assert routed["routed"] is True and routed["model"] == "claude-haiku-5-5"


def test_small_llm_openai_compat_grey_zone_and_micro_edit_with_fast_fallback(
    tmp_path: Path, monkeypatch
) -> None:
    calls: List[Dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            calls.append(body)
            user_text = body["messages"][-1]["content"]
            if "fit" in user_text:
                reply = '{"fit": 0.98}'
            else:
                reply = "class ItemRead(BaseModel):\n    title: str\n    archived: bool = False"
            payload = json.dumps({
                "choices": [{"message": {"content": reply}}],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("EVARISTE_SMALL_LLM_URL", f"http://127.0.0.1:{port}/v1")
        monkeypatch.setenv("EVARISTE_SMALL_LLM_MODEL", "qwen2.5-coder:3b")

        (tmp_path / "s.py").write_text(
            "def alpha_task(x: int) -> int:\n    return x + 1\n"
            "def beta_other(x: int) -> int:\n    return x + 2\n",
            encoding="utf-8",
        )
        g = _fresh_scan(tmp_path)
        by_label = {n.label: nid for nid, n in g.nodes.items()}
        hits = [
            {"id": by_label["alpha_task"], "score": 12},
            {"id": by_label["beta_other"], "score": 9},
        ]
        steps = [{"id": by_label["alpha_task"], "role": "match", "name": "alpha_task", "at": "s.py:1-2"}]
        gate = compute_localization_probability(
            "update alpha task", ["alpha", "unseen_tok"], hits, steps, g
        )
        assert gate["confidence"] > 0.65
        assert calls and calls[0]["model"] == "qwen2.5-coder:3b"

        edited = propose_micro_edit(
            "class ItemRead(BaseModel):\n    title: str",
            "Add archived: bool = False",
        )
        assert edited and "archived: bool = False" in edited
    finally:
        server.shutdown()
        server.server_close()

    # Dead endpoint must never crash or block MCP recall
    monkeypatch.setenv("EVARISTE_SMALL_LLM_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("EVARISTE_SMALL_LLM_TIMEOUT_S", "0.05")
    res = recall("alpha task", graph=g, stamps=[])
    assert res["count"] >= 1


def test_remote_gateway_events_mcp_and_scan_end_to_end(tmp_path: Path, monkeypatch) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from evariste.api.mcp_mount import mount_tenant_mcp
    from evariste.api.routers import make_user_router
    from evariste.api.routers.events import make_events_router
    from evariste.api.routers.ingestion import make_router as make_scan_router
    from evariste.scanner.cache import serialize_graph
    from evariste.services.events import EventStore
    from evariste.services.graph_cache import GraphCache

    monkeypatch.setenv("EVARISTE_PUBLIC_SIGNUP", "1")
    store = Store(db_path=tmp_path / "gateway.db")
    cache = GraphCache()
    events = EventStore()

    app = FastAPI()
    app.state.store = store
    app.include_router(make_user_router())
    app.include_router(make_scan_router(store, cache))
    app.include_router(make_events_router(store, events))
    mount_tenant_mcp(app, store, cache, events)

    client = TestClient(app)
    reg = client.post("/user/register", json={"email": "dev@evariste.ai", "display_name": "Dev"})
    assert reg.status_code == 200
    api_key = reg.json()["api_key"]
    tenant_id = reg.json()["tenant_id"]
    headers = {"Authorization": f"Bearer {api_key}"}

    # 1. Client scans v1 locally and uploads snapshot to remote gateway
    repo = tmp_path / "app"
    repo.mkdir()
    (repo / "orders.py").write_text(
        "from fastapi import FastAPI\n"
        "app = FastAPI()\n\n"
        "def verify_stock(sku: str) -> bool:\n"
        "    return bool(sku)\n\n"
        "@app.post('/orders')\n"
        "def create_order(sku: str) -> dict:\n"
        "    verify_stock(sku)\n"
        "    return {'sku': sku}\n",
        encoding="utf-8",
    )
    g1 = _fresh_scan(repo)
    g1.sources[str(repo / "orders.py")] = (repo / "orders.py").read_text(encoding="utf-8")
    up1 = client.post(
        "/v1/scan",
        headers={**headers, "X-Evariste-Stream": "local:checkout"},
        json=serialize_graph(g1),
    )
    assert up1.status_code in (200, 201)

    # 2. Zero-SDK runtime diffusion frames arrive at POST /v1/events
    by_label = {n.label: nid for nid, n in g1.nodes.items()}
    ev_resp = client.post(
        "/v1/events",
        headers={**headers, "X-Evariste-Session": "local:checkout"},
        json={
            "events": [
                {
                    "type": "diffusion",
                    "transitions": [
                        [by_label["create_order"], by_label["verify_stock"], False, ["sku"]],
                    ],
                }
            ]
        },
    )
    assert ev_resp.status_code == 202
    diff_state = store.diffusion.get_state(tenant_id, "local:checkout")
    assert diff_state is not None and diff_state.total_runs == 1

    # 3. Remote MCP call opens an episode and leverages persisted diffusion state
    mcp_resp = client.post(
        "/v1/mcp?stream=local:checkout",
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "recall", "arguments": {"query": "update create order sku"}},
        },
    )
    assert mcp_resp.status_code == 200
    mcp_body = mcp_resp.json()["result"]
    assert "structuredContent" not in mcp_body
    m_conf = __import__("re").search(r"p=([0-9.]+)", mcp_body["content"][0]["text"])
    assert m_conf is not None and float(m_conf.group(1)) > 0.5

    # 4. Client edits orders.py and uploads v2 -> gateway closes episode with ground-truth diff
    (repo / "orders.py").write_text(
        "from fastapi import FastAPI\n"
        "app = FastAPI()\n\n"
        "def verify_stock(sku: str, qty: int = 1) -> bool:\n"
        "    return bool(sku) and qty > 0\n\n"
        "@app.post('/orders')\n"
        "def create_order(sku: str, qty: int = 1) -> dict:\n"
        "    verify_stock(sku, qty)\n"
        "    return {'sku': sku, 'qty': qty}\n",
        encoding="utf-8",
    )
    g2 = _fresh_scan(repo)
    g2.sources[str(repo / "orders.py")] = (repo / "orders.py").read_text(encoding="utf-8")
    up2 = client.post(
        "/v1/scan",
        headers={**headers, "X-Evariste-Stream": "local:checkout"},
        json=serialize_graph(g2),
    )
    assert up2.status_code in (200, 201)

    closed_eps = store.episodes.list_closed(tenant_id, stream="local:checkout")
    assert len(closed_eps) == 1
    assert set(closed_eps[0].changed_nodes or []) == {
        by_label["create_order"],
        by_label["verify_stock"],
    }
    assert closed_eps[0].precision is not None and closed_eps[0].precision > 0.0
    store.db.close()
