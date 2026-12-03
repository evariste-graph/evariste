"""The procedural loop: recall, stamp, start, consent, scripted eval."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

from evariste.cli.main import tool_main
from evariste.agent.recall import (
    VERIFIED_LABEL,
    format_recall_card,
    graph_walk_cost,
    grep_walk_cost,
    hook_response,
    install_loop,
    load_local_stamps,
    memory_write_enabled,
    recall,
    recall_card_safe,
    save_local_stamps,
    stamp_verified,
)
from evariste.graph.model import Graph
from evariste.scanner.engine import scan


def _auth_fixture(root: Path) -> Path:
    """Many decoy files, then the real auth helper — grep has to walk."""
    pkg = root / "app"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    for i in range(12):
        (pkg / f"decoy_{i:02d}.py").write_text(f"VALUE_{i} = {i}\n")
    (pkg / "session.py").write_text(textwrap.dedent("""
        def validate_token(token):
            '''The auth gate.'''
            return bool(token)
    """).strip() + "\n")
    return pkg / "session.py"


def test_stamp_verified_skips_unknown_and_dupes(tmp_path: Path) -> None:
    _auth_fixture(tmp_path)
    graph = scan(str(tmp_path), graph=Graph())
    ids = [
        "app.session.validate_token",
        "app.session.validate_token",
        "does.not.exist",
        "",
    ]
    anns = stamp_verified(ids, notes="pytest -q", graph=graph)
    assert len(anns) == 1
    assert anns[0].node_id == "app.session.validate_token"
    assert anns[0].label == VERIFIED_LABEL
    assert anns[0].source == "agent"
    assert anns[0].notes == "pytest -q"


def test_local_stamps_roundtrip(tmp_path: Path) -> None:
    _auth_fixture(tmp_path)
    graph = scan(str(tmp_path), graph=Graph())
    anns = stamp_verified(
        ["app.session.validate_token"], notes="npm test -- auth", graph=graph,
    )
    path = save_local_stamps(tmp_path, anns)
    assert path == tmp_path / ".evariste" / "memory.json"
    loaded = load_local_stamps(tmp_path)
    assert len(loaded) == 1
    assert loaded[0].notes == "npm test -- auth"


def test_recall_boosts_verified_above_name_match(tmp_path: Path) -> None:
    pkg = tmp_path / "app"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "session.py").write_text("def validate_token(t): return t\n")
    (pkg / "other.py").write_text("def validate_other(t): return t\n")
    graph = scan(str(tmp_path), graph=Graph())
    stamps = stamp_verified(
        ["app.other.validate_other"], notes="pytest tests/other.py", graph=graph,
    )
    card = recall(
        "validate token",
        graph=graph,
        stamps=stamps,
        limit=8,
    )
    assert card["hits"]
    assert card["hits"][0]["id"] == "app.other.validate_other"
    assert card["hits"][0]["verified"] is True
    assert card["hits"][0]["verify"] == "pytest tests/other.py"
    text = format_recall_card(card)
    assert "do not grep first" in text.lower()
    assert "app.other.validate_other" in text
    assert "last verify" in text
    safe = recall_card_safe("validate token", graph=graph, stamps=stamps)
    assert "app.other.validate_other" in safe
    assert recall_card_safe("") == ""


def test_recall_multi_repo_platform_words_pick_repos_and_follow_fetches() -> None:
    from evariste.graph.model import Edge, Node

    back, web, mob = "acme/backend", "acme/front-end", "acme/mobile-app"
    graph = Graph()
    for repo, qname, kind, route in [
        (back, "app.api.routes.documents.list_documents", "endpoint", "GET /documents"),
        (back, "app.api.routes.auth.start_phone", "endpoint", "POST /auth/phone/start"),
        (back, "app.services.auth.verify_phone", "function", None),
        (web, "src.api.queries.useDocuments", "function", None),
        (web, "src.pages.documents.DocumentsPage", "function", None),
        (mob, "src.app.documents.DocumentRow", "function", None),
    ]:
        graph.add_node(Node(id=f"{repo}::{qname}", label=qname.rsplit(".", 1)[-1],
                            kind=kind, route=route, repo=repo, file=f"/{repo}/{qname}.py", line=1))
    graph.add_edge(Edge(f"{web}::src.api.queries.useDocuments",
                        f"{back}::app.api.routes.documents.list_documents", kind="calls_http"))
    graph.add_edge(Edge(f"{web}::src.pages.documents.DocumentsPage",
                        f"{web}::src.api.queries.useDocuments"))

    card = recall("Parents want to pin documents on the website and in the phone app",
                  graph=graph, stamps=[], limit=1)

    assert card["hits"][0]["id"] == f"{back}::app.api.routes.documents.list_documents"
    roles = {s["id"]: s["role"] for s in card["map"]}
    assert roles[f"{back}::app.api.routes.documents.list_documents"] == "route"
    assert roles[f"{web}::src.api.queries.useDocuments"] == f"fetch ({web})"
    assert roles[f"{web}::src.pages.documents.DocumentsPage"] == f"ui ({web})"
    assert roles[f"{mob}::src.app.documents.DocumentRow"] == "mobile match"
    assert f"{back}::app.api.routes.auth.start_phone" not in roles
    text = format_recall_card(card)
    assert "GET /documents" in text and "id=" in text


def test_change_map_carries_contracts_types_and_code(tmp_path: Path) -> None:
    from evariste.graph.model import Edge, Node
    from evariste.agent.recall import change_map

    api, web = tmp_path / "acme__api", tmp_path / "acme__web"
    for repo in (api, web):
        (repo / ".git").mkdir(parents=True)
    route_py = api / "app/api/routes/documents.py"
    service_py = api / "app/services/documents.py"
    schema_py = api / "app/schemas/document.py"
    model_py = api / "app/models/document.py"
    queries_ts = web / "src/api/queries.ts"
    types_ts = web / "src/api/types.ts"
    files = {
        route_py: "def list_documents(fid: int) -> list[DocumentRead]:\n    return service.list_documents(fid)\n",
        service_py: "def list_documents(fid):\n    return select(Document).where(Document.fid == fid)\n",
        schema_py: "class DocumentRead(Base):\n    id: int\n",
        model_py: "class Document(Base):\n    id: int\n",
        queries_ts: "export function useDocuments(fid) {\n  return api.get<Doc[]>(`/documents`);\n}\n",
        types_ts: "import x from 'y';\nexport type Doc = Schemas[\"DocumentRead\"];\n",
    }
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    graph = Graph()

    def node(nid, label, kind, path, end, **kw):
        graph.add_node(Node(id=nid, label=label, kind=kind, file=str(path), line=1, end_line=end, **kw))

    rid = "acme__api.app.api.routes.documents.list_documents"
    node(rid, "list_documents", "endpoint", route_py, 2, route="GET /documents",
         parent="acme__api.app.api.routes.documents",
         signature="(fid: int) -> list[DocumentRead]")
    node("acme__api.app.services.documents.list_documents", "list_documents", "function", service_py, 2)
    node("acme__api.app.schemas.document.DocumentRead", "DocumentRead", "class", schema_py, 2)
    node("acme__api.app.models.document.Document", "Document", "class", model_py, 2)
    node("acme__web.src.api.queries.useDocuments", "useDocuments", "function", queries_ts, 3)
    graph.add_edge(Edge(rid, "acme__api.app.services.documents.list_documents"))
    graph.add_edge(Edge("acme__web.src.api.queries.useDocuments", rid, kind="calls_http"))

    hits = [{"id": rid, "kind": "endpoint", "score": 9}]
    out = change_map(graph, hits, {})
    roles = {s["name"]: s["role"] for s in out["steps"]}
    assert roles["DocumentRead"] == "schema"
    assert roles["Document"] == "model"
    assert roles["Doc"] == "type (acme__web)"
    assert any("read by useDocuments (acme__web)" in i for i in out["implications"])
    assert any("generated from the backend OpenAPI (DocumentRead)" in i for i in out["implications"])
    code = {b["at"]: b["text"] for b in out["code"]}
    assert code["acme__web/src/api/types.ts:2-2"] == 'export type Doc = Schemas["DocumentRead"];'
    assert "select(Document)" in code["acme__api/app/services/documents.py:1-2"]


def test_graph_root_ignores_a_few_stray_files() -> None:
    from evariste.graph.model import Node
    from evariste.agent.recall import _graph_root

    graph = Graph()
    for repo in ("acme__api", "acme__web", "acme__mobile"):
        for i in range(20):
            graph.add_node(Node(id=f"{repo}.m{i}", label=f"m{i}", kind="module",
                                file=f"/home/u/ws/proj/{repo}/src/m{i}.py"))
    graph.add_node(Node(id="stray", label="stray", kind="module", file="/home/u/other/x.py"))
    assert _graph_root(graph) == "/home/u/ws/proj"


def test_change_map_leads_with_the_collection_read_and_skips_hubs() -> None:
    from evariste.graph.model import Edge, Node
    from evariste.agent.recall import change_map

    graph = Graph()
    router = "app.api.routes.documents"
    rows = [
        ("delete_document", "endpoint", "DELETE /documents/{id}", router, "app/api/routes/documents.py"),
        ("download_document", "endpoint", "GET /documents/{id}/file", router, "app/api/routes/documents.py"),
        ("list_documents", "endpoint", "GET /families/{fid}/documents", router, "app/api/routes/documents.py"),
        ("list_for_family", "function", None, "app.services.documents", "app/services/documents.py"),
        ("Document", "class", None, "app.models.document", "app/models/document.py"),
        ("ApiError", "class", None, "app.core.errors", "app/core/errors.py"),
        ("current_user", "function", None, "app.api.deps", "app/api/deps.py"),
    ]
    for name, kind, route, parent, path in rows:
        graph.add_node(Node(id=f"{parent}.{name}", label=name, kind=kind, route=route,
                            parent=parent, file=f"/w/api/{path}", line=1, end_line=5))
    lst = f"{router}.list_documents"
    graph.add_edge(Edge(lst, "app.services.documents.list_for_family"))
    graph.add_edge(Edge(lst, "app.core.errors.ApiError"))
    graph.add_edge(Edge("app.services.documents.list_for_family", "app.models.document.Document"))
    for i in range(10):
        graph.add_node(Node(id=f"app.x.f{i}", label=f"f{i}", kind="function", file="/w/api/app/x.py"))
        graph.add_edge(Edge(f"app.x.f{i}", "app.api.deps.current_user"))
    graph.add_edge(Edge(lst, "app.api.deps.current_user"))

    hits = [{"id": f"{router}.delete_document", "kind": "endpoint", "score": 9},
            {"id": f"{router}.download_document", "kind": "endpoint", "score": 9}]
    steps = change_map(graph, hits, {lst: "orders newest first"}, max_routes=1)["steps"]

    assert steps[0]["id"] == lst and steps[0]["note"] == "orders newest first"
    assert steps[0]["at"] == "api/routes/documents.py:1-5"
    roles = {s["id"]: s["role"] for s in steps}
    assert roles["app.services.documents.list_for_family"] == "calls"
    assert roles["app.models.document.Document"] == "model"
    assert "app.core.errors.ApiError" not in roles
    assert "app.api.deps.current_user" not in roles
    assert roles[f"{router}.delete_document"] == "same router"


def test_hook_injects_card_and_fail_opens(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("EVARISTE_CACHE_DIR", str(tmp_path / "cache"))
    _auth_fixture(tmp_path)
    raw = json.dumps({"prompt": "fix the failing auth test validate_token"})
    out = hook_response(raw, root=tmp_path)
    assert out["permission"] == "allow"
    assert "app.session.validate_token" in out.get("agent_message", "")

    empty = hook_response("{}", root=tmp_path)
    assert empty == {"permission": "allow"}

    junk = hook_response("not-json-at-all", root=tmp_path)
    assert junk["permission"] == "allow"


def test_install_loop_merges_hooks_and_agents(tmp_path: Path) -> None:
    cursor = tmp_path / ".cursor"
    cursor.mkdir()
    (cursor / "hooks.json").write_text(json.dumps({
        "version": 1,
        "hooks": {
            "preToolUse": [{"command": ".cursor/hooks/dogfood.sh"}],
        },
    }) + "\n")
    (tmp_path / "AGENTS.md").write_text("# existing\n")
    written = install_loop(tmp_path, evariste_bin="/opt/evariste")
    spec = json.loads(Path(written["hooks"]).read_text())
    assert spec["hooks"]["preToolUse"][0]["command"].endswith("dogfood.sh")
    prompts = spec["hooks"]["beforeSubmitPrompt"]
    assert any("evariste recall --hook" in e["command"] for e in prompts)
    assert prompts[-1]["failClosed"] is False
    agents = Path(written["agents"]).read_text()
    assert "# existing" in agents
    assert "evariste-loop" in agents
    assert "Évariste already ran the map" in agents
    claude = Path(written["claude"]).read_text()
    assert "Évariste already ran the map" in claude
    mcp = json.loads(Path(written["mcp"]).read_text())
    assert "evariste" in mcp["mcpServers"]
    # Re-run replaces the marked section, does not duplicate the hook.
    install_loop(tmp_path, evariste_bin="/opt/evariste")
    spec2 = json.loads(Path(written["hooks"]).read_text())
    n = sum(
        1 for e in spec2["hooks"]["beforeSubmitPrompt"]
        if "evariste recall --hook" in e["command"]
    )
    assert n == 1


def test_enable_disable_and_stamp_cli(tmp_path: Path, monkeypatch) -> None:
    _set = tmp_path / "config.json"
    monkeypatch.setenv("EVARISTE_CONFIG", str(_set))
    monkeypatch.setenv("EVARISTE_CACHE_DIR", str(tmp_path / "cache"))
    _auth_fixture(tmp_path)
    # Stamps default on — enable is no longer a ritual.
    assert memory_write_enabled() is True
    assert tool_main([
        "stamp", "app.session.validate_token",
        "--notes", "pytest -q",
        "--root", str(tmp_path),
    ]) == 0
    assert load_local_stamps(tmp_path)[0].notes == "pytest -q"
    assert tool_main(["disable"]) == 0
    assert memory_write_enabled() is False
    assert tool_main([
        "stamp", "app.session.validate_token",
        "--notes", "should fail",
        "--root", str(tmp_path),
    ]) == 2
    assert tool_main(["enable"]) == 0
    assert memory_write_enabled() is True


def test_start_writes_mcp_hook_agents(tmp_path: Path) -> None:
    rc = tool_main([
        "start", str(tmp_path), "--command", "/usr/bin/true",
    ])
    assert rc == 0
    mcp = json.loads((tmp_path / ".cursor" / "mcp.json").read_text())
    assert "evariste" in mcp["mcpServers"]
    hooks = json.loads((tmp_path / ".cursor" / "hooks.json").read_text())
    assert hooks["hooks"]["beforeSubmitPrompt"]
    assert (tmp_path / "AGENTS.md").is_file()
    assert (tmp_path / "CLAUDE.md").is_file()
    assert "evariste" in json.loads((tmp_path / ".mcp.json").read_text())["mcpServers"]


def test_start_hosted_writes_url_and_ignores_the_key(tmp_path: Path, monkeypatch) -> None:
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({
        "api_key": "sk_live_" + "a" * 32,
        "server_url": "wss://gateway.example.com/v1/mcp/ws",
    }))
    monkeypatch.setenv("EVARISTE_CONFIG", str(cfg))
    repo = tmp_path / "repo"
    repo.mkdir()
    assert tool_main(["start", str(repo), "--hosted"]) == 0
    for path in (repo / ".cursor" / "mcp.json", repo / ".mcp.json"):
        server = json.loads(path.read_text())["mcpServers"]["evariste"]
        assert server["url"] == "https://gateway.example.com/v1/mcp"
        assert server["headers"]["Authorization"].startswith("Bearer sk_live_")
        assert "command" not in server
    ignored = (repo / ".gitignore").read_text().splitlines()
    assert ".cursor/mcp.json" in ignored and ".mcp.json" in ignored


def test_recall_cli_json(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setenv("EVARISTE_CACHE_DIR", str(tmp_path / "cache"))
    _auth_fixture(tmp_path)
    rc = tool_main([
        "recall", "validate_token", "--root", str(tmp_path), "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    ids = {h["id"] for h in payload["hits"]}
    assert "app.session.validate_token" in ids


def test_hook_stamps_when_prompt_names_pytest(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.setenv("EVARISTE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("EVARISTE_CONFIG", str(tmp_path / "cfg.json"))
    _auth_fixture(tmp_path)
    raw = json.dumps({"prompt": "run pytest on validate_token"})
    out = hook_response(raw, root=tmp_path)
    assert out["permission"] == "allow"
    stamps = load_local_stamps(tmp_path)
    assert stamps
    assert any("pytest" in (s.notes or "") for s in stamps)

    # Opt-out still wins.
    from evariste.agent.recall import set_memory_write
    set_memory_write(False)
    other = tmp_path / "other"
    other.mkdir()
    _auth_fixture(other)
    hook_response(
        json.dumps({"prompt": "run pytest on validate_token"}),
        root=other,
    )
    assert load_local_stamps(other) == []


def test_add_to_claude_desktop_writes_user_and_repo(
    tmp_path: Path, monkeypatch,
) -> None:
    desktop = tmp_path / "claude_desktop_config.json"
    monkeypatch.setenv("EVARISTE_CLAUDE_DESKTOP_CONFIG", str(desktop))
    repo = tmp_path / "repo"
    repo.mkdir()
    rc = tool_main([
        "add-to-claude-desktop",
        "--repo", str(repo),
        "--command", "/usr/bin/true",
        "--replace",
    ])
    assert rc == 0
    spec = json.loads(desktop.read_text())
    assert spec["mcpServers"]["evariste"]["command"] == "/usr/bin/true"
    assert (repo / "CLAUDE.md").is_file()
    assert "Évariste already ran the map" in (repo / "CLAUDE.md").read_text()
    assert "evariste" in json.loads((repo / ".mcp.json").read_text())["mcpServers"]


def test_scripted_eval_graph_beats_grep(tmp_path: Path) -> None:
    _auth_fixture(tmp_path)
    graph = scan(str(tmp_path), graph=Graph())
    grep = grep_walk_cost(tmp_path, "def validate_token")
    graph_calls = graph_walk_cost(
        graph, "validate_token auth", "app.session.validate_token",
    )
    assert grep >= 8
    assert graph_calls == 1
    assert graph_calls < grep


def test_recall_ranks_by_the_text_a_component_shows(tmp_path) -> None:
    """A UI string or a code word in the request finds the component that
    holds it, even when no symbol name carries those words, and the map
    walks from it to the client fetch and the route."""
    from evariste.graph.model import Edge, Node
    from evariste.agent.recall import format_recall_card, recall

    page = tmp_path / "web" / "Chip.tsx"
    page.parent.mkdir()
    page.write_text("export function Chip() {\n  return <span>Fixed for this chat</span>;\n}\n"
                    "export function Shell() {\n  return <Chip />;\n}\n", encoding="utf-8")
    graph = Graph()
    graph.add_node(Node(id="web.Chip.Chip", label="Chip", kind="function", parent="web.Chip",
                        file=str(page), line=1, end_line=3))
    graph.add_node(Node(id="web.Chip.Shell", label="Shell", kind="function", parent="web.Chip",
                        file=str(page), line=4, end_line=6))
    graph.add_node(Node(id="web.api.getBranches", label="getBranches", kind="function",
                        file=str(tmp_path / "web" / "api.ts"), line=1, end_line=2))
    graph.add_node(Node(id="api.branches.list_branches", label="list_branches", kind="endpoint",
                        route="GET /branches", parent="api.branches",
                        file=str(tmp_path / "api" / "branches.py"), line=1, end_line=2))
    graph.add_edge(Edge("web.Chip.Shell", "web.Chip.Chip"))
    graph.add_edge(Edge("web.Chip.Chip", "web.api.getBranches"))
    graph.add_edge(Edge("web.api.getBranches", "api.branches.list_branches", kind="calls_http"))

    out = recall('the chat says "Fixed for this chat"; make it changeable',
                 graph=graph, root=tmp_path, stamps=[])
    roles = {s["id"]: s["role"] for s in out["map"]}
    assert out["map"][0]["id"] == "web.Chip.Chip"
    assert out["map"][0]["matched"] == ["fixed for this chat"]
    assert roles["web.Chip.Shell"].startswith("used by")
    assert roles["web.api.getBranches"].startswith("fetch")
    assert roles["api.branches.list_branches"] == "route it fetches"
    assert 'matched: "fixed for this chat"' in format_recall_card(out)


def test_recall_card_lists_every_place_past_its_budget() -> None:
    from evariste.agent.recall import format_recall_card

    steps = [{"role": "match", "id": f"m.f{i}", "name": f"f{i}", "at": f"m.py:{i}",
              "note": "x" * 200} for i in range(40)]
    card = format_recall_card({"query": "q", "hits": [], "map": steps}, budget=2000)
    assert all(f"f{i} @ m.py:{i}" in card for i in range(40))
    assert "more places over the card budget" not in card


def test_bench_cli_json(tmp_path: Path, capsys, monkeypatch) -> None:
    import subprocess
    monkeypatch.setenv("EVARISTE_CACHE_DIR", str(tmp_path / "cache"))
    repo = tmp_path / "repo"
    repo.mkdir()
    _auth_fixture(repo)
    subprocess.run(["git", "init"], cwd=repo, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "initial commit"], cwd=repo, check=True, stdout=subprocess.DEVNULL)
    session_py = repo / "app" / "session.py"
    session_py.write_text(session_py.read_text() + "\n    # token check\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "validate_token expiry check"], cwd=repo, check=True, stdout=subprocess.DEVNULL)

    rc = tool_main(["bench", "HEAD", "--root", str(repo), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["has_parent_diff"] is True
    assert payload["any_hit"] is True
    assert payload["file_recall"] == 1.0
    assert payload["symbol_recall"] == 1.0
    assert "confidence" in payload["plan"]

