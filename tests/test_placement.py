"""Placement, snapshot source, and checkout graft. No network."""
from __future__ import annotations

from pathlib import Path

from evariste.graph.model import Graph, Node
from evariste.graph.placement import anticipate, repo_report
from evariste.services.scanning import graft_checkout
from evariste.scanner.source import get_source
from evariste.scanner.engine import scan


def test_excerpt_reads_snapshot_when_the_file_is_gone() -> None:
    graph = Graph()
    graph.add_node(Node(
        id="m", label="m", kind="module",
        file="/missing/m.py", line=1, end_line=2,
    ))
    graph.add_node(Node(
        id="m.hello", label="hello", kind="function",
        file="/missing/m.py", line=1, end_line=2, parent="m",
    ))
    graph.sources["/missing/m.py"] = "def hello():\n    return 1\n"
    payload = get_source("m.hello", graph=graph)
    assert "return 1" in payload["code"]
    assert payload["signature"]["name"] == "hello"


def test_brief_names_untagged_top_level_dirs() -> None:
    graph = Graph()
    graph.add_node(Node(
        id="a", label="a", kind="module",
        file="/work/alpha/a.py", line=1,
    ))
    graph.add_node(Node(
        id="b", label="b", kind="function",
        file="/work/alpha/a.py", line=2, parent="a",
    ))
    graph.add_node(Node(
        id="c", label="c", kind="module",
        file="/work/beta/b.py", line=1,
    ))
    report = repo_report(graph)
    assert report["repos"] == ["alpha", "beta"]


def test_anticipate_puts_a_function_under_the_module(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg.py"
    pkg.write_text("def hello():\n    return 1\n", encoding="utf-8")
    graph = scan(tmp_path, repo="demo")
    placed = anticipate(graph, file="pkg.py", name="next")
    assert placed["predicted_kind"] == "function"
    assert placed["predicted_id"] == "demo::pkg.next"
    contains = placed["contains"]
    assert isinstance(contains, dict)
    assert contains["kind"] == "contains"
    assert contains["source"] == "demo::pkg"
    assert contains["target"] == "demo::pkg.next"
    assert placed["child_kinds"].get("function", 0) >= 1


def test_graft_adds_the_new_function_and_drops_the_old_tree(tmp_path: Path) -> None:
    before_root = tmp_path / "before"
    before_root.mkdir()
    (before_root / "pkg.py").write_text(
        "def hello():\n    return 1\n", encoding="utf-8",
    )
    before = scan(before_root, repo="demo")
    assert "demo::pkg.hello" in before.nodes

    after_root = tmp_path / "after"
    after_root.mkdir()
    (after_root / "pkg.py").write_text(
        "def hello():\n    return 1\n\ndef next():\n    return hello()\n",
        encoding="utf-8",
    )
    after = graft_checkout(before, [("demo", after_root)])
    assert "demo::pkg.next" in after.nodes
    node = after.nodes["demo::pkg.next"]
    assert node.kind == "function"
    assert node.parent == "demo::pkg"
    assert any(path.endswith("pkg.py") and "def next" in text
               for path, text in after.sources.items())


def test_graft_changed_files_rescans_only_modified_file_and_keeps_others(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "untouched.py").write_text("def stay():\n    return 1\n", encoding="utf-8")
    (root / "edited.py").write_text("def old():\n    return 2\n", encoding="utf-8")
    before = scan(root, repo="demo")
    assert "demo::untouched.stay" in before.nodes
    assert "demo::edited.old" in before.nodes

    # Rewrite only edited.py; untouched.py must not even be read again.
    (root / "edited.py").write_text(
        "from untouched import stay\n\ndef fresh():\n    return stay()\n",
        encoding="utf-8",
    )
    (root / "untouched.py").unlink()
    after = graft_checkout(before, [("demo", root)], changed_files={"demo": ["edited.py"]})
    assert "demo::untouched.stay" in after.nodes
    assert "demo::edited.old" not in after.nodes
    assert "demo::edited.fresh" in after.nodes
    assert any(e.source == "demo::edited.fresh" and e.target == "demo::untouched.stay" and e.kind == "call"
               for e in after.edges)
