"""``react_hooks`` flags what eslint's exhaustive-deps flags, and only that.

The false positives these pin came from a real chat pane: callback
parameters, nested arrow parameters, type names, browser globals, state
setters and refs were all reported as missing dependencies.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from evariste.graph.model import Graph
from evariste.scanner.cache import deserialize_graph, serialize_graph
from evariste.scanner.engine import scan
from evariste.scanner.languages.typescript import find_hook_issues

pytest.importorskip("tree_sitter_typescript")

PANE = textwrap.dedent("""
    import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
    const STORAGE = 'k';

    export function Pane({ projectId, onClose }: { projectId: string; onClose: () => void }) {
      const [open, setOpen] = useState(false);
      const [items, setItems] = useState<string[]>([]);
      const root = useRef<HTMLDivElement>(null);
      const api = useApi();
      const count = items.length;

      useEffect(() => {
        const close = (e: MouseEvent) => {
          if (root.current && !root.current.contains(e.target as Node)) setOpen(false);
        };
        document.addEventListener('mousedown', close);
        return () => document.removeEventListener('mousedown', close);
      }, [open]);

      const add = useCallback((more: string[]) => {
        setItems((prev) => [...prev, ...more.filter((m) => !prev.includes(m))]);
        localStorage.setItem(STORAGE, String(more.length));
      }, []);

      useEffect(() => {
        api.list(projectId).then((r) => setItems(r.files), () => setItems([]));
      }, [api, projectId]);

      const label = useMemo(() => `${count} for ${projectId}`, [count]);

      useEffect(() => { onClose(); }, [projectId]);

      const shadow = useCallback(() => { const count = 2; return count; }, []);
      return null;
    }
""")


def _findings(tmp_path: Path) -> list:
    (tmp_path / "Pane.tsx").write_text(PANE, encoding="utf-8")
    return find_hook_issues(scan(str(tmp_path), graph=Graph()))


def test_only_real_missing_deps_are_flagged(tmp_path: Path) -> None:
    found = {f["line"]: f for f in _findings(tmp_path)}
    assert set(found) == {29, 31}, found
    assert found[29]["missing"] == ["projectId"]  # useMemo reads projectId, lists only count
    assert found[31]["missing"] == ["onClose"]    # an effect calling a prop it does not list


def test_unused_deps_only_for_memo_and_callback(tmp_path: Path) -> None:
    # ``[open]`` re-runs an effect on purpose: not reported.
    assert all(not f["unused"] for f in _findings(tmp_path))


def test_hook_calls_survive_the_cache(tmp_path: Path) -> None:
    (tmp_path / "Pane.tsx").write_text(PANE, encoding="utf-8")
    scanned = scan(str(tmp_path), graph=Graph())
    restored = Graph()
    deserialize_graph(serialize_graph(scanned), restored)
    assert find_hook_issues(restored) == find_hook_issues(scanned)
    assert "hook_calls" in scanned.to_dict()


def test_hook_calls_survive_a_repo_tagged_scan(tmp_path: Path) -> None:
    (tmp_path / "Pane.tsx").write_text(PANE, encoding="utf-8")
    tagged = scan(str(tmp_path), graph=Graph(), repo="web")
    assert {f["line"] for f in find_hook_issues(tagged)} == {29, 31}


CHAINED = textwrap.dedent("""
    import { useMemo } from 'react';

    export function Repos({ state, user }: { state?: { repos: string[] }; user: { id: string } | null }) {
      const names = useMemo(() => (state?.repos ?? []).join(','), [state?.repos]);
      const who = useMemo(() => user!.id, [user!.id]);
      return names + who;
    }
""")


def test_optional_chain_and_non_null_deps_cover_their_root(tmp_path: Path) -> None:
    (tmp_path / "Repos.tsx").write_text(CHAINED, encoding="utf-8")
    assert find_hook_issues(scan(str(tmp_path), graph=Graph())) == []
