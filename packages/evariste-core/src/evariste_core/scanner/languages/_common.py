"""Shared tree-sitter visitor and call-resolution helpers for language scanners."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from evariste_core.graph.model import Edge, Graph, Node
from evariste_core.scanner.ast_utils import build_ast_path, extract_ts_literals


class TSVisitorBase:
    """Common span, scope, and node-emission helpers for tree-sitter visitors."""

    file: str
    graph: Graph
    source: bytes
    _scope: List[str]
    _DISPATCH_TABLE: Dict[str, Callable[[Any, Any], None]] = {}

    @property
    def _current(self) -> Optional[str]:
        return self._scope[-1] if self._scope else None

    def _text(self, node: Any) -> str:
        return self.source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

    def _line(self, node: Any) -> int:
        return node.start_point[0] + 1

    def _end_line(self, node: Any) -> int:
        return node.end_point[0] + 1

    def _qname(self, name: str) -> str:
        return f"{self._current}.{name}" if self._scope else name

    def _walk(self, node: Any) -> None:
        h = self._DISPATCH_TABLE.get(node.type)
        if h is not None:
            h(self, node)
        else:
            for c in node.children:
                self._walk(c)

    def _emit_symbol(
        self,
        qname: str,
        name: str,
        kind: str,
        node: Any,
        *,
        signature: Optional[str] = None,
        decorators: Optional[List[str]] = None,
        route: Optional[str] = None,
    ) -> None:
        self.graph.add_node(Node(
            id=qname, label=name, kind=kind,
            file=self.file, line=self._line(node), end_line=self._end_line(node),
            parent=self._current, signature=signature, decorators=decorators or [],
            route=route, start_byte=node.start_byte, end_byte=node.end_byte,
            ast_kind=node.type, ast_path=build_ast_path(self._scope, node.type, name),
            literals=extract_ts_literals(node, self.source),
        ))
        if self._current is not None:
            self.graph.add_edge(Edge(source=self._current, target=qname, kind="contains"))


class TypedScopeVisitor(TSVisitorBase):
    """Visitor base adding lexical variable-type frames (used by Java and TS)."""

    _var_types: List[Dict[str, str]]

    def _push(self, qname: str) -> None:
        self._scope.append(qname)
        self._var_types.append({})

    def _pop(self) -> None:
        self._scope.pop()
        self._var_types.pop()

    def _record_var_type(self, name: str, type_local: str) -> None:
        if self._var_types:
            self._var_types[-1][name] = type_local

    def _resolve_var_type(self, name: str) -> Optional[str]:
        for frame in reversed(self._var_types):
            if name in frame:
                return frame[name]
        return None


def _local_type_cands(
    local: str, imports: Dict[str, str], container: str, wildcards: Sequence[str],
) -> List[str]:
    if local in imports:
        cands = [imports[local]]
    elif container:
        cands = [f"{container}.{local}"]
    else:
        cands = [local]
    cands.extend(f"{wp}.{local}" for wp in wildcards)
    return cands


def resolve_typed_pending(
    graph: Graph,
    pending: Sequence[Tuple[Any, ...]],
    field_types: Dict[str, Dict[str, str]],
    imports_by_class: Dict[str, Tuple[Any, ...]],
    *,
    has_wildcards: bool = False,
) -> None:
    """Materialize pending Java/TS call edges with receiver-type and multi-hop chain resolution."""
    if not pending:
        return
    nodes = graph.nodes
    indices: Dict[str, Tuple[Dict[str, str], Dict[str, List[str]]]] = {}

    def _indices_for(prefix: str) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
        if prefix not in indices:
            cls_idx: Dict[str, str] = {}
            meth_idx: Dict[str, List[str]] = {}
            for nid, node in nodes.items():
                if prefix and not nid.startswith(prefix):
                    continue
                tail = nid.rsplit(".", 1)[-1]
                if node.kind == "class":
                    cls_idx.setdefault(tail, nid)
                elif node.kind in {"function", "endpoint"}:
                    meth_idx.setdefault(tail, []).append(nid)
            indices[prefix] = (cls_idx, meth_idx)
        return indices[prefix]

    def _hop_field(class_qname: str, field: str) -> Optional[str]:
        type_local = (field_types.get(class_qname) or {}).get(field)
        if type_local is None:
            return None
        ctx = imports_by_class.get(class_qname)
        if ctx is None:
            return type_local if type_local in nodes else None
        if has_wildcards:
            f_imports, f_wildcards, f_pkg = ctx
            cands = _local_type_cands(type_local, f_imports, f_pkg, f_wildcards)
        else:
            f_imports, f_mod = ctx
            cands = [f_imports.get(type_local) or f"{f_mod}.{type_local}"]
        return next((c for c in cands if c in nodes), None)

    def _resolve_one(
        prefix: str, target_name: str, scope: List[str],
        type_local: Optional[str], imports: Dict[str, str],
        wildcards: Sequence[str], container: str, chain: List[str],
    ) -> str:
        cands = _local_type_cands(type_local, imports, container, wildcards) if type_local else []
        # 1. Single-hop receiver-type lookup.
        for tq in cands:
            if (cand := f"{tq}.{target_name}") in nodes:
                return cand
        # 1b. Multi-hop chain (e.g. ``this.svc.repo.find()``).
        if chain and len(chain) >= 2:
            anchor = (
                scope[-2] if chain[0] == "this" and len(scope) >= 2
                else next((tq for tq in cands if tq in nodes), None) if chain[0] != "this" else None
            )
            cur = anchor
            for hop in chain[1:]:
                if cur is None:
                    break
                cur = _hop_field(cur, hop)
            if cur and (cand := f"{cur}.{target_name}") in nodes:
                return cand
        # 2. Scope walk.
        for sq in reversed(scope):
            if (cand := f"{sq}.{target_name}") in nodes:
                return cand
        # 3. Imports (exact node match wins immediately; otherwise kept as fallback).
        imported = imports.get(target_name)
        if imported and imported in nodes:
            return imported
        # 4. Wildcard packages (unique match only).
        if wildcards:
            hits = [c for wp in wildcards if (c := f"{wp}.{target_name}") in nodes]
            if len(hits) == 1:
                return hits[0]
        # 5. Same-prefix class or unique-method lookup.
        cls_idx, meth_idx = _indices_for(prefix)
        if target_name in cls_idx:
            return cls_idx[target_name]
        meths = meth_idx.get(target_name, [])
        if len(meths) == 1:
            return meths[0]
        return imported or target_name

    for entry in pending:
        if has_wildcards:
            prefix, target_name, scope, line, type_local, imports, wildcards, container, chain = entry
        else:
            prefix, target_name, scope, line, type_local, imports, container, chain = entry
            wildcards = ()
        target = _resolve_one(prefix, target_name, scope, type_local, imports, wildcards, container, chain)
        graph.add_edge(Edge(source=scope[-1], target=target, kind="call", call_lines=[line]))
        if target not in nodes:
            graph.add_node(Node(id=target, label=target.rsplit(".", 1)[-1], kind="function"))
