"""Pattern tags on classes and modules: the "knowledge layer" over the graph.

Each detector is a small, deterministic predicate on decorators, bases and
method names. The point is to be cheap and reusable, so an agent never has
to re-derive "this is sklearn-shaped" from raw method names. Adding a
pattern is one detector with a self-explanatory label.
"""

from __future__ import annotations

from typing import Dict, List

from evariste.graph.model import Graph, Node

_ENUM_BASES = ("enum", "intenum", "strenum", "intflag", "flag")
_ESTIMATOR_METHODS = {"transform", "predict", "score", "fit_transform", "fit_predict"}


def _has_decorator(node: Node, *names: str) -> bool:
    """Substring match on the decorator text, so ``dataclass`` matches
    ``@dataclasses.dataclass`` and ``@dataclass(frozen=True)`` alike."""
    return any(name in d for d in node.decorators or [] for name in names)


def _class_tags(cls: Node, children: List[Node]) -> List[str]:
    """Every pattern ``cls`` matches, most informative first, so a consumer
    that truncates keeps the most useful tag."""
    methods = {c.label for c in children if c.kind == "function"}
    bases = (cls.signature or "").lower()
    tags: List[str] = []
    if "fit" in methods and methods & _ESTIMATOR_METHODS:
        tags.append("sklearn_estimator")
    init = next((c for c in children if c.label == "__init__"), None)
    if "transform" in methods and init and "steps" in (init.signature or ""):
        tags.append("pipeline")
    if {"__enter__", "__exit__"} <= methods or {"__aenter__", "__aexit__"} <= methods:
        tags.append("context_manager")
    if "__iter__" in methods and methods & {"__next__", "__anext__"}:
        tags.append("iterator")
    if any(c.label.startswith("from_") and _has_decorator(c, "classmethod") for c in children):
        tags.append("factory")
    if cls.fields is not None:  # set by the visitor on pydantic models
        tags.append("pydantic_model")
    if _has_decorator(cls, "dataclass"):
        tags.append("dataclass")
    flat = bases.replace("(", " ").replace(",", " ").replace(")", " ").split()
    if any(b in flat for b in _ENUM_BASES):
        tags.append("enum")
    if "abc" in bases or any(_has_decorator(c, "abstractmethod") for c in children):
        tags.append("abstract_base")
    return tags


def _module_tags(children: List[Node]) -> List[str]:
    tags: List[str] = []
    if any(c.kind == "global" and ("_REGISTRY" in (c.label or "")
                                   or (c.label or "").upper().endswith("REGISTRY"))
           for c in children):
        tags.append("registry")
    if any(c.kind == "endpoint" for c in children):
        tags.append("web_router")
    return tags


def detect_patterns(graph: Graph) -> None:
    """Tag classes and modules in place with the archetypes they match.
    Idempotent: safe to run after a re-scan."""
    children: Dict[str, List[Node]] = {}
    for e in graph.edges:
        if e.kind == "contains" and e.target in graph.nodes:
            children.setdefault(e.source, []).append(graph.nodes[e.target])
    for n in graph.nodes.values():
        if n.kind == "class":
            tags = _class_tags(n, children.get(n.id, []))
            if tags:
                # Keep roles a visitor already set (Flutter widget/state).
                n.pattern = list(dict.fromkeys((n.pattern or []) + tags))
        elif n.kind == "module":
            tags = _module_tags(children.get(n.id, []))
            if tags:
                n.pattern = tags
