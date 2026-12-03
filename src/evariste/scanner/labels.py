"""
LLM-derived semantic labels for the call graph.

Sits on top of the rule-based pattern detectors in :mod:`evariste.scanner.engine`.
Where those answer "is this an sklearn estimator?" with deterministic yes/no
tags, this module answers "what does this module *do*?" with a short
free-form line — the kind of summary you'd write at the top of a code
review. The scanner gives the agent the *shape*, this gives the agent
the *intent*.

The contract is:

* **One line per node, ≤ 100 chars.** Long enough to convey purpose,
  short enough that a 50-module skeleton with labels still fits in
  one context-window read.
* **Cached by content hash, keyed off the file's bytes.** Once a file
  with a given hash has been labeled, every future repo / branch /
  worktree containing that exact file gets the label for free. That's
  the "Évariste gets faster the more code it sees" property — the
  cache is content-addressed, so two unrelated repos that happen to
  vendor the same file share a label.
* **Plug-in backends.** Default is the Anthropic API (uses
  ``ANTHROPIC_API_KEY``); a no-op fallback returns ``None`` so callers
  can run the pipeline without surprises in environments without a key.
  Test code can swap in a deterministic backend.

The cache directory matches ``evariste.scanner.cache.cache_root()`` so the operator can
clear all Évariste caches with a single ``rm -rf``.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from evariste.graph.model import Graph, Node
from evariste.scanner.cache import cache_root, ev_version

# --------------------------------------------------------------------------- #
# Backends.                                                                   #
#                                                                             #
# A backend is just ``Callable[[str], Optional[str]]`` — given a structured  #
# prompt about a single node, return the label or None. We expose three     #
# concrete ones: an Anthropic-API backend, a stub that always returns None, #
# and a deterministic test backend that round-trips the prompt's first line.#
# --------------------------------------------------------------------------- #

LabelBackend = Callable[[str], Optional[str]]

# Default model for labeling. Cheap + fast — we don't need the smart
# model to write a one-liner about a function. Override via
# ``EVARISTE_LABEL_MODEL`` if you want to A/B different models.
_DEFAULT_LABEL_MODEL = "claude-haiku-4-5"


def anthropic_backend(model: Optional[str] = None) -> LabelBackend:
    """Production backend. Lazily imports anthropic so importing this
    module doesn't require the package. Returns ``None`` (no label) if
    the SDK isn't installed or the API key isn't set — calling code
    should treat that the same as a labeling miss, not as an error.

    Cost characteristics: ~1k input tokens per call (one module's API
    surface fits easily), ~30 output tokens. With Haiku that's
    fractions of a cent per module; the cache makes it a one-time
    cost per (file content, model)."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return null_backend
    try:
        from anthropic import Anthropic  # type: ignore[import-not-found]
    except Exception:
        return null_backend

    client = Anthropic()
    model_name = model or os.environ.get("EVARISTE_LABEL_MODEL",
                                          _DEFAULT_LABEL_MODEL)

    def call(prompt: str) -> Optional[str]:
        try:
            resp = client.messages.create(
                model=model_name,
                max_tokens=80,  # 80 tokens ≈ ~60 chars of label
                system=_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            text_blocks = [
                b.text for b in resp.content
                if getattr(b, "type", "") == "text"
            ]
            line = " ".join(text_blocks).strip().splitlines()[0:1]
            if not line:
                return None
            label = line[0].strip().strip(".").strip()
            if not label or len(label) > 200:
                # 200 is a generous upper bound; we don't want a
                # paragraph by accident. The prompt asks for ≤100, this
                # is the hard cutoff.
                return label[:200] if label else None
            return label
        except Exception:
            return None

    return call


def null_backend(prompt: str) -> Optional[str]:  # noqa: ARG001
    """Backend that never produces a label. The default when no API
    key is available — keeps the rest of the pipeline working without
    surprises."""
    return None


def echo_first_line_backend(prompt: str) -> Optional[str]:
    """Deterministic test backend: returns the first non-empty line of
    the prompt (truncated). Lets tests exercise the cache and skeleton
    rendering without making network calls or pinning model output."""
    for line in prompt.splitlines():
        line = line.strip()
        if line:
            return line[:100]
    return None


_SYSTEM_PROMPT = (
    "You write one-line semantic labels for Python modules and classes "
    "as part of a static code-analysis tool. Given a module's API "
    "surface (names, signatures, docstrings — never bodies), reply "
    "with a single line, ≤100 characters, describing the module's "
    "role in the larger project. No quotes, no period at the end, no "
    "prose. Examples of the right shape:\n"
    "  - Plug-in registry + factory dispatch for filter/transform layers\n"
    "  - sklearn-style KNN similarity model wired through pydantic config\n"
    "  - FastAPI router exposing /search and /index endpoints\n"
    "If the surface is too thin to label confidently, reply exactly "
    "with: UNKNOWN"
)


# --------------------------------------------------------------------------- #
# Prompt construction.                                                        #
#                                                                             #
# We never hand the LLM the source code. The prompt is a structural digest   #
# — names, signatures, docstrings, plus the rule-based pattern tags from    #
# the static analyzer. That keeps each labeling call cheap and bounds the   #
# model's "creativity" (it's labeling structure, not paraphrasing source).  #
# --------------------------------------------------------------------------- #


def _module_prompt(mod: Node, graph: Graph) -> str:
    """Build a compact text prompt describing one module's surface.

    Layout:

        module: pkg.sub.name
        doc: <first line of docstring or '-'>
        patterns: registry, web_router

        classes:
          ClassName(BaseA, BaseB)  [pattern: dataclass]
            > docstring first line
            methods: __init__, fit, transform

        functions:
          fn_name(a: int, b: str) -> Result  [callers: 4]
            > docstring first line

    Total typical length: 300–800 chars. Well under the 1k budget."""
    lines: List[str] = []
    lines.append(f"module: {mod.id}")
    lines.append(f"doc: {mod.docstring or '-'}")
    if mod.pattern:
        lines.append(f"patterns: {', '.join(mod.pattern)}")

    children = [graph.nodes[e.target] for e in graph.edges
                if e.source == mod.id and e.kind == "contains"
                and e.target in graph.nodes]
    classes = [c for c in children if c.kind == "class"]
    funcs   = [c for c in children
               if c.kind in ("function", "endpoint")
               and not (c.label or "").startswith("_")]

    if classes:
        lines.append("")
        lines.append("classes:")
        for c in classes:
            head = f"  {c.label}{c.signature or ''}"
            if c.pattern:
                head += f"  [pattern: {', '.join(c.pattern)}]"
            lines.append(head)
            if c.docstring:
                lines.append(f"    > {c.docstring}")
            methods = [
                m.label for m in graph.nodes.values()
                if m.parent == c.id and m.kind == "function"
                and not (m.label or "").startswith("_")
            ]
            if methods:
                # Cap to first 8 methods; the goal is a label, not a tour.
                shown = methods[:8]
                more = "" if len(methods) <= 8 else f" (+{len(methods) - 8})"
                lines.append(f"    methods: {', '.join(shown)}{more}")

    if funcs:
        lines.append("")
        lines.append("functions:")
        for f in funcs[:20]:  # cap — long modules don't need every fn
            head = f"  {f.label}{f.signature or ''}"
            n_callers = sum(
                1 for e in graph.edges
                if e.target == f.id and e.kind == "call"
            )
            if n_callers:
                head += f"  [callers: {n_callers}]"
            lines.append(head)
            if f.docstring:
                lines.append(f"    > {f.docstring}")

    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Cache.                                                                      #
#                                                                             #
# Keyed by *file content hash*, not by node id. That's intentional: if you   #
# vendor a file from one repo into another, both share the label without a  #
# second LLM call. The model name is part of the key so changing models     #
# doesn't reuse stale outputs.                                                #
# --------------------------------------------------------------------------- #


def _label_cache_dir() -> Path:
    return cache_root() / "llm_labels"


def _content_hash(file_path: Optional[str]) -> Optional[str]:
    """SHA-256 of a file's bytes, hex-encoded. ``None`` if the file
    can't be read (typical for placeholder nodes from external calls)."""
    if not file_path:
        return None
    try:
        with open(file_path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def _cache_key(content_hash: str, node_id: str, model: str) -> str:
    """Cache-line key. We hash again so the on-disk filename never
    contains user-supplied node ids (no path-traversal risk, no
    filesystem-illegal characters)."""
    h = hashlib.sha256()
    h.update(content_hash.encode())
    h.update(b"\0")
    h.update(node_id.encode())
    h.update(b"\0")
    h.update(model.encode())
    h.update(b"\0")
    h.update(ev_version().encode())
    return h.hexdigest()[:24]


def _read_cache(key: str) -> Optional[str]:
    p = _label_cache_dir() / f"{key}.json"
    if not p.is_file():
        return None
    try:
        with p.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload.get("label")
    except Exception:
        return None


def _write_cache(key: str, *, label: str, node_id: str, model: str) -> None:
    p = _label_cache_dir() / f"{key}.json"
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump({"label": label, "node_id": node_id, "model": model}, f)
        tmp.replace(p)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# Public API.                                                                 #
# --------------------------------------------------------------------------- #


@dataclass
class EnrichResult:
    """Aggregate stats from one ``enrich_labels`` pass. Useful for the
    bench / CLI to print a summary without re-counting."""

    targeted: int = 0      # nodes we considered (e.g. all modules)
    cached: int = 0        # already in cache, no API call
    labeled: int = 0       # newly labeled this pass
    skipped: int = 0       # backend returned None (no API key, etc.)


def enrich_labels(
    graph: Graph,
    *,
    backend: Optional[LabelBackend] = None,
    scope: str = "modules",
    model: Optional[str] = None,
) -> EnrichResult:
    """Populate ``Node.label_role`` (a free-form string) for every node
    in scope using ``backend``.

    ``scope`` is one of:
      - ``"modules"`` — label every module-kind node (default; cheap).
      - ``"classes"`` — label public classes too (more expensive).
      - ``"all"``     — both modules and classes.

    Side effect: writes a string into a private attribute we add to each
    Node — ``role``. We don't change ``Node`` schema for this; we
    monkey-patch the attribute so legacy ``Node(**dict)`` deserialization
    keeps working. ``project_skeleton`` reads via ``getattr(n, 'role',
    None)`` for the same reason.
    """
    backend = backend or anthropic_backend()
    model_name = model or os.environ.get("EVARISTE_LABEL_MODEL",
                                          _DEFAULT_LABEL_MODEL)
    result = EnrichResult()
    targets: List[Node] = []
    for n in graph.nodes.values():
        if scope in ("modules", "all") and n.kind == "module":
            targets.append(n)
        elif scope in ("classes", "all") and n.kind == "class":
            targets.append(n)
    result.targeted = len(targets)
    for n in targets:
        ch = _content_hash(n.file)
        if ch is None:
            result.skipped += 1
            continue
        key = _cache_key(ch, n.id, model_name)
        cached = _read_cache(key)
        if cached is not None:
            setattr(n, "role", cached)
            result.cached += 1
            continue
        prompt = _module_prompt(n, graph) if n.kind == "module" \
                 else _class_prompt(n, graph)
        label = backend(prompt)
        if not label or label.strip().upper() == "UNKNOWN":
            result.skipped += 1
            continue
        setattr(n, "role", label)
        _write_cache(key, label=label, node_id=n.id, model=model_name)
        result.labeled += 1
    return result


def _class_prompt(cls: Node, graph: Graph) -> str:
    """Class-level prompt. Same shape as ``_module_prompt`` but scoped
    to one class. Used when ``scope`` includes classes."""
    lines: List[str] = [
        f"class: {cls.id}",
        f"signature: {cls.signature or '-'}",
        f"doc: {cls.docstring or '-'}",
    ]
    if cls.pattern:
        lines.append(f"patterns: {', '.join(cls.pattern)}")
    methods = [
        m for m in graph.nodes.values()
        if m.parent == cls.id and m.kind == "function"
    ]
    if methods:
        lines.append("methods:")
        for m in methods[:20]:
            head = f"  {m.label}{m.signature or ''}"
            lines.append(head)
            if m.docstring:
                lines.append(f"    > {m.docstring}")
    if cls.fields:
        lines.append("fields:")
        for fdesc in cls.fields[:20]:
            lines.append(f"  {fdesc.get('name')}: {fdesc.get('annotation')}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI.                                                                        #
#                                                                             #
# Run once per repo to populate the label cache:                              #
#                                                                             #
#     python -m evariste.scanner.labels <root> [--scope modules|classes|all]     #
#                                                                             #
# Future scans of any repo containing those exact files reuse the labels    #
# without paying the LLM cost again (content-addressed cache).               #
# --------------------------------------------------------------------------- #


def _main(argv: Optional[List[str]] = None) -> int:
    import argparse
    from evariste.scanner.cache import scan_cached

    p = argparse.ArgumentParser(
        description="Populate the LLM-label cache for one or more roots.",
    )
    p.add_argument("roots", nargs="+", type=Path,
                   help="One or more directories to scan.")
    p.add_argument("--scope", choices=("modules", "classes", "all"),
                   default="modules",
                   help="Which kinds of nodes to label.")
    p.add_argument("--model", default=None,
                   help="Override the labeling model (default Haiku).")
    p.add_argument("--dry-run", action="store_true",
                   help="Use the deterministic test backend (no API).")
    args = p.parse_args(argv)

    g = scan_cached([str(r) for r in args.roots])
    backend: LabelBackend
    if args.dry_run:
        backend = echo_first_line_backend
    else:
        backend = anthropic_backend(model=args.model)
    res = enrich_labels(g, backend=backend, scope=args.scope, model=args.model)
    print(f"targeted: {res.targeted}")
    print(f"cached:   {res.cached}")
    print(f"labeled:  {res.labeled}")
    print(f"skipped:  {res.skipped}")
    # Show a couple of fresh labels so the user knows it worked.
    fresh = [n for n in g.nodes.values()
             if getattr(n, "role", None) is not None]
    if fresh:
        print("\nSamples:")
        for n in fresh[:6]:
            print(f"  {n.id:<40}  {getattr(n, 'role', '')}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(_main())
