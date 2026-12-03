"""Probabilistic localization gate P(M_hat = M* | q, G_KG, G_CG, D_rt) and small-LLM router.

Computes a zero-token mathematical confidence score in <3 ms by checking:
1. Seed agreement between the Knowledge Graph (annotations/episodes) and Code Graph.
2. Runtime/Bayesian diffusion mass conservation inside the selected subgraph.
3. Topological closure against the predicted Change Motif.

Optionally invokes an OpenAI-compatible small coder model (default ``qwen2.5-coder:3b``
via ``EVARISTE_SMALL_LLM_URL``) for grey-zone disambiguation and mechanical micro-edits.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from evariste.agent.episodes import (
    MOTIF_CONTRACT_ROUTE,
    MOTIF_GENERAL_CLUSTER,
    MOTIF_ROUTE_SIBLING,
    MOTIF_SERVICE_LOGIC,
    MOTIF_SIGNATURE_REFACTOR,
    MOTIF_UI_LOCAL,
    MOTIF_VERTICAL_PASSTHROUGH,
    classify_motif,
    node_role,
)
from evariste.graph.annotations import Annotation
from evariste.graph.model import Graph

_UI_WORDS = re.compile(r"\b(ui|page|screen|button|modal|panel|component|website|frontend|display|show)\b", re.I)
_DATA_WORDS = re.compile(r"\b(field|column|schema|payload|response|body|model|table|attribute)\b", re.I)
_NEW_ROUTE_WORDS = re.compile(r"\b(new endpoint|add endpoint|new route|add route)\b", re.I)
_REFACTOR_WORDS = re.compile(r"\b(rename|signature|parameter|argument|refactor)\b", re.I)
_MECHANICAL_ROLES = ("schema", "model", "type", "fetch")


def predict_intent_motif(
    query: str,
    step_ids: Sequence[str],
    graph: Graph,
    *,
    history_motif: Optional[str] = None,
) -> str:
    """Predict the expected change motif from query cues, graph structure, and episode history."""
    structural = classify_motif(graph, step_ids)
    if _NEW_ROUTE_WORDS.search(query):
        return MOTIF_ROUTE_SIBLING
    if _REFACTOR_WORDS.search(query):
        return MOTIF_SIGNATURE_REFACTOR
    has_ui_cue = bool(_UI_WORDS.search(query))
    has_data_cue = bool(_DATA_WORDS.search(query))
    if has_ui_cue and has_data_cue:
        return MOTIF_VERTICAL_PASSTHROUGH
    if history_motif and structural == MOTIF_SERVICE_LOGIC:
        return history_motif
    return structural


def _seed_agreement_prob(
    tokens: Sequence[str],
    hits: Sequence[Dict[str, Any]],
    graph: Graph,
    annotations: Iterable[Annotation],
) -> float:
    if not hits:
        return 0.0
    top_score = float(hits[0].get("score") or 0.0)
    if top_score <= 0:
        return 0.1

    # Margin between primary cluster and best disconnected competitor
    top_id = str(hits[0].get("id") or "")
    top_parent = getattr(graph.nodes.get(top_id), "parent", None)
    rival_score = 0.0
    for h in hits[1:]:
        hid = str(h.get("id") or "")
        if hid in graph.nodes and graph.nodes[hid].parent != top_parent:
            rival_score = float(h.get("score") or 0.0)
            break
    margin = (top_score - rival_score) / (top_score + 8.0)
    margin = max(0.15, min(1.0, 0.45 + 0.75 * margin))

    # Lexical + Knowledge Graph coverage over top hits
    q_toks = {t.lower() for t in tokens if len(t) >= 2}
    if not q_toks:
        return round(margin, 4)

    ann_text_by_node: Dict[str, str] = {}
    for ann in annotations:
        if ann.notes:
            ann_text_by_node[ann.node_id] = ann_text_by_node.get(ann.node_id, "") + " " + ann.notes.lower()

    cg_covered: Set[str] = set()
    kg_covered: Set[str] = set()
    for h in hits[:4]:
        hid = str(h.get("id") or "")
        node = graph.nodes.get(hid)
        code_blob = f"{hid} {node.signature or '' if node else ''} {node.route or '' if node else ''}".lower()
        kg_blob = ann_text_by_node.get(hid, "")
        for tok in q_toks:
            if tok in code_blob:
                cg_covered.add(tok)
            if tok in kg_blob or h.get("verified"):
                kg_covered.add(tok)

    union_cov = len(cg_covered | kg_covered) / len(q_toks)
    dual_agree = 0.08 if (cg_covered and kg_covered) else 0.0
    return max(0.05, min(1.0, 0.50 * margin + 0.45 * union_cov + dual_agree))


def _diffusion_closure_prob(
    map_ids: Set[str],
    diffusion_mass: Dict[str, float],
) -> float:
    if not map_ids:
        return 0.0
    if not diffusion_mass:
        return 0.75
    captured = sum(mass for nid, mass in diffusion_mass.items() if nid in map_ids)
    # Calibrate: capturing >= 72% of stationary mass on a multi-node graph indicates strong closure
    return max(0.15, min(1.0, captured / 0.72))


def _motif_closure_prob(
    motif: str,
    map_ids: Set[str],
    graph: Graph,
) -> float:
    if not map_ids:
        return 0.0
    roles = {node_role(graph.nodes[nid]) for nid in map_ids if nid in graph.nodes}
    if motif == MOTIF_VERTICAL_PASSTHROUGH:
        score = 0.34 * ("endpoint" in roles) + 0.33 * bool(roles & {"model", "schema"}) + 0.33 * bool(roles & {"fetch", "ui"})
        return max(0.25, score)
    if motif == MOTIF_CONTRACT_ROUTE:
        return 1.0 if ("endpoint" in roles and bool(roles & {"model", "schema"})) else 0.55
    if motif == MOTIF_UI_LOCAL:
        return 1.0 if bool(roles & {"ui", "fetch"}) else 0.45
    if motif in (MOTIF_SERVICE_LOGIC, MOTIF_ROUTE_SIBLING, MOTIF_SIGNATURE_REFACTOR):
        return 0.95 if roles else 0.4
    if motif == MOTIF_GENERAL_CLUSTER:
        return 0.72
    return 0.85


def compute_localization_probability(
    query: str,
    tokens: Sequence[str],
    hits: Sequence[Dict[str, Any]],
    steps: Sequence[Dict[str, Any]],
    graph: Graph,
    *,
    diffusion_mass: Optional[Dict[str, float]] = None,
    annotations: Iterable[Annotation] = (),
    history_motif: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute P(M_hat = M* | q, G_KG, G_CG, D_rt) and optionally refine grey-zone via small LLM."""
    step_ids = [str(s["id"]) for s in steps if s.get("id") and s.get("role") != "same router"]
    map_set = set(step_ids)
    motif = predict_intent_motif(query, step_ids, graph, history_motif=history_motif)

    p_seed = _seed_agreement_prob(tokens, hits, graph, annotations)
    p_diff = _diffusion_closure_prob(map_set, diffusion_mass or {})
    p_motif = _motif_closure_prob(motif, map_set, graph)

    # Weighted geometric fusion: any broken layer pulls confidence down honestly
    raw_conf = (p_seed ** 0.45) * (p_diff ** 0.35) * (p_motif ** 0.20)
    confidence = round(max(0.0, min(1.0, raw_conf)), 3)

    # Grey-zone fast disambiguation via small OpenAI-compatible LLM when configured
    if 0.45 <= confidence <= 0.88 and os.environ.get("EVARISTE_SMALL_LLM_URL"):
        confidence, motif = _small_llm_grey_zone_check(query, steps, confidence, motif)

    return {
        "confidence": confidence,
        "motif": motif,
        "p_seed": round(p_seed, 3),
        "p_diff": round(p_diff, 3),
        "p_motif": round(p_motif, 3),
    }


def partition_modifications(
    steps: Sequence[Dict[str, Any]],
    plan: Dict[str, Any],
    confidence: float,
) -> Dict[str, Any]:
    """Split planned edits between cheap/local ``micro`` steps and ``core`` steps."""
    by_id = {p["id"]: p for p in plan.get("places") or [] if p.get("id")}
    micro_ids: List[str] = []
    core_ids: List[str] = []

    for step in steps:
        role = str(step.get("role") or "")
        if role == "same router":
            continue
        sid = str(step.get("id") or step.get("at") or "")
        if not sid:
            continue
        place = by_id.get(sid)
        score = int(place.get("score", 30)) if place else 15
        is_mechanical = role.startswith(_MECHANICAL_ROLES) and score <= 40
        if confidence >= 0.78 and (score < 25 or is_mechanical):
            step["edit_tier"] = "micro"
            micro_ids.append(sid)
        else:
            step["edit_tier"] = "core"
            core_ids.append(sid)

    return {
        "micro_count": len(micro_ids),
        "core_count": len(core_ids),
        "micro_ids": micro_ids,
        "core_ids": core_ids,
    }


def _small_llm_config(default_timeout: float) -> Tuple[str, str, str, float]:
    base_url = (os.environ.get("EVARISTE_SMALL_LLM_URL") or "").strip().rstrip("/")
    model = (os.environ.get("EVARISTE_SMALL_LLM_MODEL") or "qwen2.5-coder:3b").strip()
    api_key = (os.environ.get("EVARISTE_SMALL_LLM_KEY") or "local").strip()
    try:
        timeout = float(os.environ.get("EVARISTE_SMALL_LLM_TIMEOUT_S") or default_timeout)
    except ValueError:
        timeout = default_timeout
    return base_url, model, api_key, timeout


def _call_small_openai_compat(
    messages: List[Dict[str, str]],
    *,
    max_tokens: int,
    default_timeout: float,
) -> Optional[str]:
    base_url, model, api_key, timeout = _small_llm_config(default_timeout)
    if not base_url:
        return None
    url = f"{base_url}/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choice = (data.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content")
        return str(content).strip() if content else None
    except (OSError, urllib.error.URLError, ValueError, KeyError):
        return None


def _small_llm_grey_zone_check(
    query: str,
    steps: Sequence[Dict[str, Any]],
    prior_conf: float,
    prior_motif: str,
) -> Tuple[float, str]:
    places = [f"{s.get('role')}:{s.get('name')}@{s.get('at')}" for s in steps[:8] if s.get("role") != "same router"]
    prompt = (
        'Reply ONLY JSON {"fit":0.0..1.0}.\n'
        f"Task: {query[:240]}\n"
        f"Places: {'; '.join(places)}"
    )
    raw = _call_small_openai_compat(
        [{"role": "user", "content": prompt}],
        max_tokens=24,
        default_timeout=0.35,
    )
    if not raw:
        return prior_conf, prior_motif
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return prior_conf, prior_motif
    try:
        parsed = json.loads(match.group(0))
        fit = max(0.0, min(1.0, float(parsed.get("fit", prior_conf))))
        blended = round(0.55 * prior_conf + 0.45 * fit, 3)
        return blended, prior_motif
    except (ValueError, TypeError):
        return prior_conf, prior_motif


def propose_micro_edit(
    code_slice: str,
    instruction: str,
    *,
    contract_hint: str = "",
) -> Optional[str]:
    """Execute a small mechanical node modification on the configured small coder LLM."""
    sys_msg = "Return ONLY the updated code block with no markdown fences or commentary."
    user_msg = f"Instruction: {instruction}\n"
    if contract_hint:
        user_msg += f"Contract: {contract_hint}\n"
    user_msg += f"Code:\n{code_slice}"
    out = _call_small_openai_compat(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        max_tokens=1024,
        default_timeout=3.0,
    )
    if not out:
        return None
    cleaned = re.sub(r"^```[a-zA-Z0-9]*\n|\n```$", "", out.strip())
    return cleaned or None
