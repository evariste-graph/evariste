"""Per-repo Live launch recipes: docs → one LLM ask → URL-test → hardcode.

We read package.json / README / Procfile / etc., ask a hosted LLM once
for the launch JSON, start the process, probe health, then save the
recipe. ``preview.detect`` is only the fallback when no LLM key answers.
Re-infer when a service is new, health fails, or chat says fix preview.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

log = logging.getLogger(__name__)

_CONTEXT_FILES = (
    "package.json", "README.md", "readme.md", "Procfile", "Dockerfile",
    "docker-compose.yml", "docker-compose.yaml", "pyproject.toml",
    "requirements.txt", "angular.json", "vite.config.ts", "vite.config.js",
    "appsettings.json", "appsettings.Development.json", "pubspec.yaml",
    "app.json", "app.config.js", "app.config.ts",
)
_KIND = frozenset({
    "vite", "angular", "node", "python", "dotnet", "expo", "flutter", "other",
})
_ROLE = frozenset({"frontend", "backend", "mobile", "unknown"})
_JSON_BLOCK = re.compile(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.DOTALL)


@dataclass
class Recipe:
    """Hardcoded how to run one repo under Live."""

    kind: str
    cmd: List[str]
    cwd: str = ""
    health_path: str = "/"
    role: str = "unknown"
    source: str = "detect"  # detect | llm | manual
    verified_at: int = 0
    notes: str = ""
    last_error: str = ""
    # Fixed localhost port pinned to this service so restarts never shift ports.
    port: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Any) -> Optional["Recipe"]:
        if not isinstance(raw, dict):
            return None
        cmd = raw.get("cmd")
        kind = str(raw.get("kind") or "")
        if not isinstance(cmd, list) or not cmd or kind not in _KIND:
            return None
        bits = [str(c) for c in cmd if isinstance(c, (str, int))]
        if not bits:
            return None
        role = str(raw.get("role") or "unknown")
        if role not in _ROLE:
            role = "unknown"
        health = str(raw.get("health_path") or "/")
        if not health.startswith("/"):
            health = "/" + health
        return cls(
            kind=kind,
            cmd=portable_cmd(bits),
            cwd=str(raw.get("cwd") or ""),
            health_path=health,
            role=role,
            source=str(raw.get("source") or "detect"),
            verified_at=int(raw.get("verified_at") or 0),
            notes=str(raw.get("notes") or "")[:240],
            last_error=str(raw.get("last_error") or "")[:400],
            port=int(raw.get("port") or 0),
        )


def fixed_port_for(project_id: str, repo: str, used: Optional[set[int]] = None) -> int:
    """Deterministic port in 19000..19899 for (project_id, repo)."""
    import hashlib

    digest = hashlib.sha256(f"{project_id}:{repo}".encode("utf-8")).digest()
    base_offset = int.from_bytes(digest[:4], "big") % 900
    taken = used or set()
    for step in range(900):
        cand = 19000 + ((base_offset + step) % 900)
        if cand not in taken:
            taken.add(cand)
            return cand
    return 19000 + base_offset


def load_all(store: Any, tenant_id: str, project_id: str) -> Dict[str, Recipe]:
    raw = store.preview_recipes.get(tenant_id, project_id)
    out: Dict[str, Recipe] = {}
    for name, body in (raw or {}).items():
        recipe = Recipe.from_dict(body)
        if recipe is not None:
            out[str(name)] = recipe
    return out


def save_one(store: Any, tenant_id: str, project_id: str, repo: str, recipe: Recipe) -> None:
    store.preview_recipes.put_one(tenant_id, project_id, repo, recipe.to_dict())


_BASE_LIT = re.compile(
    r"^/p/[A-Za-z0-9_-]+/?$"
    r"|^/user/projects/[^/]+/live(?:/[^/]+)?/?$"
)
_HEALTH_PATH_RE = re.compile(
    r"""["'](/(?:api/)?healthz?(?:/[^"']*)?)["']"""
)
_HEALTH_FE = ("/",)
_HEALTH_BE = ("/", "/health", "/healthz", "/api/health", "/api/healthz", "/swagger/index.html")


def portable_cmd(cmd: List[str]) -> List[str]:
    """Keep Live path as ``{base}`` so Launch can fill root or ``…/slug/``."""
    out: List[str] = []
    for bit in cmd:
        if bit == "{base}" or _BASE_LIT.match(bit):
            out.append("{base}")
        else:
            out.append(bit)
    return out


def to_spec(recipe: Recipe, public_base: str):
    """Turn a recipe into preview._Spec. ``{base}`` stays until ``cmd_for``."""
    from evariste.services.preview import _Spec

    # public_base is the Launch path for this service; kept on the Spec via
    # cmd_for at spawn time. Template itself stays portable.
    _ = public_base
    cwd = recipe.cwd.strip() or None
    return _Spec(
        kind=recipe.kind,
        cmd_template=portable_cmd(list(recipe.cmd)),
        cwd=cwd,
        port=recipe.port if recipe.port > 0 else None,
    )


def scan_health_paths(path: Path) -> List[str]:
    """Health URLs declared in the checkout (``/api/health``, ``/healthz``, …)."""
    found: List[str] = []
    skip = {"venv", ".venv", "node_modules", ".evariste-preview", "site-packages",
            "build", "dist", "__pycache__", ".git"}
    try:
        files = list(path.rglob("*"))
    except OSError:
        return found
    for p in files:
        if not p.is_file():
            continue
        if any(part in skip for part in p.parts):
            continue
        if p.suffix.lower() not in {".py", ".ts", ".js", ".cs", ".go", ".json"}:
            continue
        try:
            if p.stat().st_size > 200_000:
                continue
            text = p.read_text(encoding="utf-8", errors="replace")[:12_000]
        except OSError:
            continue
        for m in _HEALTH_PATH_RE.finditer(text):
            h = m.group(1)
            if h not in found:
                found.append(h)
        if len(found) >= 6:
            break
    return found


def seed_from_detect(path: Path, public_base: str) -> Optional[Recipe]:
    """Provisional recipe from detect — used only when Cursor cannot run."""
    from evariste.services.preview import FRONTEND_KINDS, MOBILE_KINDS, NATIVE_KINDS, detect

    spec = detect(path, public_base)
    if spec is None:
        return None
    if spec.kind in NATIVE_KINDS or spec.kind in MOBILE_KINDS:
        role = "mobile"
        health = "/"
    elif spec.kind in FRONTEND_KINDS:
        role = "frontend"
        health = "/"
    else:
        role = "backend"
        scanned = scan_health_paths(path)
        health = scanned[0] if scanned else "/health"
    return Recipe(
        kind=spec.kind,
        cmd=portable_cmd(list(spec.cmd_template)),
        cwd=spec.cwd or "",
        health_path=health,
        role=role,
        source="detect",
        notes="seed from detect; replace after Cursor + URL check",
    )


def pack_context(path: Path, *, limit: int = 14_000) -> str:
    """Small file dump so Cursor can invent a command without grepping."""
    parts: List[str] = []
    budget = limit
    for name in _CONTEXT_FILES:
        f = path / name
        if not f.is_file():
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if len(text) > 4000:
            text = text[:4000] + "\n…(truncated)"
        chunk = f"--- {name} ---\n{text}\n"
        if len(chunk) > budget:
            break
        parts.append(chunk)
        budget -= len(chunk)
    # One .csproj path hint for .NET
    try:
        cs = sorted(path.rglob("*.csproj"))[:3]
        for c in cs:
            rel = str(c.relative_to(path))
            parts.append(f"--- csproj: {rel} ---\n")
    except OSError:
        pass
    return "\n".join(parts) if parts else "(no package.json / README / project file found)"


def parse_recipe_reply(text: str) -> Optional[Recipe]:
    """Pull a Recipe out of a model reply (raw JSON or a fenced block)."""
    if not text:
        return None
    candidates: List[str] = []
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        candidates.append(fence.group(1))
    candidates.append(text.strip())
    for block in _JSON_BLOCK.findall(text):
        candidates.append(block)
    for raw in candidates:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and "recipe" in data and isinstance(data["recipe"], dict):
            data = data["recipe"]
        recipe = Recipe.from_dict(data)
        if recipe is not None:
            recipe.source = "llm"
            recipe.cmd = portable_cmd(recipe.cmd)
            return recipe
    return None


def _recipe_prompt(
    path: Path,
    repo: str,
    public_base: str,
    *,
    last_error: str = "",
) -> Tuple[str, str]:
    """System + user text: repo docs in, launch JSON out."""
    base = public_base if public_base.endswith("/") else public_base + "/"
    scanned = scan_health_paths(path)
    health_hint = (", ".join(scanned) if scanned else "/, /health, /healthz, /api/health")
    system = (
        "You read a repository's docs and start scripts and return how "
        "Évariste Live should launch that one service. Reply with ONLY a "
        "JSON object, no markdown:\n"
        '{"kind":"vite|angular|node|python|dotnet|expo|flutter|other",'
        '"role":"frontend|backend|mobile|unknown",'
        '"cwd":"" or relative subdir from repo root,'
        '"cmd":["executable","arg",...],'
        '"health_path":"exact path that returns HTTP <500 when up",'
        '"notes":"one short line citing the script or doc you used"}\n'
        "Rules:\n"
        "- Prefer the real npm/dotnet/uvicorn script from package.json, "
        "README, Procfile, or .csproj — do not invent a different stack.\n"
        "- The listen port in cmd MUST be the literal string {port}.\n"
        "- Any Vite/Angular public base MUST be the literal string {base} "
        "(never a concrete /p/… URL; the server fills that at launch).\n"
        "- Bind 127.0.0.1. Pick health_path from real routes in the docs/code."
    )
    err = f"\nPrevious launch failed:\n{last_error}\nFix cmd and health_path.\n" if last_error else ""
    user = (
        f"Repo: {repo}\n"
        f"Live will substitute {{base}} (example shape: {base}) and {{port}}.\n"
        f"Health paths already seen in code: {health_hint}\n"
        f"{err}\n"
        f"Repository docs and config:\n{pack_context(path)}"
    )
    return system, user


async def _llm_complete(system: str, user: str) -> Optional[str]:
    """One-shot hosted LLM call (Anthropic, else OpenAI). No tools, no agent."""
    import httpx
    from evariste.services.agent_providers import complete_anthropic, complete_openai
    from evariste.services.pricing import HOSTED_KEY_ENV

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    ant = os.environ.get(HOSTED_KEY_ENV["anthropic"], "").strip()
    oai = os.environ.get(HOSTED_KEY_ENV["openai"], "").strip()
    model_ant = (os.environ.get("EVARISTE_PREVIEW_MODEL") or "claude-haiku-4-5").strip()
    model_oai = (os.environ.get("EVARISTE_PREVIEW_MODEL_OPENAI") or "gpt-4o-mini").strip()
    async with httpx.AsyncClient(timeout=90.0) as client:
        if ant:
            try:
                text, _tools, _usage = await complete_anthropic(
                    client=client, model=model_ant, messages=messages,
                    tools=[], api_key=ant, max_output_tokens=1024, temperature=0,
                )
                return text
            except Exception as exc:
                log.warning("preview recipe Anthropic infer failed: %s", exc)
        if oai:
            try:
                text, _tools, _usage = await complete_openai(
                    client=client, model=model_oai, messages=messages,
                    tools=[], api_key=oai, max_output_tokens=1024, temperature=0,
                )
                return text
            except Exception as exc:
                log.warning("preview recipe OpenAI infer failed: %s", exc)
    return None


async def infer_from_docs(
    path: Path,
    repo: str,
    public_base: str,
    *,
    last_error: str = "",
) -> Optional[Recipe]:
    """Read package.json / README / etc., ask an LLM once, parse the recipe."""
    system, user = _recipe_prompt(path, repo, public_base, last_error=last_error)
    text = await _llm_complete(system, user)
    if not text:
        return None
    recipe = parse_recipe_reply(text)
    if recipe is None:
        log.warning("LLM recipe reply for %s was not JSON: %s", repo, text[:400])
        return None
    recipe.source = "llm"
    recipe.cmd = portable_cmd(recipe.cmd)
    return recipe


def _run_coro(coro, *, timeout: float = 90.0):
    """Run an async infer from sync Launch / chat code."""
    def runner():
        return asyncio.run(asyncio.wait_for(coro, timeout=timeout))

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return runner()
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(runner).result(timeout=timeout + 5)


def infer(
    path: Path,
    repo: str,
    public_base: str,
    *,
    last_error: str = "",
    prefer_llm: bool = True,
) -> Optional[Recipe]:
    """Docs → one LLM ask → recipe; else detect seed."""
    if prefer_llm:
        try:
            recipe = _run_coro(infer_from_docs(
                path, repo, public_base, last_error=last_error,
            ))
            if recipe is not None:
                return recipe
        except Exception as exc:
            log.warning("preview recipe LLM infer error for %s: %s", repo, exc)
    return seed_from_detect(path, public_base)


def health_candidates(recipe: Recipe, checkout: Optional[Path] = None) -> List[str]:
    """Ordered paths to try: declared → scanned → role defaults."""
    ordered: List[str] = []
    for h in (recipe.health_path, *(scan_health_paths(checkout) if checkout else ()),
              *(_HEALTH_FE if recipe.role == "frontend" else _HEALTH_BE)):
        if not h:
            continue
        path = h if h.startswith("/") else f"/{h}"
        if path not in ordered:
            ordered.append(path)
    return ordered or ["/"]


def probe_health(
    port: int,
    candidates: Sequence[str],
    *,
    timeout: float = 90.0,
) -> Optional[str]:
    """Wait for the port, then return the first health path that answers <500."""
    import httpx
    from evariste.services.preview import listening

    paths = [p if p.startswith("/") else f"/{p}" for p in candidates] or ["/"]
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not listening(port):
            time.sleep(0.4)
            continue
        for path in paths:
            try:
                resp = httpx.get(
                    f"http://127.0.0.1:{port}{path}",
                    timeout=2.0, follow_redirects=True,
                )
                if resp.status_code < 500:
                    return path
            except httpx.HTTPError:
                continue
        time.sleep(0.5)
    return None


def health_ok(port: int, health_path: str = "/", *, timeout: float = 90.0) -> bool:
    """GET ``http://127.0.0.1:{port}{health_path}`` until <500 or timeout."""
    return probe_health(port, [health_path], timeout=timeout) is not None


def mark_verified(recipe: Recipe) -> Recipe:
    recipe.verified_at = int(time.time())
    recipe.last_error = ""
    return recipe


def mark_failed(recipe: Recipe, error: str) -> Recipe:
    recipe.last_error = (error or "URL check failed")[:400]
    recipe.verified_at = 0
    return recipe


def ensure_for_repos(
    store: Any,
    tenant_id: str,
    project_id: str,
    repos: Sequence[Tuple[str, Path]],
    public_base: str,
    *,
    force: bool = False,
    only: Optional[Sequence[str]] = None,
    prefer_llm: bool = True,
) -> Dict[str, Recipe]:
    """Infer recipes for repos that lack a verified one (or all if ``force``)."""
    have = load_all(store, tenant_id, project_id)
    used_ports: set[int] = {r.port for r in have.values() if r.port > 0}
    want = set(only) if only else None
    for name, path in repos:
        if want is not None and name not in want:
            continue
        existing = have.get(name)
        # Keep a stored recipe unless chat forced a re-infer or the last URL check failed.
        if not force and existing is not None and not existing.last_error:
            if not existing.port:
                existing.port = fixed_port_for(project_id, name, used_ports)
                save_one(store, tenant_id, project_id, name, existing)
            continue
        err = (existing.last_error if existing else "") or ""
        # Use LLM only when forced (chat `fix preview`) or when a previous seed failed.
        use_llm = prefer_llm and (force or bool(err))
        recipe = infer(
            path, name, public_base,
            last_error=err,
            prefer_llm=use_llm,
        )
        if recipe is None:
            continue
        recipe.port = (
            existing.port
            if existing and existing.port > 0
            else fixed_port_for(project_id, name, used_ports)
        )
        # Not verified until URL check after launch.
        recipe.verified_at = 0
        save_one(store, tenant_id, project_id, name, recipe)
        have[name] = recipe
    return have


def verify_and_persist(
    store: Any,
    tenant_id: str,
    project_id: str,
    repo: str,
    recipe: Recipe,
    port: int,
    *,
    timeout: float = 90.0,
    log_line: str = "",
    checkout: Optional[Path] = None,
) -> Recipe:
    """URL-test a running service; hardcode cmd, port, and the health path that answered."""
    recipe.cmd = portable_cmd(recipe.cmd)
    # Keep the deterministic port already pinned to this repo; only adopt
    # ``port`` when the recipe had none yet so one transient port collision
    # never drifts future runs away from the planned port.
    if not recipe.port:
        recipe.port = port
    won = probe_health(port, health_candidates(recipe, checkout), timeout=timeout)
    if won is not None:
        recipe.health_path = won
        recipe = mark_verified(recipe)
        save_one(store, tenant_id, project_id, repo, recipe)
        return recipe
    tried = ", ".join(health_candidates(recipe, checkout))
    err = log_line or f"no health URL answered on :{port} (tried {tried})"
    recipe = mark_failed(recipe, err)
    save_one(store, tenant_id, project_id, repo, recipe)
    return recipe
