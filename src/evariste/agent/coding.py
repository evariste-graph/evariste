"""Évariste **Chat** — Claude-style CLI with **local** LLM + BYOK.

* The **model** runs on your laptop talking to OpenAI / Anthropic /
  Google with **your** API key (env or flags).  Évariste never persists it.
* **Structural** modes (compass, lens, …) execute on the **gateway** via
  ``POST /v1/agent/invoke-tool`` using **your** Évariste ``sk_live_…``.
* **Filesystem** tools (``read_file``, ``write_file``, ``run_shell``)
  execute **only** on the client — the server never sees file paths or
  shell commands.

This path is intentionally **disjoint** from the MCP path:

* **MCP** — editor-hosted agent (e.g. Claude in Cursor); the editor owns
  edits; Évariste supplies hosted modes over MCP only.
* **Chat** — this CLI owns edits + shell locally; Évariste supplies the
  same hosted modes over HTTP.

Before the first reply we :func:`~evariste.agent.local.scan_and_upload`
the workspace so the gateway graph matches local files (same as ``evariste-mcp``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

import httpx

from evariste.agent.local import scan_and_upload
from evariste.core.config import ws_url_to_http_base as _ws_url_to_http_base
from evariste.core.config import require_login
from evariste.services.agent_providers import (
    complete_anthropic,
    complete_gemini,
    complete_openai,
    mcp_tools_to_openai_specs,
    sanitize_openai_messages,
)
from evariste.mcp.registry import TOOLS

LOCAL_TOOL_NAMES: Set[str] = {"read_file", "write_file", "run_shell"}

PM_LOCAL_TOOL_NAMES: Set[str] = {
    "read_file", "write_file", "run_shell", "git_diff",
}

LOCAL_TOOL_SPECS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file under the project root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to project root"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write or overwrite a UTF-8 file under the project root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": (
                "Run a shell command in the project root. Short-running "
                "commands only (build, test, git status). Avoid interactive TTY."),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
]


PM_LOCAL_TOOL_SPECS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a UTF-8 text file. Pass **repo** (sandbox name, "
                "e.g. webapp) plus a path relative to that repo."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["repo", "path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Write a UTF-8 file inside a sandbox repo. Never used "
                "to change production config or database URLs."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["repo", "path", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": (
                "Run a short command in a sandbox repo. Production "
                "DATABASE_URL is stripped; deploy commands are refused."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "command": {"type": "string"},
                },
                "required": ["repo", "command"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_diff",
            "description": (
                "Show git status + diff for one sandbox repo, or all "
                "of them if repo is omitted. Call this after edits."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
    },
]


def _safe_path(project_root: Path, rel: str) -> Path:
    root = project_root.resolve()
    cand = (root / rel).resolve()
    try:
        cand.relative_to(root)
    except ValueError:
        raise ValueError(f"path escapes project root: {rel!r}") from None
    return cand


def _local_tool_exec(name: str, arguments: Dict[str, Any], root: Path) -> str:
    if name == "read_file":
        p = _safe_path(root, arguments["path"])
        if not p.is_file():
            return json.dumps({"error": f"not a file: {p}"})
        return p.read_text(encoding="utf-8", errors="replace")
    if name == "write_file":
        p = _safe_path(root, arguments["path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(arguments["content"], encoding="utf-8")
        return json.dumps({"ok": True, "wrote": str(p)})
    if name == "run_shell":
        cmd = arguments["command"]
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=int(os.getenv("EVARISTE_SHELL_TIMEOUT", "120")),
        )
        return json.dumps({
            "exit_code": proc.returncode,
            "stdout": proc.stdout[-8000:],
            "stderr": proc.stderr[-8000:],
        })
    return json.dumps({"error": f"unknown local tool {name!r}"})


def _pm_tool_exec(name: str, arguments: Dict[str, Any], session) -> str:
    """Local tools bound to a product-manager sandbox session.

    ``run_shell`` goes through :func:`evariste.agent.product_manager.run_in_repo`
    so production DSNs are stripped and deploy commands are refused.
    """
    from evariste.agent import product_manager as pm

    try:
        if name == "git_diff":
            repo = arguments.get("repo") or None
            return pm.format_diffs(session, repo)
        repo_name = arguments.get("repo")
        if not repo_name:
            return json.dumps({"error": "repo is required in product-manager mode"})
        repo = session.repo_by_name(repo_name)
        root = Path(repo.path)
        if name in ("read_file", "write_file"):
            return _local_tool_exec(name, arguments, root)
        if name == "run_shell":
            cmd = arguments["command"]
            reason = pm.forbidden_command(cmd)
            if reason:
                return json.dumps({"error": reason})
            env = pm.sandbox_child_env(session)
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                timeout=int(os.getenv("EVARISTE_SHELL_TIMEOUT", "120")),
            )
            return json.dumps({
                "exit_code": proc.returncode,
                "stdout": proc.stdout[-8000:],
                "stderr": proc.stderr[-8000:],
            })
    except pm.SandboxError as e:
        return json.dumps({"error": str(e)})
    return json.dumps({"error": f"unknown local tool {name!r}"})


def _invoke_hosted_tool(
    http_base: str,
    api_key: str,
    name: str,
    arguments: Dict[str, Any],
) -> str:
    url = http_base.rstrip("/") + "/v1/agent/invoke-tool"
    r = httpx.post(
        url,
        json={"name": name, "arguments": arguments},
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=120.0,
    )
    if r.status_code >= 400:
        return json.dumps({"error": r.text[:4000], "status": r.status_code})
    data = r.json()
    return data.get("text", r.text)


CHAT_SYSTEM = """You are Évariste Chat — a coding agent with two classes of tools:

1) **Hosted** (brief, survey, seek, links, trace, streams, …) — fast structural orientation and impact; results come from the Évariste service. Call **brief** or **survey** with mode=overview first on unfamiliar codebases.

2) **Local** (read_file, write_file, run_shell) — operate only inside the project directory the user started from.

Do not claim you “used grep” when you used hosted tools. Prefer hosted orientation over blind file churn."""


CHAT_SYSTEM_PM = """You are Évariste Chat in **product-manager sandbox** mode.

HARD RULES:
- Never connect to, migrate, or query a production database.
- Never run fly deploy, kubectl apply, heroku, terraform apply, or similar.
- Work only inside the named sandbox repos, on their pm/… branches.
- Local tools require a **repo** argument (e.g. webapp).
- After edits, call **git_diff** so the product manager can see modifications.

Front-to-back synergy (use Évariste tools, do not grep blindly):
- **survey** mode=overview — look at **front_to_back** (FE fetch/axios → BE route).
- **surface** — every HTTP route, with **called_from** frontend callers.
- **inspect** a function — **http_hits** / **http_callers** / **http_calls**.
- **links** neighbors with kinds=["calls_http"] to walk a screen to its API.

Start with hosted **brief** or **survey** mode=overview. Then read/edit locally. Keep answers concrete."""


def chat_main(argv: List[str] | None = None) -> int:
    import argparse

    # Early sub-mode dispatch: ``evariste chat pm <...>`` delegates
    # the whole tail to the product-manager CLI (sandbox lifecycle:
    # start / stop / share / status).  Keeps ``productmanager`` a
    # modular leaf under ``coding_agent`` instead of a parallel
    # top-level CLI, which is what the Oct 2026 fold called for.
    av = list(argv or [])
    if av and av[0] == "pm":
        from evariste.agent.product_manager import productmanager_main
        return productmanager_main(av[1:])

    ap = argparse.ArgumentParser(
        prog="evariste chat",
        description=(
            "Claude-style CLI: local LLM (BYOK) + Évariste hosted "
            "tools + local FS. Prefix ``pm <subcmd>`` for the "
            "product-manager sandbox (``evariste chat pm start`` etc.)."
        ),
    )
    ap.add_argument("--cwd", default=".", help="Project root (default: current directory).")
    ap.add_argument("--provider", choices=("openai", "anthropic", "gemini"),
                    default=os.getenv("EVARISTE_CHAT_PROVIDER", "openai"))
    ap.add_argument("--model", default=os.getenv("EVARISTE_CHAT_MODEL", "gpt-4o"))
    ap.add_argument(
        "--llm-api-key",
        default=None,
        help="Model provider key (overrides env for this provider).",
    )
    ap.add_argument("--openai-base-url", default=os.getenv("OPENAI_BASE_URL"))
    ap.add_argument("--no-scan", action="store_true", help="Skip scan+upload (use last snapshot).")
    ap.add_argument(
        "--productmanager", action="store_true",
        help="Use the local PM sandbox (multi-repo, no production DB).",
    )
    ap.add_argument("--max-rounds", type=int, default=32, help="Tool rounds per user line.")
    ap.add_argument("prompt", nargs="*", help="Single-turn prompt; if omitted, enter REPL.")
    args = ap.parse_args(argv)

    pm_session = None
    if args.productmanager:
        from evariste.agent.product_manager import load_session, sandbox_config_path
        from evariste.core import config as cfg_mod

        pm_session = load_session()
        if pm_session is None:
            print(
                "evariste chat: no product-manager sandbox. "
                "Run `evariste productmanager start` first.",
                file=sys.stderr,
            )
            return 2
        cfg = cfg_mod.load(sandbox_config_path())
    else:
        cfg = require_login()
    if not cfg.api_key:
        print(
            "evariste chat: bring your own Évariste key "
            "(`evariste login --key sk_live_…`). We never ship one.",
            file=sys.stderr,
        )
        return 2

    passed_provider = any(
        a == "--provider" or str(a).startswith("--provider=")
        for a in (argv or [])
    )
    if pm_session is not None and cfg.llm_provider and not passed_provider:
        args.provider = cfg.llm_provider
    if pm_session is not None and cfg.llm_api_key and not args.llm_api_key:
        args.llm_api_key = cfg.llm_api_key

    if args.provider == "openai":
        llm_key = args.llm_api_key or os.getenv("OPENAI_API_KEY")
    elif args.provider == "anthropic":
        llm_key = args.llm_api_key or os.getenv("ANTHROPIC_API_KEY")
    else:
        llm_key = (
            args.llm_api_key
            or os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        )
    if not llm_key:
        print(
            "evariste chat: bring your own key. Évariste never ships an "
            "LLM API key. Pass --llm-api-key, set OPENAI_API_KEY / "
            "ANTHROPIC_API_KEY / GOOGLE_API_KEY, or re-run "
            "`evariste productmanager start` and paste yours.",
            file=sys.stderr,
        )
        return 2

    root = Path(args.cwd).resolve()
    http_base = _ws_url_to_http_base(cfg.server_url)

    if not args.no_scan:
        print("evariste chat: scanning + syncing graph…", file=sys.stderr)
        try:
            workspace = (
                [(r.name, r.path) for r in pm_session.repos]
                if pm_session is not None else None
            )
            scan_and_upload(
                repo_path=str(root),
                ws_url=cfg.server_url,
                api_key=cfg.api_key,
                repos=workspace,
            )
        except Exception as e:
            print(f"evariste chat: scan/upload failed: {e}", file=sys.stderr)
            return 3

    hosted_specs = mcp_tools_to_openai_specs(TOOLS)
    local_specs = PM_LOCAL_TOOL_SPECS if pm_session is not None else LOCAL_TOOL_SPECS
    local_names = PM_LOCAL_TOOL_NAMES if pm_session is not None else LOCAL_TOOL_NAMES
    all_tools = local_specs + hosted_specs

    messages: List[Dict[str, Any]] = [
        {"role": "system",
         "content": CHAT_SYSTEM_PM if pm_session is not None else CHAT_SYSTEM},
    ]

    async def _one_round(client: httpx.AsyncClient, msgs: List[Dict[str, Any]]):
        if args.provider == "openai":
            safe = sanitize_openai_messages(msgs)
            return await complete_openai(
                client=client,
                model=args.model,
                messages=safe,
                tools=all_tools,
                api_key=llm_key,
                base_url=(args.openai_base_url or "https://api.openai.com/v1").rstrip("/"),
            )
        if args.provider == "anthropic":
            return await complete_anthropic(
                client=client,
                model=args.model,
                messages=msgs,
                tools=all_tools,
                api_key=llm_key,
            )
        return await complete_gemini(
            client=client,
            model=args.model,
            messages=msgs,
            tools=all_tools,
            api_key=llm_key,
        )

    def _run_turn(user_text: str) -> str:
        messages.append({"role": "user", "content": user_text})
        import asyncio

        async def _loop():
            async with httpx.AsyncClient(timeout=httpx.Timeout(180.0)) as client:
                for _ in range(args.max_rounds):
                    text, tcalls = await _one_round(client, messages)
                    if not tcalls:
                        messages.append({"role": "assistant", "content": text or ""})
                        return text or ""
                    assistant_msg = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": tc["id"],
                                "type": "function",
                                "function": {
                                    "name": tc["name"],
                                    "arguments": json.dumps(tc["arguments"]),
                                },
                            }
                            for tc in tcalls
                        ],
                    }
                    messages.append(assistant_msg)
                    for tc in tcalls:
                        if tc["name"] in local_names:
                            if pm_session is not None:
                                out = _pm_tool_exec(
                                    tc["name"], tc["arguments"], pm_session)
                            else:
                                out = _local_tool_exec(
                                    tc["name"], tc["arguments"], root)
                        else:
                            out = await asyncio.to_thread(
                                _invoke_hosted_tool,
                                http_base,
                                cfg.api_key,
                                tc["name"],
                                tc["arguments"],
                            )
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": tc["name"],
                            "content": out,
                        })
                return "Max tool rounds exceeded."

        return asyncio.run(_loop())

    if args.prompt:
        print(_run_turn(" ".join(args.prompt)))
        return 0

    print("Évariste Chat — type a task (Ctrl-D / Ctrl-Z to exit).", file=sys.stderr)
    try:
        while True:
            try:
                line = input("› ").strip()
            except EOFError:
                break
            if not line:
                continue
            print(_run_turn(line))
    except KeyboardInterrupt:
        print(file=sys.stderr)
    return 0
